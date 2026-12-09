"""Modelo B — Motor de Comparables Geoespaciales (PostGIS ST_DWithin + similitud ponderada).

Motor determinista y explicable (no IA generativa) que encuentra viviendas comparables
reales en Gran Canaria por proximidad métrica, tipología compatible, superficie,
habitaciones, estado, antigüedad y frescura de la observación.
"""

import argparse
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from statistics import median
from typing import Any

from src.config import get_settings
from src.ingestion.listings.sample import SampleConnector
from src.warehouse.db import get_connection
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE
from src.warehouse.pipeline import build_l1_and_l2_frames, haversine_distance_m

# Familias compatibles de tipología (un piso no se compara con un chalet aislado)
_APARTMENT_FAMILY: frozenset[str] = frozenset({"flat", "penthouse", "duplex", "studio"})
_HOUSE_FAMILY: frozenset[str] = frozenset({"house", "chalet"})

_CONDITION_ORDER: dict[str, int] = {
    "needs_renovation": 0,
    "good": 1,
    "new": 2,
}

# Pesos transparentes y auditables de la distancia compuesta
SIMILARITY_WEIGHTS: dict[str, float] = {
    "distance": 0.30,
    "surface": 0.25,
    "rooms": 0.15,
    "condition": 0.12,
    "property_type": 0.08,
    "year_built": 0.05,
    "recency": 0.05,
}


@dataclass(frozen=True)
class TargetPropertyQuery:
    """Inmueble objetivo para el cual buscamos viviendas comparables reales."""

    latitude: float
    longitude: float
    municipality_ine: str
    operation: str  # "sale" | "rent"
    property_type: str
    surface_m2: float
    rooms: int | None = None
    condition: str | None = None
    year_built: int | None = None
    asking_price_eur: float | None = None
    reference_date: datetime = field(default_factory=lambda: datetime.now(UTC))
    exclude_entity_id: str | None = None


@dataclass(frozen=True)
class ComparableCandidate:
    """Inmueble candidato extraído de PostGIS o de memoria para evaluar similitud."""

    property_entity_id: str
    municipality_ine: str
    postal_code: str | None
    neighborhood: str | None
    operation: str
    property_type: str
    surface_m2: float
    rooms: int | None
    condition: str | None
    year_built: int | None
    asking_price_eur: float
    asking_price_per_m2: float
    latitude: float
    longitude: float
    observed_at: datetime
    distance_m: float | None = None  # Si viene precalculada por PostGIS ST_Distance


@dataclass(frozen=True)
class ComparableMatch:
    """Comparable rankeado con puntuación de similitud (0-100) y deltas explícitos."""

    property_entity_id: str
    municipality_ine: str
    postal_code: str | None
    neighborhood: str | None
    property_type: str
    condition: str | None
    surface_m2: float
    rooms: int | None
    year_built: int | None
    asking_price_eur: float
    asking_price_per_m2: float
    latitude: float
    longitude: float
    observed_at: str
    similarity_score: float
    delta_distance_m: float
    delta_surface_m2: float
    delta_rooms: int | None
    delta_price_per_m2: float | None
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComparableSearchResult:
    """Resultado trazable del Motor B con comparables, resumen y banderas de confianza."""

    comparables: list[ComparableMatch]
    radius_initial_m: float
    radius_used_m: float
    radius_expanded: bool
    comparable_median_eur_m2: float | None
    comparable_implied_price_eur: float | None
    confidence_flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparables": [c.to_dict() for c in self.comparables],
            "radius_initial_m": self.radius_initial_m,
            "radius_used_m": self.radius_used_m,
            "radius_expanded": self.radius_expanded,
            "comparable_median_eur_m2": self.comparable_median_eur_m2,
            "comparable_implied_price_eur": self.comparable_implied_price_eur,
            "confidence_flags": self.confidence_flags,
        }


def default_adaptive_radius_m(municipality_ine: str) -> float:
    """Devuelve el radio inicial en metros adaptado a la densidad urbana de Gran Canaria."""
    muni = MUNICIPALITIES_BY_INE.get(municipality_ine)
    if muni is None:
        return 1_500.0
    if muni.zone_segment in ("Las Palmas", "Sur Turístico"):
        return 500.0
    if muni.zone_segment in ("Área Metropolitana", "Sureste"):
        return 1_000.0
    return 3_000.0


def are_property_types_compatible(type_a: str, type_b: str) -> bool:
    """Comprueba si dos tipologías pertenecen a la misma familia estructural."""
    a, b = type_a.lower(), type_b.lower()
    if a == b:
        return True
    if a in _APARTMENT_FAMILY and b in _APARTMENT_FAMILY:
        return True
    if a in _HOUSE_FAMILY and b in _HOUSE_FAMILY:
        return True
    return False


def compute_similarity_score(
    target: TargetPropertyQuery,
    candidate: ComparableCandidate,
    distance_m: float,
    radius_m: float,
    window_days: int = 180,
) -> float:
    """Calcula similitud ponderada (0 a 100) combinando espacio, atributos y frescura."""
    norm_dist = min(1.5, distance_m / max(radius_m, 1.0))
    norm_surface = min(
        1.5, abs(candidate.surface_m2 - target.surface_m2) / max(target.surface_m2, 1.0)
    )

    if target.rooms is not None and candidate.rooms is not None:
        norm_rooms = min(1.5, abs(candidate.rooms - target.rooms) / 4.0)
    else:
        norm_rooms = 0.35

    if target.condition in _CONDITION_ORDER and candidate.condition in _CONDITION_ORDER:
        norm_cond = (
            abs(_CONDITION_ORDER[candidate.condition] - _CONDITION_ORDER[target.condition]) / 2.0
        )
    else:
        norm_cond = 0.25

    norm_type = 0.0 if target.property_type == candidate.property_type else 0.40

    if target.year_built is not None and candidate.year_built is not None:
        norm_year = min(1.5, abs(candidate.year_built - target.year_built) / 50.0)
    else:
        norm_year = 0.25

    ref_dt = target.reference_date.astimezone(UTC)
    obs_dt = candidate.observed_at.astimezone(UTC)
    days_old = max(0.0, (ref_dt - obs_dt).total_seconds() / 86_400.0)
    norm_recency = min(1.5, days_old / max(float(window_days), 1.0))

    weighted_distance = (
        SIMILARITY_WEIGHTS["distance"] * norm_dist
        + SIMILARITY_WEIGHTS["surface"] * norm_surface
        + SIMILARITY_WEIGHTS["rooms"] * norm_rooms
        + SIMILARITY_WEIGHTS["condition"] * norm_cond
        + SIMILARITY_WEIGHTS["property_type"] * norm_type
        + SIMILARITY_WEIGHTS["year_built"] * norm_year
        + SIMILARITY_WEIGHTS["recency"] * norm_recency
    )
    return round(100.0 * math.exp(-1.5 * weighted_distance), 1)


def _build_match(
    target: TargetPropertyQuery,
    candidate: ComparableCandidate,
    distance_m: float,
    radius_m: float,
    window_days: int,
) -> ComparableMatch:
    score = compute_similarity_score(target, candidate, distance_m, radius_m, window_days)
    delta_surf = round(candidate.surface_m2 - target.surface_m2, 1)
    delta_rooms = (
        candidate.rooms - target.rooms
        if (target.rooms is not None and candidate.rooms is not None)
        else None
    )

    target_ppm2 = (
        target.asking_price_eur / target.surface_m2
        if (target.asking_price_eur is not None and target.surface_m2 > 0)
        else None
    )
    delta_ppm2 = (
        round(candidate.asking_price_per_m2 - target_ppm2, 1) if target_ppm2 is not None else None
    )

    surf_txt = f"{delta_surf:+.0f} m²" if abs(delta_surf) >= 1 else "superficie equivalente"
    rooms_txt = (
        "mismo nº hab."
        if delta_rooms == 0
        else (f"{delta_rooms:+d} hab." if delta_rooms is not None else "hab. s/d")
    )
    explanation = f"A {round(distance_m)} m, {surf_txt}, {rooms_txt}"

    return ComparableMatch(
        property_entity_id=candidate.property_entity_id,
        municipality_ine=candidate.municipality_ine,
        postal_code=candidate.postal_code,
        neighborhood=candidate.neighborhood,
        property_type=candidate.property_type,
        condition=candidate.condition,
        surface_m2=candidate.surface_m2,
        rooms=candidate.rooms,
        year_built=candidate.year_built,
        asking_price_eur=round(candidate.asking_price_eur, 2),
        asking_price_per_m2=round(candidate.asking_price_per_m2, 2),
        latitude=round(candidate.latitude, 6),
        longitude=round(candidate.longitude, 6),
        observed_at=candidate.observed_at.astimezone(UTC).isoformat(),
        similarity_score=score,
        delta_distance_m=round(distance_m, 1),
        delta_surface_m2=delta_surf,
        delta_rooms=delta_rooms,
        delta_price_per_m2=delta_ppm2,
        explanation=explanation,
    )


def _rank_candidates(
    target: TargetPropertyQuery,
    candidates: list[ComparableCandidate],
    radius_initial_m: float,
    radius_used_m: float,
    top_k: int,
    window_days: int,
) -> ComparableSearchResult:
    scored: list[ComparableMatch] = []
    for cand in candidates:
        dist_m = (
            cand.distance_m
            if cand.distance_m is not None
            else haversine_distance_m(
                target.latitude, target.longitude, cand.latitude, cand.longitude
            )
        )
        scored.append(_build_match(target, cand, dist_m, radius_used_m, window_days))

    scored.sort(key=lambda m: (-m.similarity_score, m.delta_distance_m))
    top_matches = scored[:top_k]

    flags: list[str] = []
    radius_expanded = radius_used_m > radius_initial_m
    if radius_expanded:
        flags.append("expanded_search_radius")
    if len(top_matches) < 3:
        flags.append("low_comparable_count")

    if top_matches:
        med_m2 = round(float(median([m.asking_price_per_m2 for m in top_matches])), 2)
        implied_eur = round(med_m2 * target.surface_m2, 2)
    else:
        med_m2 = None
        implied_eur = None

    return ComparableSearchResult(
        comparables=top_matches,
        radius_initial_m=radius_initial_m,
        radius_used_m=radius_used_m,
        radius_expanded=radius_expanded,
        comparable_median_eur_m2=med_m2,
        comparable_implied_price_eur=implied_eur,
        confidence_flags=flags,
    )


def find_comparables_in_memory(
    target: TargetPropertyQuery,
    candidates: list[ComparableCandidate],
    top_k: int = 5,
    window_days: int = 180,
    max_radius_m: float = 15_000.0,
) -> ComparableSearchResult:
    """Filtra por radio adaptativo, operación, tipología y ventana temporal y rankea Top-K."""
    initial_radius = default_adaptive_radius_m(target.municipality_ine)
    ref_dt = target.reference_date.astimezone(UTC)

    # Pre-filtro no espacial (operación, tipología compatible, exclusión de sí mismo y recencia)
    eligible: list[tuple[ComparableCandidate, float]] = []
    for cand in candidates:
        if target.exclude_entity_id and cand.property_entity_id == target.exclude_entity_id:
            continue
        if cand.operation != target.operation:
            continue
        if not are_property_types_compatible(target.property_type, cand.property_type):
            continue
        age_days = (ref_dt - cand.observed_at.astimezone(UTC)).total_seconds() / 86_400.0
        if age_days < -1.0 or age_days > window_days:
            continue
        dist_m = haversine_distance_m(
            target.latitude, target.longitude, cand.latitude, cand.longitude
        )
        eligible.append((cand, dist_m))

    # Expansión progresiva de radio si la micro-zona tiene poca oferta
    radii = [initial_radius, initial_radius * 2.0, initial_radius * 4.0, max_radius_m]
    used_radius = initial_radius
    selected: list[ComparableCandidate] = []

    for r in radii:
        used_radius = min(r, max_radius_m)
        within = [
            ComparableCandidate(**{**asdict(c), "distance_m": d})
            for c, d in eligible
            if d <= used_radius
        ]
        selected = within
        if len(within) >= top_k or used_radius >= max_radius_m:
            break

    return _rank_candidates(
        target=target,
        candidates=selected,
        radius_initial_m=initial_radius,
        radius_used_m=used_radius,
        top_k=top_k,
        window_days=window_days,
    )


def find_comparables_postgis(
    conn: Any,
    target: TargetPropertyQuery,
    top_k: int = 5,
    window_days: int = 180,
    max_radius_m: float = 15_000.0,
) -> ComparableSearchResult:
    """Ejecuta el filtrado espacial directamente en PostgreSQL + PostGIS (`ST_DWithin` 25828)."""
    initial_radius = default_adaptive_radius_m(target.municipality_ine)
    compatible_types = (
        list(_APARTMENT_FAMILY)
        if target.property_type in _APARTMENT_FAMILY
        else (
            list(_HOUSE_FAMILY) if target.property_type in _HOUSE_FAMILY else [target.property_type]
        )
    )

    sql = """
        SELECT DISTINCT ON (f.property_entity_id)
            f.property_entity_id::text,
            f.municipality_ine,
            f.postal_code,
            f.neighborhood,
            f.operation,
            p.property_type,
            p.surface_m2,
            p.rooms,
            o.condition,
            p.year_built,
            f.asking_price_eur,
            f.asking_price_per_m2,
            ST_Y(p.geom) AS latitude,
            ST_X(p.geom) AS longitude,
            p.last_seen_at AS observed_at,
            ST_Distance(
                f.geom_utm,
                ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828)
            ) AS distance_m
        FROM l2_property_features AS f
        JOIN l1_properties AS p
          ON p.property_entity_id = f.property_entity_id
        LEFT JOIN LATERAL (
            SELECT condition
            FROM l1_listing_observations AS obs
            WHERE obs.property_entity_id = f.property_entity_id
            ORDER BY obs.observed_at DESC
            LIMIT 1
        ) AS o ON TRUE
        WHERE f.operation = %s
          AND p.property_type = ANY(%s)
          AND p.last_seen_at >= (%s::timestamptz - (%s || ' days')::interval)
          AND (%s::text IS NULL OR f.property_entity_id::text <> %s::text)
          AND ST_DWithin(
                f.geom_utm,
                ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828),
                %s
          )
        ORDER BY f.property_entity_id, f.as_of_date DESC;
    """

    radii = [initial_radius, initial_radius * 2.0, initial_radius * 4.0, max_radius_m]
    used_radius = initial_radius
    fetched: list[ComparableCandidate] = []

    for r in radii:
        used_radius = min(r, max_radius_m)
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    target.longitude,
                    target.latitude,
                    target.operation,
                    compatible_types,
                    target.reference_date,
                    str(window_days),
                    target.exclude_entity_id,
                    target.exclude_entity_id,
                    target.longitude,
                    target.latitude,
                    used_radius,
                ),
            )
            rows = cur.fetchall()

        fetched = [
            ComparableCandidate(
                property_entity_id=str(row[0]),
                municipality_ine=str(row[1]),
                postal_code=row[2],
                neighborhood=row[3],
                operation=str(row[4]),
                property_type=str(row[5]),
                surface_m2=float(row[6]),
                rooms=int(row[7]) if row[7] is not None else None,
                condition=row[8],
                year_built=int(row[9]) if row[9] is not None else None,
                asking_price_eur=float(row[10]),
                asking_price_per_m2=float(row[11]),
                latitude=float(row[12]),
                longitude=float(row[13]),
                observed_at=row[14],
                distance_m=float(row[15]),
            )
            for row in rows
        ]
        if len(fetched) >= top_k or used_radius >= max_radius_m:
            break

    return _rank_candidates(
        target=target,
        candidates=fetched,
        radius_initial_m=initial_radius,
        radius_used_m=used_radius,
        top_k=top_k,
        window_days=window_days,
    )


def load_sample_candidates() -> list[ComparableCandidate]:
    """Construye candidatos de muestra offline desde `SampleConnector`."""
    conn = SampleConnector()
    listings = conn.normalize(
        conn.fetch_raw(), default_observed_at=datetime(2026, 3, 1, tzinfo=UTC)
    )
    frames = build_l1_and_l2_frames(listings)
    props_by_id = {p["property_entity_id"]: p for p in frames.l1_properties.to_dicts()}
    cond_by_id = {
        o["property_entity_id"]: o["condition"] for o in frames.l1_observations.to_dicts()
    }

    candidates: list[ComparableCandidate] = []
    for f in frames.l2_property_features.to_dicts():
        p = props_by_id[f["property_entity_id"]]
        candidates.append(
            ComparableCandidate(
                property_entity_id=str(f["property_entity_id"]),
                municipality_ine=str(f["municipality_ine"]),
                postal_code=f["postal_code"],
                neighborhood=f["neighborhood"],
                operation=str(f["operation"]),
                property_type=str(p["property_type"]),
                surface_m2=float(p["surface_m2"]),
                rooms=int(p["rooms"]) if p["rooms"] is not None else None,
                condition=cond_by_id.get(f["property_entity_id"]),
                year_built=int(p["year_built"]) if p["year_built"] is not None else None,
                asking_price_eur=float(f["asking_price_eur"]),
                asking_price_per_m2=float(f["asking_price_per_m2"]),
                latitude=float(p["latitude"]),
                longitude=float(p["longitude"]),
                observed_at=p["last_seen_at"],
            )
        )
    return candidates


def format_comparables_markdown(result: ComparableSearchResult) -> str:
    """Formatea los comparables encontrados en una tabla Markdown clara."""
    if not result.comparables:
        return "_No se encontraron inmuebles comparables dentro del radio máximo._"
    lines = [
        "| Similitud | Barrio / CP | Tipo | m² | Hab. | Precio (€) | €/m² | Δ Dist. | Explicación |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in result.comparables:
        zone = f"{c.neighborhood or 's/d'} ({c.postal_code or '-'})"
        lines.append(
            f"| **{c.similarity_score:.1f}%** | {zone} | {c.property_type} | "
            f"{c.surface_m2:.0f} | {c.rooms if c.rooms is not None else '-'} | "
            f"{c.asking_price_eur:,.0f} € | {c.asking_price_per_m2:,.0f} | "
            f"{c.delta_distance_m:,.0f} m | {c.explanation} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI de demostración: `python -m src.ml.comparables [--from-db]`."""
    parser = argparse.ArgumentParser(description="Busca viviendas comparables en Gran Canaria.")
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Consulta directamente PostGIS (ST_DWithin en EPSG:25828).",
    )
    args = parser.parse_args()

    # Ejemplo: piso de 85 m² y 3 hab. cerca de Playa de Las Canteras
    target = TargetPropertyQuery(
        latitude=28.1385,
        longitude=-15.4360,
        municipality_ine="35016",
        operation="sale",
        property_type="flat",
        surface_m2=85.0,
        rooms=3,
        condition="good",
        year_built=1985,
        asking_price_eur=335_000.0,
        reference_date=datetime(2026, 3, 15, tzinfo=UTC),
    )

    if args.from_db:
        with get_connection(get_settings()) as conn:
            result = find_comparables_postgis(conn, target, top_k=5)
    else:
        candidates = load_sample_candidates()
        result = find_comparables_in_memory(target, candidates, top_k=5)

    print(
        f"Radio inicial: {result.radius_initial_m:.0f} m | "
        f"Radio usado: {result.radius_used_m:.0f} m | "
        f"Mediana comparables: {result.comparable_median_eur_m2} €/m² | "
        f"Precio implícito: {result.comparable_implied_price_eur} €"
    )
    if result.confidence_flags:
        print(f"Banderas de confianza: {', '.join(result.confidence_flags)}")
    print(format_comparables_markdown(result))


if __name__ == "__main__":
    main()
