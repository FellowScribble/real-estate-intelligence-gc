"""Pipeline de transformación L0 -> L1 -> L2, Entity Resolution e historial de precios."""

import math
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

import polars as pl

from src.ingestion.official.istac_vv import VVRecord
from src.quality.schemas import CanonicalListing

# Puntos de referencia estratégicos de Gran Canaria (lat, lon en EPSG:4326)
GRAN_CANARIA_HUBS: dict[str, tuple[float, float]] = {
    "las_canteras": (28.1387, -15.4366),
    "triana": (28.1052, -15.4163),
    "maspalomas": (27.7406, -15.5861),
    "airport_lpa": (27.9319, -15.3866),
}


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula la distancia geodésica aproximada en metros entre dos coordenadas WGS84."""
    earth_radius_m = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _is_same_physical_property(
    candidate: CanonicalListing,
    anchor: CanonicalListing,
    max_distance_m: float = 50.0,
    max_surface_diff_ratio: float = 0.10,
) -> bool:
    """Regla determinista de Entity Resolution multi-fuente (distancia + atributos físicos)."""
    if candidate.listing_uid == anchor.listing_uid:
        return True
    if candidate.municipality_ine != anchor.municipality_ine:
        return False
    if candidate.operation != anchor.operation:
        return False
    if candidate.property_type != anchor.property_type:
        return False
    if candidate.rooms is not None and anchor.rooms is not None and candidate.rooms != anchor.rooms:
        return False

    surface_diff = abs(candidate.surface_m2 - anchor.surface_m2) / max(
        candidate.surface_m2, anchor.surface_m2
    )
    if surface_diff > max_surface_diff_ratio:
        return False

    dist_m = haversine_distance_m(
        candidate.latitude, candidate.longitude, anchor.latitude, anchor.longitude
    )
    return dist_m <= max_distance_m


@dataclass
class WarehouseFrames:
    """Tablas resultantes de la transformación L1 y L2 en Polars."""

    l1_observations: pl.DataFrame
    l1_properties: pl.DataFrame
    l2_property_features: pl.DataFrame


def resolve_property_entities(
    listings: list[CanonicalListing],
    max_distance_m: float = 50.0,
    max_surface_diff_ratio: float = 0.10,
) -> list[tuple[str, CanonicalListing]]:
    """Asigna un `property_entity_id` canónico unificando duplicados entre fuentes."""
    ordered = sorted(listings, key=lambda item: (item.observed_at, item.listing_uid))
    anchors: list[tuple[str, CanonicalListing]] = []
    assigned: list[tuple[str, CanonicalListing]] = []

    for item in ordered:
        matched_entity_id: str | None = None
        for entity_id, anchor in anchors:
            if _is_same_physical_property(
                item,
                anchor,
                max_distance_m=max_distance_m,
                max_surface_diff_ratio=max_surface_diff_ratio,
            ):
                matched_entity_id = entity_id
                break

        if matched_entity_id is None:
            seed = f"gc-entity::{item.municipality_ine}::{item.listing_uid}"
            matched_entity_id = str(uuid5(NAMESPACE_URL, seed))
            anchors.append((matched_entity_id, item))

        assigned.append((matched_entity_id, item))

    return assigned


def build_l1_and_l2_frames(
    listings: list[CanonicalListing],
    vv_records: list[VVRecord] | None = None,
) -> WarehouseFrames:
    """Construye L1 (observaciones + entidades deduplicadas) y L2 (features analíticas GC)."""
    if not listings:
        empty = pl.DataFrame()
        return WarehouseFrames(empty, empty, empty)

    resolved = resolve_property_entities(listings)
    vv_list = vv_records or []

    obs_rows: list[dict[str, object]] = []
    grouped: dict[str, list[CanonicalListing]] = {}

    for entity_id, item in resolved:
        grouped.setdefault(entity_id, []).append(item)
        obs_rows.append(
            {
                "property_entity_id": entity_id,
                "listing_uid": item.listing_uid,
                "source_name": item.source_name,
                "observed_at": item.observed_at,
                "operation": item.operation.value,
                "property_type": item.property_type.value,
                "price_eur": item.price_eur,
                "surface_m2": item.surface_m2,
                "price_per_m2": item.price_per_m2,
                "rooms": item.rooms,
                "bathrooms": item.bathrooms,
                "floor": item.floor,
                "has_elevator": item.has_elevator,
                "condition": item.condition.value if item.condition else None,
                "year_built": item.year_built,
                "municipality_ine": item.municipality_ine,
                "postal_code": item.postal_code,
                "neighborhood": item.neighborhood,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "is_active": item.is_active,
            }
        )

    prop_rows: list[dict[str, object]] = []
    l2_rows: list[dict[str, object]] = []

    for entity_id, history in grouped.items():
        history_sorted = sorted(history, key=lambda x: x.observed_at)
        first_obs = history_sorted[0]
        latest_obs = history_sorted[-1]

        days_on_market = max(0, (latest_obs.observed_at - first_obs.observed_at).days)

        # Contamos bajadas estrictas de precio a lo largo de la línea temporal
        price_drop_count = 0
        prev_price = first_obs.price_eur
        for obs in history_sorted[1:]:
            if obs.price_eur < prev_price:
                price_drop_count += 1
            prev_price = obs.price_eur

        cumulative_change_pct = round(
            ((latest_obs.price_eur - first_obs.price_eur) / first_obs.price_eur) * 100.0,
            2,
        )
        source_count = len({obs.source_name for obs in history_sorted})

        prop_rows.append(
            {
                "property_entity_id": entity_id,
                "municipality_ine": latest_obs.municipality_ine,
                "postal_code": latest_obs.postal_code,
                "neighborhood": latest_obs.neighborhood,
                "property_type": latest_obs.property_type.value,
                "surface_m2": latest_obs.surface_m2,
                "rooms": latest_obs.rooms,
                "bathrooms": latest_obs.bathrooms,
                "year_built": latest_obs.year_built,
                "latitude": latest_obs.latitude,
                "longitude": latest_obs.longitude,
                "first_seen_at": first_obs.observed_at,
                "last_seen_at": latest_obs.observed_at,
                "observation_count": len(history_sorted),
                "source_count": source_count,
            }
        )

        # Distancias métricas a polos estratégicos de Gran Canaria
        hub_dists = {
            f"dist_{hub}_m": round(
                haversine_distance_m(latest_obs.latitude, latest_obs.longitude, h_lat, h_lon),
                1,
            )
            for hub, (h_lat, h_lon) in GRAN_CANARIA_HUBS.items()
        }

        # Densidad de Viviendas Vacacionales (ISTAC) en radios de 250m y 500m
        vv_250m = 0
        vv_500m = 0
        for vv in vv_list:
            d_vv = haversine_distance_m(
                latest_obs.latitude, latest_obs.longitude, vv.latitude, vv.longitude
            )
            if d_vv <= 250.0:
                vv_250m += 1
            if d_vv <= 500.0:
                vv_500m += 1

        l2_rows.append(
            {
                "property_entity_id": entity_id,
                "as_of_date": latest_obs.observed_at.date(),
                "operation": latest_obs.operation.value,
                "municipality_ine": latest_obs.municipality_ine,
                "postal_code": latest_obs.postal_code,
                "neighborhood": latest_obs.neighborhood,
                "asking_price_eur": latest_obs.price_eur,
                "asking_price_per_m2": latest_obs.price_per_m2,
                "days_on_market": days_on_market,
                "price_drop_count": price_drop_count,
                "cumulative_price_change_pct": cumulative_change_pct,
                "is_active": latest_obs.is_active,
                **hub_dists,
                "vv_count_250m": vv_250m,
                "vv_count_500m": vv_500m,
            }
        )

    return WarehouseFrames(
        l1_observations=pl.DataFrame(obs_rows),
        l1_properties=pl.DataFrame(prop_rows),
        l2_property_features=pl.DataFrame(l2_rows),
    )
