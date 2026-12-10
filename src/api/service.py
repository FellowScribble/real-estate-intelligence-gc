"""Capa de servicio compartida entre FastAPI y el Dashboard Streamlit."""

import base64
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.analytics.eda import (
    compute_gran_canaria_eda,
    load_eda_inputs_from_db,
    load_eda_inputs_offline,
)
from src.analytics.market_trends import build_demo_gran_canaria_trends
from src.api.schemas import ComparablesRequest, PdfReportRequest, ValuateRequest
from src.config import get_settings
from src.ml.comparables import (
    ComparableSearchResult,
    TargetPropertyQuery,
    find_comparables_in_memory,
    find_comparables_postgis,
    load_sample_candidates,
)
from src.ml.opportunities import (
    MANDATORY_CAUTION_DISCLAIMER,
    DiscrepancyAlert,
    build_demo_discrepancy_scan,
)
from src.ml.train_valuation import DEFAULT_CHAMPION_PATH, run_full_valuation_benchmark
from src.ml.valuation_engine import PropertyValuationEngine, ValuationPrediction
from src.reporting.pdf_report import PropertyReportInput, generate_valuation_pdf
from src.warehouse.db import check_postgis_health, get_connection
from src.warehouse.municipalities import GRAN_CANARIA_MUNICIPALITIES, MUNICIPALITIES_BY_INE
from src.warehouse.pipeline import GRAN_CANARIA_HUBS, haversine_distance_m

# Coordenadas y referencias rápidas por zona típica de Gran Canaria (para formularios/API)
GC_PRESET_ZONES: dict[str, dict[str, Any]] = {
    "Las Canteras (35007)": {
        "municipality_ine": "35016",
        "postal_code": "35007",
        "latitude": 28.1392,
        "longitude": -15.4355,
        "notariado_m2": 3180.0,
        "vv_500m": 510,
    },
    "Triana / Vegueta (35002)": {
        "municipality_ine": "35016",
        "postal_code": "35002",
        "latitude": 28.1055,
        "longitude": -15.4158,
        "notariado_m2": 3050.0,
        "vv_500m": 210,
    },
    "Guanarteme (35010)": {
        "municipality_ine": "35016",
        "postal_code": "35010",
        "latitude": 28.1332,
        "longitude": -15.4426,
        "notariado_m2": 2920.0,
        "vv_500m": 340,
    },
    "Playa del Inglés / Meloneras (35100)": {
        "municipality_ine": "35019",
        "postal_code": "35100",
        "latitude": 27.7568,
        "longitude": -15.5734,
        "notariado_m2": 3150.0,
        "vv_500m": 260,
    },
    "Puerto Rico / Arguineguín (35130)": {
        "municipality_ine": "35012",
        "postal_code": "35130",
        "latitude": 27.7892,
        "longitude": -15.7128,
        "notariado_m2": 3340.0,
        "vv_500m": 195,
    },
    "Telde / San Gregorio (35200)": {
        "municipality_ine": "35026",
        "postal_code": "35200",
        "latitude": 27.9978,
        "longitude": -15.4175,
        "notariado_m2": 1790.0,
        "vv_500m": 28,
    },
    "Arucas (35400)": {
        "municipality_ine": "35006",
        "postal_code": "35400",
        "latitude": 28.1185,
        "longitude": -15.5234,
        "notariado_m2": 1620.0,
        "vv_500m": 18,
    },
    "Santa Brígida (35300)": {
        "municipality_ine": "35021",
        "postal_code": "35300",
        "latitude": 28.0462,
        "longitude": -15.4812,
        "notariado_m2": 1950.0,
        "vv_500m": 22,
    },
    "Vecindario / Santa Lucía (35110)": {
        "municipality_ine": "35022",
        "postal_code": "35110",
        "latitude": 27.8445,
        "longitude": -15.4442,
        "notariado_m2": 1540.0,
        "vv_500m": 34,
    },
    "Tejeda / Medianías (35360)": {
        "municipality_ine": "35025",
        "postal_code": "35360",
        "latitude": 27.9974,
        "longitude": -15.6148,
        "notariado_m2": 1320.0,
        "vv_500m": 44,
    },
}

_PRESET_BY_CP: dict[str, dict[str, Any]] = {v["postal_code"]: v for v in GC_PRESET_ZONES.values()}

_DEFAULT_NOTARIADO_BY_SEGMENT: dict[str, float] = {
    "Las Palmas": 3050.0,
    "Sur Turístico": 3200.0,
    "Área Metropolitana": 1790.0,
    "Sureste": 1540.0,
    "Medianías": 1350.0,
    "Norte / Noroeste": 1580.0,
    "Oeste": 1280.0,
}

_DEFAULT_SPREAD_BY_SEGMENT: dict[str, float] = {
    "Las Palmas": 18.4,
    "Sur Turístico": 15.2,
    "Área Metropolitana": 14.1,
    "Sureste": 14.4,
    "Medianías": 11.8,
    "Norte / Noroeste": 10.6,
    "Oeste": 10.2,
}

# Centroides geográficos (WGS84) de los 21 municipios oficiales de Gran Canaria
GC_MUNICIPALITY_COORDS: dict[str, tuple[float, float]] = {
    "35001": (28.1003, -15.7014),  # Agaete
    "35002": (27.9054, -15.4461),  # Agüimes
    "35005": (28.0203, -15.6458),  # Artenara
    "35006": (28.1185, -15.5234),  # Arucas
    "35008": (28.1069, -15.5625),  # Firgas
    "35009": (28.1444, -15.6561),  # Gáldar
    "35011": (27.9219, -15.4411),  # Ingenio
    "35012": (27.8124, -15.7248),  # Mogán
    "35013": (28.1103, -15.5836),  # Moya
    "35016": (28.1235, -15.4363),  # Las Palmas de Gran Canaria
    "35019": (27.7689, -15.5860),  # San Bartolomé de Tirajana
    "35020": (27.9889, -15.7800),  # La Aldea de San Nicolás
    "35021": (28.0339, -15.5008),  # Santa Brígida
    "35022": (27.8445, -15.4442),  # Santa Lucía de Tirajana
    "35023": (28.1389, -15.6328),  # Santa María de Guía
    "35025": (27.9974, -15.6148),  # Tejeda
    "35026": (27.9978, -15.4175),  # Telde
    "35027": (28.0592, -15.5472),  # Teror
    "35031": (28.0500, -15.5750),  # Valleseco
    "35032": (27.9897, -15.4981),  # Valsequillo de Gran Canaria
    "35033": (28.0094, -15.5333),  # Vega de San Mateo
}


class RealEstateIntelligenceService:
    """Fachada unificada de inferencia y analítica (PostGIS en vivo con respaldo offline)."""

    def __init__(self, champion_path: Path = DEFAULT_CHAMPION_PATH) -> None:
        self.champion_path = champion_path
        self._engine: PropertyValuationEngine | None = None

    def get_engine(self) -> PropertyValuationEngine:
        """Carga el Champion guardado en disco o entrena uno rápido reproducible si no existe."""
        if self._engine is not None:
            return self._engine

        if self.champion_path.exists():
            self._engine = PropertyValuationEngine.load(self.champion_path)
            return self._engine

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out = run_full_valuation_benchmark(
                tracking_uri=(tmp / "mlruns").as_uri(),
                experiment_name="api-bootstrap",
                n_samples=260,
                seed=42,
                l3_output_dir=tmp / "l3",
                champion_output_path=tmp / "champion.joblib",
                fast_mode=True,
            )
            self._engine = out.engine
            return self._engine

    def check_health(self) -> dict[str, Any]:
        """Comprueba salud de PostgreSQL/PostGIS y del modelo Champion activo."""
        engine = self.get_engine()
        pg_ok = False
        postgis_ver: str | None = None
        try:
            health = check_postgis_health(get_settings())
            pg_ok = True
            postgis_ver = health["postgis_version"]
        except Exception:
            pg_ok = False

        return {
            "status": "ok",
            "postgres_connected": pg_ok,
            "postgis_version": postgis_ver,
            "active_model_name": engine.model_name,
            "active_model_version": engine.model_version,
            "dataset_version": engine.dataset_version,
        }

    def _lookup_postgis_vv_500m(self, latitude: float, longitude: float) -> int | None:
        """Consulta el recuento real de VV (ISTAC) a <= 500 m en PostGIS si la BD está activa."""
        try:
            with get_connection(get_settings()) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM l1_vv_registry
                    WHERE ST_DWithin(
                        geom_utm,
                        ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828),
                        500.0
                    );
                    """,
                    (longitude, latitude),
                )
                row = cur.fetchone()
                return int(row[0]) if row is not None else None
        except Exception:
            return None

    def valuate(self, req: ValuateRequest) -> tuple[ValuationPrediction, int, float]:
        """Prepara features territoriales de Gran Canaria y ejecuta Modelo A + SHAP."""
        muni = MUNICIPALITIES_BY_INE[req.municipality_ine]
        preset = _PRESET_BY_CP.get(req.postal_code)

        lat = (
            req.latitude
            if req.latitude is not None
            else (float(preset["latitude"]) if preset else 28.1235)
        )
        lon = (
            req.longitude
            if req.longitude is not None
            else (float(preset["longitude"]) if preset else -15.4363)
        )

        # Prioridad: valor explícito -> PostGIS real (10.779 VV) -> preset de zona
        vv_500m = req.vv_count_500m
        if vv_500m is None:
            pg_vv = self._lookup_postgis_vv_500m(lat, lon)
            if pg_vv is not None and pg_vv > 0:
                vv_500m = pg_vv
            else:
                vv_500m = int(preset["vv_500m"]) if preset else 40

        notariado_m2 = req.notariado_closing_price_per_m2
        if notariado_m2 is None:
            notariado_m2 = (
                float(preset["notariado_m2"])
                if preset
                else _DEFAULT_NOTARIADO_BY_SEGMENT.get(muni.zone_segment, 2000.0)
            )

        features: dict[str, Any] = {
            "surface_m2": req.surface_m2,
            "rooms": req.rooms,
            "bathrooms": req.bathrooms,
            "floor": req.floor,
            "year_built": req.year_built,
            "dist_las_canteras_m": round(
                haversine_distance_m(lat, lon, *GRAN_CANARIA_HUBS["las_canteras"]), 1
            ),
            "dist_triana_m": round(haversine_distance_m(lat, lon, *GRAN_CANARIA_HUBS["triana"]), 1),
            "dist_maspalomas_m": round(
                haversine_distance_m(lat, lon, *GRAN_CANARIA_HUBS["maspalomas"]), 1
            ),
            "dist_airport_lpa_m": round(
                haversine_distance_m(lat, lon, *GRAN_CANARIA_HUBS["airport_lpa"]), 1
            ),
            "vv_count_500m": vv_500m,
            "notariado_closing_price_per_m2": notariado_m2,
            "has_elevator": req.has_elevator,
            "has_terrace": req.has_terrace,
            "has_garage": req.has_garage,
            "has_pool": req.has_pool,
            "has_sea_view": req.has_sea_view,
            "municipality_ine": req.municipality_ine,
            "zone_segment": muni.zone_segment,
            "postal_code": req.postal_code,
            "property_type": req.property_type,
            "condition": req.condition,
        }

        prediction = self.get_engine().valuate(
            features,
            asking_price_eur=req.asking_price_eur,
            top_k_shap=5,
        )
        return prediction, vv_500m, notariado_m2

    def find_comparables(self, req: ComparablesRequest) -> tuple[ComparableSearchResult, str]:
        """Busca comparables usando PostGIS `ST_DWithin` o respaldo offline en memoria."""
        req.check_bbox()
        query = TargetPropertyQuery(
            latitude=req.latitude,
            longitude=req.longitude,
            municipality_ine=req.municipality_ine,
            operation=req.operation,
            property_type=req.property_type,
            surface_m2=req.surface_m2,
            rooms=req.rooms,
            condition=req.condition,
            year_built=req.year_built,
            asking_price_eur=req.asking_price_eur,
            reference_date=datetime.now(UTC),
        )
        try:
            with get_connection(get_settings()) as conn:
                res = find_comparables_postgis(conn, query, top_k=req.top_k, window_days=365)
                if res.comparables:
                    return res, "postgis"
        except Exception:
            pass

        # Respaldo determinista offline (tests/CI o BD vacía)
        query_sample = TargetPropertyQuery(
            latitude=req.latitude,
            longitude=req.longitude,
            municipality_ine=req.municipality_ine,
            operation=req.operation,
            property_type=req.property_type,
            surface_m2=req.surface_m2,
            rooms=req.rooms,
            condition=req.condition,
            year_built=req.year_built,
            asking_price_eur=req.asking_price_eur,
            reference_date=datetime(2026, 3, 15, tzinfo=UTC),
        )
        res = find_comparables_in_memory(query_sample, load_sample_candidates(), top_k=req.top_k)
        return res, "offline_sample"

    def get_market_trends(self, zone_type: str = "postal_code") -> list[dict[str, Any]]:
        """Devuelve tendencias separando precio anunciado, Notariado e ISTAC."""
        summaries = build_demo_gran_canaria_trends(zone_type=zone_type)
        return [s.to_dict() for s in summaries]

    def get_opportunities(self, signal: str | None = None) -> tuple[str, list[DiscrepancyAlert]]:
        """Devuelve alertas estadísticas con cautelas explícitas (nunca 'gangas')."""
        alerts = build_demo_discrepancy_scan()
        if signal:
            alerts = [a for a in alerts if signal in a.signals]
        return MANDATORY_CAUTION_DISCLAIMER, alerts

    def get_territory_vv_summary(self) -> dict[str, Any]:
        """Devuelve distribución de Viviendas Vacacionales (ISTAC) y referencias territoriales."""
        source_backend = "offline_sample"
        try:
            l2_df, vv_df, not_df = load_eda_inputs_from_db()
            if vv_df.height > 0:
                source_backend = "postgis"
            else:
                l2_df, vv_df, not_df = load_eda_inputs_offline()
        except Exception:
            l2_df, vv_df, not_df = load_eda_inputs_offline()

        eda = compute_gran_canaria_eda(l2_df, vv_df, not_df)
        vv_rows = {
            row["municipality_ine"]: row for row in eda.vv_pressure_by_municipality.to_dicts()
        }

        municipalities: list[dict[str, Any]] = []
        total_vv = 0
        total_beds = 0
        for muni in GRAN_CANARIA_MUNICIPALITIES:
            row = vv_rows.get(muni.ine_code)
            vv_count = int(row["vv_count"]) if row else 0
            beds = int(row["total_beds"]) if row else 0
            total_vv += vv_count
            total_beds += beds
            lat, lon = GC_MUNICIPALITY_COORDS[muni.ine_code]
            municipalities.append(
                {
                    "municipality_ine": muni.ine_code,
                    "municipality_name": muni.name,
                    "zone_segment": muni.zone_segment,
                    "vv_count": vv_count,
                    "total_beds": beds,
                    "notariado_closing_eur_m2": _DEFAULT_NOTARIADO_BY_SEGMENT.get(
                        muni.zone_segment, 1800.0
                    ),
                    "asking_vs_closing_spread_pct": _DEFAULT_SPREAD_BY_SEGMENT.get(
                        muni.zone_segment, 12.5
                    ),
                    "latitude": lat,
                    "longitude": lon,
                }
            )

        municipalities.sort(key=lambda item: item["vv_count"], reverse=True)
        return {
            "source_backend": source_backend,
            "total_vv": total_vv,
            "total_beds": total_beds,
            "municipalities": municipalities,
        }

    def generate_pdf_report(self, req: PdfReportRequest) -> bytes:
        """Ejecuta valoración + comparables y genera el dossier PDF A4 en memoria (RGPD)."""
        pred, vv_500m, notariado_m2 = self.valuate(req)

        preset = _PRESET_BY_CP.get(req.postal_code)
        muni_lat, muni_lon = GC_MUNICIPALITY_COORDS.get(req.municipality_ine, (28.1235, -15.4363))
        lat = (
            req.latitude
            if req.latitude is not None
            else (float(preset["latitude"]) if preset else muni_lat)
        )
        lon = (
            req.longitude
            if req.longitude is not None
            else (float(preset["longitude"]) if preset else muni_lon)
        )

        comp_req = ComparablesRequest(
            latitude=lat,
            longitude=lon,
            municipality_ine=req.municipality_ine,
            operation="sale",
            property_type=req.property_type,
            surface_m2=req.surface_m2,
            rooms=req.rooms,
            condition=req.condition,
            year_built=req.year_built,
            asking_price_eur=req.asking_price_eur,
            top_k=5,
        )
        comp_res, _ = self.find_comparables(comp_req)
        comp_dicts = [c.to_dict() for c in comp_res.comparables]

        decoded_photos: list[tuple[str, bytes]] = []
        for item in req.photos[:6]:
            raw_b64 = item.data_base64
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            try:
                decoded_photos.append((item.filename, base64.b64decode(raw_b64, validate=True)))
            except Exception:
                continue

        report_input = PropertyReportInput(
            address_label=req.address_label,
            municipality_ine=req.municipality_ine,
            postal_code=req.postal_code,
            property_type=req.property_type,
            condition=req.condition,
            surface_m2=req.surface_m2,
            rooms=req.rooms,
            bathrooms=req.bathrooms,
            floor=req.floor,
            year_built=req.year_built,
            has_elevator=req.has_elevator,
            has_terrace=req.has_terrace,
            has_garage=req.has_garage,
            has_pool=req.has_pool,
            has_sea_view=req.has_sea_view,
            vv_count_500m=vv_500m,
            notariado_closing_eur_m2=notariado_m2,
            photos=decoded_photos,
        )
        return generate_valuation_pdf(report_input, pred, comp_dicts)


_DEFAULT_SERVICE = RealEstateIntelligenceService()


def get_service() -> RealEstateIntelligenceService:
    """Dependencia inyectable de FastAPI para facilitar tests y overrides."""
    return _DEFAULT_SERVICE
