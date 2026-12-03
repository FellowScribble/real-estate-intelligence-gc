"""Conector determinista offline para tests, CI y demos sin credenciales externas."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.ingestion.base import BaseListingsConnector
from src.quality.schemas import CanonicalListing, build_listing_uid

DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "listings_gc_sample.json"


class SampleConnector(BaseListingsConnector):
    """Lee el dataset sintético reproducible de Gran Canaria en `data/sample/`."""

    source_name = "sample_gc"

    def __init__(self, sample_path: Path = DEFAULT_SAMPLE_PATH) -> None:
        self.sample_path = sample_path

    def fetch_raw(self) -> list[dict[str, Any]]:
        """Carga los anuncios de muestra locales sin requerir conexión a Internet."""
        if not self.sample_path.exists():
            raise FileNotFoundError(f"No existe el archivo de muestra: {self.sample_path}")
        payload = json.loads(self.sample_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("El dataset de muestra debe ser una lista JSON de anuncios.")
        return payload

    def normalize(
        self,
        raw_records: list[dict[str, Any]],
        default_observed_at: datetime,
    ) -> list[CanonicalListing]:
        """Normaliza cada anuncio de muestra al contrato canónico L1."""
        normalized: list[CanonicalListing] = []
        for rec in raw_records:
            src = str(rec.get("source_name") or self.source_name)
            src_id = str(rec["source_listing_id"])
            observed = rec.get("observed_at") or default_observed_at
            normalized.append(
                CanonicalListing(
                    listing_uid=build_listing_uid(src, src_id),
                    source_name=src,
                    source_listing_id=src_id,
                    observed_at=observed,
                    operation=rec["operation"],
                    property_type=rec["property_type"],
                    price_eur=float(rec["price_eur"]),
                    surface_m2=float(rec["surface_m2"]),
                    rooms=rec.get("rooms"),
                    bathrooms=rec.get("bathrooms"),
                    floor=rec.get("floor"),
                    has_elevator=rec.get("has_elevator"),
                    condition=rec.get("condition"),
                    year_built=rec.get("year_built"),
                    municipality_ine=str(rec["municipality_ine"]),
                    postal_code=rec.get("postal_code"),
                    neighborhood=rec.get("neighborhood"),
                    latitude=float(rec["latitude"]),
                    longitude=float(rec["longitude"]),
                    has_terrace=rec.get("has_terrace"),
                    has_garage=rec.get("has_garage"),
                    has_pool=rec.get("has_pool"),
                    has_sea_view=rec.get("has_sea_view"),
                    is_active=bool(rec.get("is_active", True)),
                )
            )
        return normalized
