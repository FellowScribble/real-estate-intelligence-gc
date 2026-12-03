"""Conector oficial para el Registro de Viviendas Vacacionales (datos.canarias.es / ISTAC)."""

import csv
import io
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import polars as pl

from src.ingestion.base import L0SnapshotStore
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE, is_within_gc_bbox

CKAN_PACKAGE_SHOW_URL = (
    "https://datos.canarias.es/catalogos/general/api/3/action/package_show"
    "?id=establecimientos-extrahoteleros-de-tipologia-vivienda-vacacional-inscritos-en-el-registro"
)


def _normalize_text(text: str) -> str:
    """Elimina tildes y espacios extra para emparejar nombres de municipios de forma robusta."""
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


_GC_NAME_TO_INE: dict[str, str] = {
    _normalize_text(m.name): m.ine_code for m in MUNICIPALITIES_BY_INE.values()
}

# Variantes habituales de nombres de municipios de Gran Canaria en registros oficiales
_GC_NAME_ALIASES: dict[str, str] = {
    "palmas de gran canaria, las": "35016",
    "las palmas": "35016",
    "aldea de san nicolas, la": "35020",
    "san nicolas de tolentino": "35020",
    "santa lucia": "35022",
    "santa maria de guia de gran canaria": "35023",
    "guia": "35023",
    "valsequillo": "35032",
    "san mateo": "35033",
}
_GC_NAME_TO_INE.update(_GC_NAME_ALIASES)


@dataclass(frozen=True)
class VVRecord:
    """Registro limpio L1 de una Vivienda Vacacional inscrita en Gran Canaria (cero PII)."""

    vv_code: str
    municipality_ine: str
    bed_capacity: int | None
    property_modality: str | None
    latitude: float
    longitude: float
    observed_at: datetime


class ISTACViviendasVacacionalesConnector:
    """Descarga y normaliza el Registro General Turístico de Viviendas Vacacionales para GC."""

    source_name = "istac_vv_registry"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def discover_latest_csv_url(self, client: httpx.Client) -> str:
        """Consulta la API CKAN de datos.canarias.es y localiza el último recurso CSV."""
        resp = client.get(CKAN_PACKAGE_SHOW_URL, timeout=20.0)
        resp.raise_for_status()
        payload = resp.json()
        resources = payload.get("result", {}).get("resources", [])
        for resource in resources:
            fmt = str(resource.get("format", "")).upper()
            url = str(resource.get("url", ""))
            if fmt == "CSV" or url.lower().endswith(".csv"):
                return url
        raise RuntimeError("No se encontró ningún recurso CSV activo en el dataset VV de CKAN.")

    def fetch_csv_text(self, csv_url: str | None = None) -> str:
        """Descarga el CSV oficial del registro de viviendas vacacionales."""
        own_client = self._client is None
        client = self._client or httpx.Client(follow_redirects=True)
        try:
            url = csv_url or self.discover_latest_csv_url(client)
            resp = client.get(url, timeout=45.0)
            resp.raise_for_status()
            return resp.text
        finally:
            if own_client:
                client.close()

    def parse_gran_canaria_csv(
        self,
        csv_text: str,
        observed_at: datetime | None = None,
    ) -> list[VVRecord]:
        """Parsea el CSV oficial, filtra a Gran Canaria y descarta cualquier dato personal."""
        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        sample_line = csv_text.splitlines()[0] if csv_text.strip() else ""
        delimiter = ";" if sample_line.count(";") > sample_line.count(",") else ","

        reader = csv.DictReader(io.StringIO(csv_text), delimiter=delimiter)
        records: list[VVRecord] = []

        for row in reader:
            norm_row: dict[str, str] = {
                _normalize_text(k): (v or "").strip() for k, v in row.items() if k
            }
            isla_raw = _normalize_text(norm_row.get("direccion_isla_nombre", ""))
            if isla_raw and isla_raw != "gran canaria":
                continue

            municipality_raw = (
                norm_row.get("direccion_municipio_nombre")
                or norm_row.get("municipio")
                or norm_row.get("direccion_municipio")
                or norm_row.get("municipality")
                or ""
            )
            ine_code = _GC_NAME_TO_INE.get(_normalize_text(municipality_raw))
            if ine_code is None:
                continue

            lat_raw = (norm_row.get("latitud") or norm_row.get("latitude") or "").replace(",", ".")
            lon_raw = (norm_row.get("longitud") or norm_row.get("longitude") or "").replace(
                ",", "."
            )
            try:
                lat = float(lat_raw)
                lon = float(lon_raw)
            except ValueError:
                continue

            if not is_within_gc_bbox(lat, lon):
                continue

            vv_code = (
                norm_row.get("establecimiento_id")
                or norm_row.get("signatura")
                or norm_row.get("codigo")
                or norm_row.get("vv_code")
                or f"vv-{ine_code}-{len(records) + 1}"
            )
            plazas_raw = norm_row.get("plazas") or norm_row.get("bed_capacity") or ""
            plazas = int(float(plazas_raw)) if plazas_raw.replace(".", "", 1).isdigit() else None
            modality = (
                norm_row.get("establecimiento_tipologia")
                or norm_row.get("modalidad")
                or norm_row.get("tipologia")
                or None
            )

            records.append(
                VVRecord(
                    vv_code=vv_code,
                    municipality_ine=ine_code,
                    bed_capacity=plazas,
                    property_modality=modality,
                    latitude=lat,
                    longitude=lon,
                    observed_at=obs_dt,
                )
            )
        return records

    def run_from_csv_text(
        self,
        csv_text: str,
        snapshot_store: L0SnapshotStore | None = None,
        observed_at: datetime | None = None,
    ) -> pl.DataFrame:
        """Normaliza un CSV de VV, guarda snapshot L0 limpio y devuelve DataFrame Polars."""
        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        records = self.parse_gran_canaria_csv(csv_text, observed_at=obs_dt)

        rows: list[dict[str, Any]] = [
            {
                "vv_code": r.vv_code,
                "municipality_ine": r.municipality_ine,
                "bed_capacity": r.bed_capacity,
                "property_modality": r.property_modality,
                "latitude": r.latitude,
                "longitude": r.longitude,
                "observed_at": r.observed_at.isoformat(),
            }
            for r in records
        ]

        if snapshot_store is not None:
            snapshot_store.write_jsonl_snapshot(
                source_name=self.source_name,
                source_type="official",
                records=rows,
                observed_at=obs_dt,
            )

        return pl.DataFrame(rows) if rows else pl.DataFrame()
