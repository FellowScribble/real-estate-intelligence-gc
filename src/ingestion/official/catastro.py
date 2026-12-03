"""Conector oficial para Catastro INSPIRE (Edificios `BU` de los 21 municipios de GC)."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import polars as pl

from src.ingestion.base import L0SnapshotStore
from src.warehouse.municipalities import is_valid_gc_municipality, is_within_gc_bbox

CATASTRO_BU_ATOM_ROOT_URL = (
    "https://www.catastro.hacienda.gob.es/INSPIRE/buildings/ES.SDGC.bu.atom.xml"
)
CATASTRO_PROVINCE_35_ATOM_URL = (
    "https://www.catastro.hacienda.gob.es/INSPIRE/buildings/35/ES.SDGC.bu.atom_35.xml"
)


@dataclass(frozen=True)
class CatastroBuildingRecord:
    """Atributos técnicos clave de un edificio oficial del Catastro INSPIRE."""

    cadastral_ref: str
    municipality_ine: str
    year_built: int | None
    built_area_m2: float | None
    dwelling_count: int | None
    current_use: str | None
    latitude: float
    longitude: float
    observed_at: datetime


def _local_tag(tag: str) -> str:
    """Devuelve el nombre de etiqueta XML sin namespace (`{uri}tag` -> `tag`)."""
    return tag.rsplit("}", 1)[-1]


def _find_first_text(elem: ET.Element, target_local_name: str) -> str | None:
    """Busca recursivamente el primer subelemento cuyo nombre local coincida."""
    for child in elem.iter():
        if _local_tag(child.tag) == target_local_name and child.text and child.text.strip():
            return child.text.strip()
    return None


class CatastroINSPIREConnector:
    """Descarga y parsea edificios (`BU`) del servicio ATOM/GML del Catastro para Gran Canaria."""

    source_name = "catastro_inspire_bu"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def find_municipality_zip_url(
        self,
        municipality_ine: str = "35016",
        province_atom_xml: str | None = None,
    ) -> str:
        """Localiza el enlace ZIP/GML de un municipio de Gran Canaria en el feed ATOM de Las Palmas."""
        if not is_valid_gc_municipality(municipality_ine):
            raise ValueError(f"El código INE '{municipality_ine}' no pertenece a Gran Canaria.")

        xml_text = province_atom_xml
        if xml_text is None:
            own_client = self._client is None
            client = self._client or httpx.Client(follow_redirects=True)
            try:
                resp = client.get(CATASTRO_PROVINCE_35_ATOM_URL, timeout=30.0)
                resp.raise_for_status()
                xml_text = resp.text
            finally:
                if own_client:
                    client.close()

        root = ET.fromstring(xml_text)
        for entry in root.iter():
            if _local_tag(entry.tag) != "entry":
                continue
            title = _find_first_text(entry, "title") or ""
            for child in entry:
                if _local_tag(child.tag) == "link":
                    href = child.attrib.get("href", "")
                    if municipality_ine in title or municipality_ine in href:
                        return href

        raise LookupError(
            f"No se encontró enlace de descarga INSPIRE para el municipio '{municipality_ine}'."
        )

    def parse_buildings_gml(
        self,
        gml_text: str,
        municipality_ine: str,
        observed_at: datetime | None = None,
    ) -> list[CatastroBuildingRecord]:
        """Extrae referencia catastral, año de construcción, m², viviendas y centroide de GML `BU`."""
        if not is_valid_gc_municipality(municipality_ine):
            raise ValueError(f"El código INE '{municipality_ine}' no pertenece a Gran Canaria.")

        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        root = ET.fromstring(gml_text)
        buildings: list[CatastroBuildingRecord] = []

        for elem in root.iter():
            if _local_tag(elem.tag) != "Building":
                continue

            ref = _find_first_text(elem, "localId")
            if not ref:
                continue

            beginning = _find_first_text(elem, "beginning")
            year_built: int | None = None
            if beginning and len(beginning) >= 4 and beginning[:4].isdigit():
                parsed_year = int(beginning[:4])
                if 1500 <= parsed_year <= 2100:
                    year_built = parsed_year

            area_raw = _find_first_text(elem, "value")
            built_area: float | None = None
            if area_raw:
                try:
                    built_area = float(area_raw)
                except ValueError:
                    built_area = None

            dwellings_raw = _find_first_text(elem, "numberOfDwellings")
            dwellings = int(dwellings_raw) if dwellings_raw and dwellings_raw.isdigit() else None
            current_use = _find_first_text(elem, "currentUse")

            pos_text = _find_first_text(elem, "pos")
            if not pos_text:
                continue
            coords = pos_text.split()
            if len(coords) < 2:
                continue
            lat, lon = float(coords[0]), float(coords[1])
            if not is_within_gc_bbox(lat, lon):
                continue

            buildings.append(
                CatastroBuildingRecord(
                    cadastral_ref=ref,
                    municipality_ine=municipality_ine,
                    year_built=year_built,
                    built_area_m2=built_area,
                    dwelling_count=dwellings,
                    current_use=current_use,
                    latitude=lat,
                    longitude=lon,
                    observed_at=obs_dt,
                )
            )

        return buildings

    def run_from_gml_text(
        self,
        gml_text: str,
        municipality_ine: str,
        snapshot_store: L0SnapshotStore | None = None,
        observed_at: datetime | None = None,
    ) -> pl.DataFrame:
        """Parsea edificios GML, persiste snapshot L0 y devuelve DataFrame Polars."""
        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        buildings = self.parse_buildings_gml(
            gml_text=gml_text,
            municipality_ine=municipality_ine,
            observed_at=obs_dt,
        )
        rows: list[dict[str, Any]] = [
            {
                "cadastral_ref": b.cadastral_ref,
                "municipality_ine": b.municipality_ine,
                "year_built": b.year_built,
                "built_area_m2": b.built_area_m2,
                "dwelling_count": b.dwelling_count,
                "current_use": b.current_use,
                "latitude": b.latitude,
                "longitude": b.longitude,
                "observed_at": b.observed_at.isoformat(),
            }
            for b in buildings
        ]
        if snapshot_store is not None:
            snapshot_store.write_jsonl_snapshot(
                source_name=f"{self.source_name}_{municipality_ine}",
                source_type="official",
                records=rows,
                observed_at=obs_dt,
            )
        return pl.DataFrame(rows) if rows else pl.DataFrame()
