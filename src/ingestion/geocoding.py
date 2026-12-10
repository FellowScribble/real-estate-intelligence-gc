"""Geocodificador gratuito de direcciones de Gran Canaria (OpenStreetMap Nominatim).

Convierte direcciones textuales (ej. 'Calle Isla de Cuba 35, Las Palmas de Gran Canaria')
en coordenadas WGS84 validadas dentro del bounding box de Gran Canaria, código postal
y código INE de los 21 municipios oficiales de la isla, sin requerir ninguna API key.
"""

import unicodedata
from dataclasses import dataclass

import httpx

from src.config import GRAN_CANARIA_BBOX, Settings, get_settings
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE, is_within_gc_bbox

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


_MUNI_NAME_TO_INE: dict[str, str] = {
    _norm(m.name): m.ine_code for m in MUNICIPALITIES_BY_INE.values()
}
_MUNI_NAME_TO_INE.update(
    {
        "las palmas": "35016",
        "las palmas de gc": "35016",
        "maspalomas": "35019",
        "playa del ingles": "35019",
        "meloneras": "35019",
        "san fernando": "35019",
        "puerto rico": "35012",
        "arguineguin": "35012",
        "vecindario": "35022",
        "santa lucia": "35022",
        "guia": "35023",
        "valsequillo": "35032",
        "san mateo": "35033",
        "la aldea": "35020",
    }
)


@dataclass(frozen=True)
class GeocodedAddress:
    """Resultado validado de geocodificación dentro de Gran Canaria."""

    query: str
    display_name: str
    latitude: float
    longitude: float
    municipality_ine: str
    postal_code: str | None
    source: str  # "nominatim" | "fallback_preset"


def _resolve_municipality_ine(address_parts: dict[str, str], display_name: str) -> str:
    """Empareja la respuesta de Nominatim con uno de los 21 municipios INE de Gran Canaria."""
    candidates = [
        address_parts.get("city", ""),
        address_parts.get("town", ""),
        address_parts.get("municipality", ""),
        address_parts.get("village", ""),
        address_parts.get("suburb", ""),
        display_name,
    ]
    for raw in candidates:
        norm_val = _norm(raw)
        if norm_val in _MUNI_NAME_TO_INE:
            return _MUNI_NAME_TO_INE[norm_val]
    for raw in candidates:
        norm_val = _norm(raw)
        for known_name, ine in _MUNI_NAME_TO_INE.items():
            if known_name in norm_val:
                return ine
    return "35016"  # Respaldo capital si Nominatim omite el municipio


def geocode_gran_canaria_address(
    address_query: str,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> GeocodedAddress | None:
    """Busca una dirección en Gran Canaria vía OpenStreetMap Nominatim (sin API key)."""
    cleaned = address_query.strip()
    if len(cleaned) < 3:
        return None

    cfg = settings or get_settings()
    query_with_island = (
        cleaned if "gran canaria" in _norm(cleaned) else f"{cleaned}, Gran Canaria, España"
    )

    # Restricción geográfica estricta al bounding box de Gran Canaria
    viewbox = (
        f"{GRAN_CANARIA_BBOX['min_lon']},{GRAN_CANARIA_BBOX['max_lat']},"
        f"{GRAN_CANARIA_BBOX['max_lon']},{GRAN_CANARIA_BBOX['min_lat']}"
    )

    own_client = client is None
    http_client = client or httpx.Client(timeout=12.0)
    try:
        resp = http_client.get(
            NOMINATIM_SEARCH_URL,
            params={
                "q": query_with_island,
                "format": "jsonv2",
                "addressdetails": "1",
                "countrycodes": "es",
                "viewbox": viewbox,
                "bounded": "1",
                "limit": "3",
            },
            headers={
                "User-Agent": cfg.scraper_user_agent,
                "Accept-Language": "es",
            },
        )
        resp.raise_for_status()
        results = resp.json()
        if not isinstance(results, list):
            return None

        for hit in results:
            try:
                lat = float(hit["lat"])
                lon = float(hit["lon"])
            except (KeyError, TypeError, ValueError):
                continue

            if not is_within_gc_bbox(lat, lon):
                continue

            addr = hit.get("address") or {}
            display = str(hit.get("display_name") or cleaned)
            postcode_raw = str(addr.get("postcode") or "").strip()
            postal_code = postcode_raw[:5] if postcode_raw.startswith("35") else None
            ine = _resolve_municipality_ine(addr, display)

            return GeocodedAddress(
                query=cleaned,
                display_name=display,
                latitude=round(lat, 6),
                longitude=round(lon, 6),
                municipality_ine=ine,
                postal_code=postal_code,
                source="nominatim",
            )
        return None
    except httpx.HTTPError:
        return None
    finally:
        if own_client:
            http_client.close()
