"""Catálogo oficial de los 21 municipios de Gran Canaria (provincia 35)."""

from dataclasses import dataclass

from src.config import GRAN_CANARIA_BBOX


@dataclass(frozen=True)
class Municipality:
    """Representa un municipio oficial de Gran Canaria según código INE."""

    ine_code: str
    name: str
    zone_segment: str
    typical_area: str


GRAN_CANARIA_MUNICIPALITIES: tuple[Municipality, ...] = (
    Municipality("35001", "Agaete", "Norte / Noroeste", "Noroeste / Costa"),
    Municipality("35002", "Agüimes", "Sureste", "Sureste"),
    Municipality("35005", "Artenara", "Medianías", "Cumbre / Medianías"),
    Municipality("35006", "Arucas", "Área Metropolitana", "Norte / Área Metropolitana"),
    Municipality("35008", "Firgas", "Medianías", "Norte / Medianías"),
    Municipality("35009", "Gáldar", "Norte / Noroeste", "Noroeste"),
    Municipality("35011", "Ingenio", "Sureste", "Sureste"),
    Municipality("35012", "Mogán", "Sur Turístico", "Suroeste / Turístico"),
    Municipality("35013", "Moya", "Medianías", "Norte / Medianías"),
    Municipality("35016", "Las Palmas de Gran Canaria", "Las Palmas", "Capital / Urbano"),
    Municipality(
        "35019", "San Bartolomé de Tirajana", "Sur Turístico", "Sur / Turístico (Maspalomas)"
    ),
    Municipality("35020", "La Aldea de San Nicolás", "Oeste", "Oeste"),
    Municipality("35021", "Santa Brígida", "Área Metropolitana", "Centro / Residencial"),
    Municipality("35022", "Santa Lucía de Tirajana", "Sureste", "Sureste / Vecindario"),
    Municipality("35023", "Santa María de Guía", "Norte / Noroeste", "Noroeste"),
    Municipality("35025", "Tejeda", "Medianías", "Cumbre"),
    Municipality("35026", "Telde", "Área Metropolitana", "Este / Área Metropolitana"),
    Municipality("35027", "Teror", "Medianías", "Norte / Medianías"),
    Municipality("35031", "Valleseco", "Medianías", "Medianías"),
    Municipality("35032", "Valsequillo de Gran Canaria", "Medianías", "Medianías"),
    Municipality("35033", "Vega de San Mateo", "Medianías", "Medianías"),
)

MUNICIPALITIES_BY_INE: dict[str, Municipality] = {
    m.ine_code: m for m in GRAN_CANARIA_MUNICIPALITIES
}


def is_valid_gc_municipality(ine_code: str) -> bool:
    """Devuelve True si el código INE de 5 dígitos pertenece a Gran Canaria."""
    return ine_code in MUNICIPALITIES_BY_INE


def is_within_gc_bbox(latitude: float, longitude: float) -> bool:
    """Valida que unas coordenadas (EPSG:4326) caigan dentro del bounding box de Gran Canaria."""
    return (
        GRAN_CANARIA_BBOX["min_lat"] <= latitude <= GRAN_CANARIA_BBOX["max_lat"]
        and GRAN_CANARIA_BBOX["min_lon"] <= longitude <= GRAN_CANARIA_BBOX["max_lon"]
    )
