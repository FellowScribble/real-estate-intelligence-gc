"""Contratos canónicos Pydantic para metadatos L0 y anuncios normalizados L1."""

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from src.warehouse.municipalities import is_valid_gc_municipality, is_within_gc_bbox


class OperationType(StrEnum):
    SALE = "sale"
    RENT = "rent"


class PropertyType(StrEnum):
    FLAT = "flat"
    PENTHOUSE = "penthouse"
    DUPLEX = "duplex"
    HOUSE = "house"
    CHALET = "chalet"
    STUDIO = "studio"
    OTHER = "other"


class PropertyCondition(StrEnum):
    NEW = "new"
    GOOD = "good"
    NEEDS_RENOVATION = "needs_renovation"


def build_listing_uid(source_name: str, source_listing_id: str) -> str:
    """Genera un identificador determinista único a partir de (fuente, id_original)."""
    raw = f"{source_name.strip().lower()}::{source_listing_id.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class RawBatchMetadata(BaseModel):
    """Metadatos obligatorios de cada lote inmutable guardado en L0."""

    batch_id: UUID = Field(default_factory=uuid4)
    source_name: str = Field(min_length=2)
    source_type: str = Field(pattern="^(listings|official)$")
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    row_count: int = Field(default=0, ge=0)
    snapshot_path: str = ""


class CanonicalListing(BaseModel):
    """Contrato canónico L1 para cualquier conector de anuncios de Gran Canaria."""

    listing_uid: str = Field(min_length=8)
    source_name: str = Field(min_length=2)
    source_listing_id: str = Field(min_length=1)
    observed_at: datetime
    operation: OperationType
    property_type: PropertyType
    price_eur: float = Field(gt=0)
    surface_m2: float = Field(gt=0)
    rooms: int | None = Field(default=None, ge=0)
    bathrooms: int | None = Field(default=None, ge=0)
    floor: int | None = None
    has_elevator: bool | None = None
    condition: PropertyCondition | None = None
    year_built: int | None = Field(default=None, ge=1700, le=2100)
    municipality_ine: str = Field(min_length=5, max_length=5)
    postal_code: str | None = None
    neighborhood: str | None = None
    latitude: float
    longitude: float
    has_terrace: bool | None = None
    has_garage: bool | None = None
    has_pool: bool | None = None
    has_sea_view: bool | None = None
    is_active: bool = True

    @field_validator("observed_at")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        """Garantiza timestamps con zona horaria UTC para trazabilidad histórica."""
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("municipality_ine")
    @classmethod
    def validate_gc_municipality(cls, value: str) -> str:
        """Verifica que el municipio pertenezca a los 21 códigos INE de Gran Canaria."""
        if not is_valid_gc_municipality(value):
            raise ValueError(f"El código INE '{value}' no pertenece a Gran Canaria (provincia 35).")
        return value

    @model_validator(mode="after")
    def validate_gc_coordinates(self) -> "CanonicalListing":
        """Verifica que las coordenadas caigan dentro del bounding box de Gran Canaria."""
        if not is_within_gc_bbox(self.latitude, self.longitude):
            raise ValueError(
                f"Coordenadas ({self.latitude}, {self.longitude}) fuera de Gran Canaria."
            )
        return self

    @property
    def price_per_m2(self) -> float:
        """Calcula €/m² del precio anunciado (asking price)."""
        return round(self.price_eur / self.surface_m2, 2)
