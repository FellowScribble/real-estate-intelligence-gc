"""Contratos Pydantic de entrada y salida para la API REST (OpenAPI / Swagger)."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.warehouse.municipalities import is_valid_gc_municipality, is_within_gc_bbox


class HealthResponse(BaseModel):
    status: str
    postgres_connected: bool
    postgis_version: str | None = None
    active_model_name: str
    active_model_version: str
    dataset_version: str


class ValuateRequest(BaseModel):
    """Atributos de la vivienda en Gran Canaria a valorar con el Modelo A."""

    municipality_ine: str = Field(default="35016", min_length=5, max_length=5)
    postal_code: str = Field(default="35007", min_length=5, max_length=10)
    property_type: str = Field(
        default="flat",
        pattern="^(flat|penthouse|duplex|house|chalet|studio|other)$",
    )
    condition: str = Field(default="good", pattern="^(new|good|needs_renovation)$")
    surface_m2: float = Field(gt=14.0, le=2000.0, examples=[88.0])
    rooms: int = Field(default=2, ge=0, le=15)
    bathrooms: int = Field(default=1, ge=0, le=10)
    floor: int = Field(default=2, ge=-2, le=40)
    year_built: int = Field(default=1995, ge=1700, le=2030)
    has_elevator: bool = True
    has_terrace: bool = False
    has_garage: bool = False
    has_pool: bool = False
    has_sea_view: bool = False
    latitude: float | None = Field(default=None, examples=[28.1392])
    longitude: float | None = Field(default=None, examples=[-15.4355])
    vv_count_500m: int | None = Field(default=None, ge=0)
    notariado_closing_price_per_m2: float | None = Field(default=None, gt=0)
    asking_price_eur: float | None = Field(default=None, gt=0, examples=[345000.0])

    @field_validator("municipality_ine")
    @classmethod
    def check_gc_municipality(cls, v: str) -> str:
        if not is_valid_gc_municipality(v):
            raise ValueError(f"El código INE '{v}' no pertenece a Gran Canaria (provincia 35).")
        return v


class ShapFactorResponse(BaseModel):
    feature: str
    value: Any
    impact_eur: float
    direction: str


class ValuateResponse(BaseModel):
    predicted_price_eur: float
    predicted_price_per_m2: float
    prediction_interval_low: float
    prediction_interval_high: float
    uncertainty_score: float
    uncertainty_band: str
    asking_price_eur: float | None
    asking_vs_predicted_pct: float | None
    top_shap_factors: list[ShapFactorResponse]
    model_name: str
    model_version: str
    dataset_version: str
    prediction_date: str
    resolved_vv_count_500m: int
    resolved_notariado_closing_eur_m2: float


class ComparablesRequest(BaseModel):
    latitude: float = Field(examples=[28.1385])
    longitude: float = Field(examples=[-15.4360])
    municipality_ine: str = Field(default="35016", min_length=5, max_length=5)
    operation: str = Field(default="sale", pattern="^(sale|rent)$")
    property_type: str = Field(
        default="flat",
        pattern="^(flat|penthouse|duplex|house|chalet|studio|other)$",
    )
    surface_m2: float = Field(gt=14.0, le=2000.0, examples=[85.0])
    rooms: int | None = Field(default=3, ge=0, le=15)
    condition: str | None = Field(default="good")
    year_built: int | None = Field(default=1988)
    asking_price_eur: float | None = Field(default=None, gt=0)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("municipality_ine")
    @classmethod
    def check_muni(cls, v: str) -> str:
        if not is_valid_gc_municipality(v):
            raise ValueError(f"El código INE '{v}' no pertenece a Gran Canaria.")
        return v

    def check_bbox(self) -> None:
        if not is_within_gc_bbox(self.latitude, self.longitude):
            raise ValueError("Las coordenadas están fuera del bounding box de Gran Canaria.")


class ComparablesResponse(BaseModel):
    comparables: list[dict[str, Any]]
    radius_initial_m: float
    radius_used_m: float
    radius_expanded: bool
    comparable_median_eur_m2: float | None
    comparable_implied_price_eur: float | None
    confidence_flags: list[str]
    source_backend: str  # "postgis" | "offline_sample"


class MarketTrendsResponse(BaseModel):
    zone_type: str
    methodology_note: str
    zones: list[dict[str, Any]]


class OpportunitiesResponse(BaseModel):
    disclaimer: str
    total_alerts: int
    alerts: list[dict[str, Any]]


class GeocodeResponse(BaseModel):
    found: bool
    display_name: str | None = None
    municipality_ine: str | None = None
    municipality_name: str | None = None
    postal_code: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class TerritoryMunicipalityItem(BaseModel):
    municipality_ine: str
    municipality_name: str
    zone_segment: str
    vv_count: int
    total_beds: int
    notariado_closing_eur_m2: float
    asking_vs_closing_spread_pct: float
    latitude: float
    longitude: float


class TerritoryVVResponse(BaseModel):
    source_backend: str  # "postgis" | "offline_sample"
    total_vv: int
    total_beds: int
    municipalities: list[TerritoryMunicipalityItem]


class PhotoUploadItem(BaseModel):
    filename: str = Field(min_length=1, max_length=180)
    data_base64: str = Field(min_length=16)


class PdfReportRequest(ValuateRequest):
    address_label: str = Field(default="Gran Canaria", max_length=240)
    photos: list[PhotoUploadItem] = Field(default_factory=list, max_length=6)
