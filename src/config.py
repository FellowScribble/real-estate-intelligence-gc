"""Configuración centralizada y constantes territoriales de Gran Canaria."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Sistemas de referencia espacial oficiales para Gran Canaria
CRS_STORAGE_EPSG = 4326  # WGS84 (lat/lon estándar interoperable)
CRS_METRIC_EPSG = 25828  # ETRS89 / UTM zona 28N (metros exactos en Canarias)

# Bounding box geográfico válido de la isla de Gran Canaria (EPSG:4326)
GRAN_CANARIA_BBOX = {
    "min_lat": 27.70,
    "max_lat": 28.20,
    "min_lon": -15.86,
    "max_lon": -15.35,
}


class Settings(BaseSettings):
    """Configuración tipada cargada desde variables de entorno o archivo `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="local")

    # PostgreSQL + PostGIS
    postgres_user: str = Field(default="re_gc_user")
    postgres_password: str = Field(default="re_gc_dev_password")
    postgres_db: str = Field(default="real_estate_gc")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)

    # MLflow
    mlflow_port: int = Field(default=5000)
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")

    # Conectores opcionales
    idealista_api_key: str = Field(default="")
    idealista_api_secret: str = Field(default="")

    # Parámetros de scraping ético
    scraper_user_agent: str = Field(
        default="RealEstateIntelligenceGC/0.1 (proyecto educativo no comercial)"
    )
    scraper_min_delay_seconds: float = Field(default=3.5, ge=3.0)

    @property
    def database_url(self) -> str:
        """URL de conexión SQLAlchemy usando el driver moderno psycopg3."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def psycopg_dsn(self) -> str:
        """Cadena de conexión estándar para psycopg3 directo."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Devuelve una instancia cacheada de la configuración."""
    return Settings()
