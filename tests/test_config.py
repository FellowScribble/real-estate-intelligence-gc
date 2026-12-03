"""Tests de configuración base, seguridad de credenciales y Docker Compose."""

import pytest
import yaml
from pydantic import ValidationError

from src.config import CRS_METRIC_EPSG, CRS_STORAGE_EPSG, PROJECT_ROOT, Settings


def test_default_settings_and_crs() -> None:
    settings = Settings()
    assert CRS_STORAGE_EPSG == 4326
    assert CRS_METRIC_EPSG == 25828
    assert settings.database_url.startswith("postgresql+psycopg://")
    assert settings.psycopg_dsn.startswith("postgresql://")
    assert settings.scraper_min_delay_seconds >= 3.0


def test_scraper_rejects_aggressive_delay() -> None:
    with pytest.raises(ValidationError):
        Settings(scraper_min_delay_seconds=1.0)


def test_env_example_exists_and_has_no_real_api_secrets() -> None:
    env_example = PROJECT_ROOT / ".env.example"
    assert env_example.exists()
    text = env_example.read_text(encoding="utf-8")
    assert "IDEALISTA_API_KEY=\n" in text
    assert "IDEALISTA_API_SECRET=\n" in text


def test_docker_compose_defines_postgis_and_mlflow() -> None:
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.exists()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = compose["services"]
    assert "postgres" in services
    assert "mlflow" in services
    assert "postgis/postgis:16" in services["postgres"]["image"]
    assert "healthcheck" in services["postgres"]
    assert "healthcheck" in services["mlflow"]
