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


def test_docker_compose_defines_full_stack_with_healthchecks() -> None:
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.exists()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = compose["services"]
    for svc in ("postgres", "mlflow", "api", "dashboard"):
        assert svc in services
        assert "healthcheck" in services[svc]

    assert "postgis/postgis:16" in services["postgres"]["image"]
    assert services["api"]["environment"]["POSTGRES_HOST"] == "postgres"
    assert services["api"]["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"


def test_dockerfile_and_dockerignore_follow_security_best_practices() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "USER appuser" in dockerfile
    assert "uvicorn" in dockerfile
    assert "src.api.main:app" in dockerfile
    assert ".env" in dockerignore
    assert "data/raw/" in dockerignore


def test_github_ci_workflow_runs_ruff_compose_and_offline_pytest() -> None:
    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists()
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))

    assert "jobs" in ci
    steps = ci["jobs"]["lint-and-test"]["steps"]
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "ruff check ." in commands
    assert "ruff format --check ." in commands
    assert "docker compose config" in commands
    assert "pytest" in commands
