"""Tests offline de los 5 endpoints FastAPI y verificación de carga del Dashboard."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.service import RealEstateIntelligenceService, get_service


def _build_offline_client(tmp_path: Path) -> TestClient:
    # Usa una ruta temporal para bootstrap rápido sin depender de artefactos locales ni Postgres
    service = RealEstateIntelligenceService(champion_path=tmp_path / "no_preexisting_champ.joblib")
    app.dependency_overrides[get_service] = lambda: service
    return TestClient(app)


def test_all_five_fastapi_endpoints_and_validation(tmp_path: Path) -> None:
    client = _build_offline_client(tmp_path)
    try:
        # 1) GET /health
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["active_model_name"]
        assert h["dataset_version"].startswith("l3_")

        # 2) POST /v1/valuate (piso en Las Canteras)
        r_val = client.post(
            "/v1/valuate",
            json={
                "municipality_ine": "35016",
                "postal_code": "35007",
                "property_type": "flat",
                "condition": "good",
                "surface_m2": 88.0,
                "rooms": 3,
                "bathrooms": 2,
                "floor": 4,
                "year_built": 1995,
                "has_elevator": True,
                "has_terrace": True,
                "has_sea_view": True,
                "asking_price_eur": 350_000.0,
            },
        )
        assert r_val.status_code == 200
        v = r_val.json()
        assert (
            v["prediction_interval_low"]
            <= v["predicted_price_eur"]
            <= v["prediction_interval_high"]
        )
        assert len(v["top_shap_factors"]) == 5
        assert v["asking_vs_predicted_pct"] is not None
        assert v["model_version"]
        assert v["prediction_date"]

        # Validación de contrato: municipio fuera de Gran Canaria -> 422
        r_bad_muni = client.post(
            "/v1/valuate",
            json={"municipality_ine": "28079", "surface_m2": 80.0},
        )
        assert r_bad_muni.status_code == 422

        # 3) POST /v1/comparables
        r_comp = client.post(
            "/v1/comparables",
            json={
                "latitude": 28.1385,
                "longitude": -15.4360,
                "municipality_ine": "35016",
                "operation": "sale",
                "property_type": "flat",
                "surface_m2": 85.0,
                "rooms": 3,
                "top_k": 3,
            },
        )
        assert r_comp.status_code == 200
        c = r_comp.json()
        assert len(c["comparables"]) >= 1
        assert c["comparables"][0]["similarity_score"] > 0

        # Coordenadas fuera de Gran Canaria -> 422
        r_bad_bbox = client.post(
            "/v1/comparables",
            json={
                "latitude": 40.416,
                "longitude": -3.703,
                "municipality_ine": "35016",
                "surface_m2": 85.0,
            },
        )
        assert r_bad_bbox.status_code == 422

        # 4) GET /v1/market/trends
        r_trends = client.get("/v1/market/trends", params={"zone_type": "zone_segment"})
        assert r_trends.status_code == 200
        t = r_trends.json()
        assert len(t["zones"]) >= 4
        assert "latest_asking_eur_m2" in t["zones"][0]
        assert "latest_notariado_closing_eur_m2" in t["zones"][0]
        assert "latest_istac_appraised_eur_m2" in t["zones"][0]

        # 5) GET /v1/opportunities
        r_opp = client.get("/v1/opportunities")
        assert r_opp.status_code == 200
        o = r_opp.json()
        assert "NO constituye una etiqueta de 'ganga'" in o["disclaimer"]
        assert o["total_alerts"] >= 2
    finally:
        app.dependency_overrides.clear()


def test_streamlit_dashboard_module_imports_cleanly() -> None:
    import src.dashboard.app as dashboard_app

    assert hasattr(dashboard_app, "render_app")
