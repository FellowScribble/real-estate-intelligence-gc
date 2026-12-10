"""Tests offline de los endpoints FastAPI, la interfaz web y el Dashboard."""

import base64
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.service import RealEstateIntelligenceService, get_service
from src.ingestion.geocoding import GeocodedAddress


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


def test_web_app_territory_geocode_and_pdf_endpoints(tmp_path: Path) -> None:
    client = _build_offline_client(tmp_path)
    try:
        # 1) Interfaz web moderna servida en GET /
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Gran Canaria Real Estate" in r_html.text
        assert "leaflet" in r_html.text.lower()
        assert "openstreetmap" in r_html.text.lower()
        assert "z.series" in r_html.text

        # 2) GET /v1/territory/vv devuelve los 21 municipios de Gran Canaria
        r_terr = client.get("/v1/territory/vv")
        assert r_terr.status_code == 200
        terr = r_terr.json()
        assert len(terr["municipalities"]) == 21
        assert terr["total_vv"] >= 0

        # 3) GET /v1/geocode con mock offline
        fake_geo = GeocodedAddress(
            query="Calle Víctor Hugo 58, Las Palmas",
            display_name="58, Calle Víctor Hugo, Alcaravaneras, 35006",
            latitude=28.1282,
            longitude=-15.4307,
            municipality_ine="35016",
            postal_code="35006",
            source="nominatim",
        )
        with patch("src.api.main.geocode_gran_canaria_address", return_value=fake_geo):
            r_geo = client.get("/v1/geocode", params={"q": "Calle Víctor Hugo 58, Las Palmas"})
        assert r_geo.status_code == 200
        geo = r_geo.json()
        assert geo["found"] is True
        assert geo["municipality_ine"] == "35016"
        assert geo["postal_code"] == "35006"

        # 4) POST /v1/report/pdf con foto PNG mínima en base64 (procesada en memoria)
        tiny_png = base64.b64encode(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
        ).decode("ascii")
        r_pdf = client.post(
            "/v1/report/pdf",
            json={
                "address_label": "Calle Víctor Hugo 58, Alcaravaneras",
                "municipality_ine": "35016",
                "postal_code": "35006",
                "property_type": "flat",
                "condition": "good",
                "surface_m2": 102.0,
                "rooms": 4,
                "bathrooms": 1,
                "floor": 3,
                "year_built": 1985,
                "has_elevator": True,
                "has_terrace": True,
                "asking_price_eur": 358_190.0,
                "photos": [{"filename": "salon.png", "data_base64": tiny_png}],
            },
        )
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF-")
        assert len(r_pdf.content) > 4_000
    finally:
        app.dependency_overrides.clear()
