"""Tests offline de los conectores de anuncios (Sample, Idealista API y EthicalWeb)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import Settings
from src.ingestion.base import L0SnapshotStore
from src.ingestion.listings.ethical_web import EthicalWebConnector, RobotsDisallowedError
from src.ingestion.listings.idealista import IdealistaAPIConnector
from src.ingestion.listings.sample import SampleConnector
from src.quality.schemas import CanonicalListing


def test_sample_connector_writes_immutable_l0_and_passes_quality(tmp_path: Path) -> None:
    store = L0SnapshotStore(base_dir=tmp_path)
    connector = SampleConnector()

    obs_time = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
    result1 = connector.run(snapshot_store=store, observed_at=obs_time)
    result2 = connector.run(snapshot_store=store, observed_at=obs_time)

    assert result1.metadata.row_count == 15
    assert len(result1.listings) == 15
    assert result1.quality_report.passed
    assert result1.quality_report.pii_violations == []

    # Inmutabilidad L0: dos ejecuciones crean dos archivos distintos, nunca sobrescriben
    assert result1.metadata.snapshot_path != result2.metadata.snapshot_path
    assert Path(result1.metadata.snapshot_path).exists()
    assert Path(result2.metadata.snapshot_path).exists()
    assert "dt=2026-03-10" in result1.metadata.snapshot_path


def test_idealista_connector_requires_credentials_and_normalizes_mock_response(
    tmp_path: Path,
) -> None:
    # 1) Sin credenciales debe avisar claramente
    no_creds_settings = Settings(idealista_api_key="", idealista_api_secret="")
    with pytest.raises(ValueError, match="IDEALISTA_API_KEY"):
        IdealistaAPIConnector(settings=no_creds_settings).fetch_raw()

    # 2) Con transporte HTTP simulado (cero red en CI)
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth/token":
            return httpx.Response(200, json={"access_token": "fake-token-123"})
        if request.url.path == "/3.5/es/search":
            return httpx.Response(
                200,
                json={
                    "elementList": [
                        {
                            "propertyCode": "998877",
                            "operation": "sale",
                            "propertyType": "flat",
                            "price": 285000,
                            "size": 85,
                            "rooms": 3,
                            "bathrooms": 2,
                            "floor": "3",
                            "hasLift": True,
                            "status": "good",
                            "municipality": "Las Palmas de Gran Canaria",
                            "neighborhood": "Guanarteme",
                            "latitude": 28.134,
                            "longitude": -15.441,
                            "hasTerrace": True,
                            "parkingSpace": {"hasParkingSpace": True},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    creds_settings = Settings(idealista_api_key="key", idealista_api_secret="secret")
    connector = IdealistaAPIConnector(settings=creds_settings, client=mock_client)
    res = connector.run(snapshot_store=L0SnapshotStore(base_dir=tmp_path))

    assert res.quality_report.passed
    assert len(res.listings) == 1
    assert res.listings[0].municipality_ine == "35016"
    assert res.listings[0].has_garage is True


class _DummyWebConnector(EthicalWebConnector):
    source_name = "dummy_local_gc"

    def fetch_raw(self) -> list[dict[str, Any]]:
        return []

    def normalize(
        self, raw_records: list[dict[str, Any]], default_observed_at: datetime
    ) -> list[CanonicalListing]:
        return []


def test_ethical_web_connector_enforces_tos_robots_and_no_captcha_bypass() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200,
                text="User-agent: *\nDisallow: /privado/\nAllow: /publico/\n",
            )
        if request.url.path == "/publico/pisos":
            return httpx.Response(200, text="<html><body>Piso en Telde 190000€</body></html>")
        if request.url.path == "/publico/captcha":
            return httpx.Response(200, text="<html>Please verify you are human - Cloudflare</html>")
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))

    # 1) Bloqueado si tos_approved=False
    unapproved = _DummyWebConnector(
        base_url="https://inmo-ejemplo-gc.es",
        tos_approved=False,
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RobotsDisallowedError, match="tos_approved=True"):
        unapproved.polite_get("/publico/pisos")

    # 2) Con ToS aprobados: respeta robots.txt, permite ruta pública y aborta ante CAPTCHA
    approved = _DummyWebConnector(
        base_url="https://inmo-ejemplo-gc.es",
        tos_approved=True,
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RobotsDisallowedError, match="robots.txt prohíbe"):
        approved.polite_get("/privado/anuncios")

    html = approved.polite_get("/publico/pisos")
    assert "Telde" in html

    with pytest.raises(RobotsDisallowedError, match="anti-bot/CAPTCHA"):
        approved.polite_get("/publico/captcha")
