"""Tests del Modelo C — Tendencias de Mercado (separación oferta vs. Notariado e ISTAC)."""

from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from src.analytics.market_trends import (
    build_demo_gran_canaria_trends,
    compute_market_trends,
    format_trends_markdown,
    persist_zone_metrics_to_postgis,
)


def test_market_trends_tracks_new_withdrawn_price_cuts_and_keeps_series_separate() -> None:
    obs_df = pl.DataFrame(
        {
            "property_entity_id": ["p1", "p2", "p1", "p3"],
            "observed_at": [
                datetime(2026, 1, 10, tzinfo=UTC),
                datetime(2026, 1, 15, tzinfo=UTC),
                datetime(2026, 2, 10, tzinfo=UTC),  # p1 baja de precio en febrero
                datetime(2026, 2, 18, tzinfo=UTC),  # p3 es alta nueva; p2 se retiró
            ],
            "postal_code": ["35007", "35007", "35007", "35007"],
            "surface_m2": [100.0, 100.0, 100.0, 100.0],
            "asking_price_eur": [360_000.0, 380_000.0, 340_000.0, 400_000.0],
        }
    )

    summaries = compute_market_trends(
        obs_df,
        zone_type="postal_code",
        notariado_by_zone={"35007": 3180.0},
        istac_by_zone={"35007": 2380.0},
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s.periods_analyzed == 2

    jan, feb = s.series[0], s.series[1]
    assert jan.active_listings_count == 2
    assert jan.new_listings_count == 2
    assert jan.withdrawn_listings_count == 0
    assert jan.price_cut_share == 0.0

    # En febrero: p2 salió (withdrawn=1), p3 entró (new=1), p1 bajó precio (price_cut_share=0.5)
    assert feb.active_listings_count == 2
    assert feb.new_listings_count == 1
    assert feb.withdrawn_listings_count == 1
    assert feb.price_cut_share == 0.5

    # Las 3 magnitudes se mantienen estrictamente separadas
    assert feb.median_asking_eur_m2 == 3700.0
    assert feb.notariado_closing_eur_m2 == 3180.0
    assert feb.istac_appraised_eur_m2 == 2380.0
    assert feb.asking_vs_notariado_spread_pct == pytest.approx(16.35, abs=0.05)


def test_demo_trends_and_postgis_persistence() -> None:
    summaries = build_demo_gran_canaria_trends(zone_type="postal_code", n_samples=240)
    assert len(summaries) >= 8
    md = format_trends_markdown(summaries)
    assert "Anunciado (€/m²)" in md
    assert "Cierre Notariado (€/m²)" in md
    assert "Tasación ISTAC (€/m²)" in md

    class _FakeCur:
        def __init__(self) -> None:
            self.sql = ""
            self.count = 0

        def __enter__(self) -> "_FakeCur":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def executemany(self, sql: str, rows: list[Any]) -> None:
            self.sql = sql
            self.count = len(rows)

    class _FakeConn:
        def __init__(self) -> None:
            self.cur = _FakeCur()

        def cursor(self) -> _FakeCur:
            return self.cur

    conn = _FakeConn()
    inserted = persist_zone_metrics_to_postgis(conn, summaries)
    assert inserted == conn.cur.count
    assert inserted > 20
    assert "notariado_closing_price_per_m2" in conn.cur.sql
    assert "istac_appraised_price_per_m2" in conn.cur.sql
