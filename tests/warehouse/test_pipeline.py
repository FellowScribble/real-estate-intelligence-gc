"""Tests del pipeline L0 -> L1 -> L2: Entity Resolution, historial SCD y features GC."""

from datetime import UTC, datetime

from src.ingestion.listings.sample import SampleConnector
from src.ingestion.official.istac_vv import VVRecord
from src.warehouse.pipeline import build_l1_and_l2_frames


def test_l1_l2_pipeline_deduplicates_cross_source_and_tracks_price_drops() -> None:
    connector = SampleConnector()
    raw = connector.fetch_raw()
    listings = connector.normalize(raw, default_observed_at=datetime(2026, 3, 1, tzinfo=UTC))

    vv_sample = [
        VVRecord(
            vv_code="VV-GC-1",
            municipality_ine="35016",
            bed_capacity=4,
            property_modality="VV",
            latitude=28.1397,
            longitude=-15.4350,
            observed_at=datetime(2026, 3, 1, tzinfo=UTC),
        ),
        VVRecord(
            vv_code="VV-GC-2",
            municipality_ine="35016",
            bed_capacity=2,
            property_modality="VV",
            latitude=28.1372,
            longitude=-15.4360,
            observed_at=datetime(2026, 3, 1, tzinfo=UTC),
        ),
    ]

    frames = build_l1_and_l2_frames(listings, vv_records=vv_sample)

    # 15 observaciones originales -> 12 inmuebles físicos únicos tras deduplicación multi-fuente
    assert frames.l1_observations.height == 15
    assert frames.l1_properties.height == 12
    assert frames.l2_property_features.height == 12

    # Verificar el piso de Las Canteras anunciado en portal_a (2 fechas) y portal_b (1 fecha)
    canteras_prop = frames.l1_properties.filter(
        frames.l1_properties["neighborhood"] == "Las Canteras"
    ).to_dicts()[0]
    assert canteras_prop["source_count"] == 2
    assert canteras_prop["observation_count"] == 3

    canteras_l2 = frames.l2_property_features.filter(
        frames.l2_property_features["neighborhood"] == "Las Canteras"
    ).to_dicts()[0]
    assert canteras_l2["days_on_market"] == 38
    assert canteras_l2["price_drop_count"] == 1
    assert canteras_l2["cumulative_price_change_pct"] == -4.64
    assert canteras_l2["dist_las_canteras_m"] < 250.0
    assert canteras_l2["vv_count_250m"] == 1
    assert canteras_l2["vv_count_500m"] == 2

    # Verificar el piso de Playa del Inglés con bajada de precio (238k -> 225k)
    ingles_l2 = frames.l2_property_features.filter(
        frames.l2_property_features["neighborhood"] == "Playa del Inglés"
    ).to_dicts()[0]
    assert ingles_l2["days_on_market"] == 35
    assert ingles_l2["price_drop_count"] == 1
    assert ingles_l2["asking_price_eur"] == 225_000.0
