"""Tests del Data Quality Engine: contratos L1, bounding box GC, RGPD y outliers."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.quality.checks import detect_pii_in_payload, run_l1_quality_checks, strip_pii_fields
from src.quality.schemas import CanonicalListing, build_listing_uid


def _make_listing(**overrides: object) -> CanonicalListing:
    base: dict[str, object] = {
        "listing_uid": build_listing_uid("test_src", "101"),
        "source_name": "test_src",
        "source_listing_id": "101",
        "observed_at": datetime(2026, 2, 1, 10, 0, tzinfo=UTC),
        "operation": "sale",
        "property_type": "flat",
        "price_eur": 240_000.0,
        "surface_m2": 80.0,
        "rooms": 2,
        "bathrooms": 1,
        "municipality_ine": "35016",
        "postal_code": "35007",
        "neighborhood": "Las Canteras",
        "latitude": 28.139,
        "longitude": -15.435,
    }
    base.update(overrides)
    return CanonicalListing(**base)  # type: ignore[arg-type]


def test_canonical_listing_rejects_outside_gran_canaria() -> None:
    with pytest.raises(ValidationError, match="no pertenece a Gran Canaria"):
        _make_listing(municipality_ine="28079")

    with pytest.raises(ValidationError, match="fuera de Gran Canaria"):
        _make_listing(latitude=28.463, longitude=-16.251)  # Tenerife


def test_pii_stripping_and_detection() -> None:
    dirty = {
        "price_eur": 200_000,
        "phone": "+34 612 345 678",
        "owner_name": "Juan Pérez",
        "email": "juan@example.com",
        "neighborhood": "Triana",
    }
    cleaned = strip_pii_fields(dirty)
    assert "phone" not in cleaned
    assert "owner_name" not in cleaned
    assert "email" not in cleaned
    assert detect_pii_in_payload(cleaned) == []

    # Fuga escondida dentro de un campo de texto libre
    sneaky = {"neighborhood": "Llamar al 928 123 456 o escribir a agente@inmo.es"}
    hits = detect_pii_in_payload(sneaky)
    assert len(hits) == 2


def test_quality_checks_flag_outliers_without_silent_dropping() -> None:
    normal = _make_listing(source_listing_id="ok-1", listing_uid=build_listing_uid("s", "ok-1"))
    luxury_outlier = _make_listing(
        source_listing_id="lux-1",
        listing_uid=build_listing_uid("s", "lux-1"),
        price_eur=1_500_000.0,
        surface_m2=80.0,  # 18.750 €/m² -> marcado como outlier
    )
    report = run_l1_quality_checks([normal, luxury_outlier])
    assert report.passed
    assert report.valid_rows == 2
    assert luxury_outlier.listing_uid in report.flagged_outlier_uids


def test_quality_checks_reject_implausible_sale_price() -> None:
    bad = _make_listing(price_eur=5_000.0)
    report = run_l1_quality_checks([bad])
    assert not report.passed
    assert report.rejected_rows == 1
