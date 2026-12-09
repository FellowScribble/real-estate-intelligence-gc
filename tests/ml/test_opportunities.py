"""Tests del Modelo D — Detector de Discrepancias (política anti-'ganga' y cautelas)."""

from src.ml.opportunities import (
    DiscrepancySignal,
    OpportunityCandidateInput,
    build_demo_discrepancy_scan,
    evaluate_property_discrepancy,
    format_discrepancies_markdown,
    scan_discrepancies,
)


def _base_candidate(**overrides: object) -> OpportunityCandidateInput:
    base: dict[str, object] = {
        "property_entity_id": "ent-001",
        "municipality_ine": "35016",
        "postal_code": "35007",
        "neighborhood": "Las Canteras",
        "asking_price_eur": 320_000.0,
        "predicted_price_eur": 325_000.0,
        "prediction_interval_low": 295_000.0,
        "prediction_interval_high": 355_000.0,
        "uncertainty_band": "low",
        "days_on_market": 20,
        "price_drop_count": 0,
        "cumulative_price_change_pct": 0.0,
        "condition": "good",
        "year_built": 1995,
        "vv_count_500m": 40,
        "comparable_count": 5,
        "comparable_implied_price_eur": 322_000.0,
        "comparable_flags": (),
        "model_version": "v1-test",
        "dataset_version": "l3-test",
    }
    base.update(overrides)
    return OpportunityCandidateInput(**base)  # type: ignore[arg-type]


def test_fairly_priced_property_triggers_no_alert() -> None:
    alert = evaluate_property_discrepancy(_base_candidate())
    assert alert is None


def test_negative_discrepancy_with_drops_and_dom_attaches_caution_and_never_labels_bargain() -> (
    None
):
    cand = _base_candidate(
        asking_price_eur=270_000.0,
        predicted_price_eur=335_000.0,
        prediction_interval_low=300_000.0,
        days_on_market=115,
        price_drop_count=2,
        cumulative_price_change_pct=-10.5,
        comparable_implied_price_eur=330_000.0,
    )
    alert = evaluate_property_discrepancy(cand)
    assert alert is not None
    assert DiscrepancySignal.BELOW_ESTIMATED_VALUE.value in alert.signals
    assert DiscrepancySignal.REPEATED_PRICE_DROPS.value in alert.signals
    assert DiscrepancySignal.PROLONGED_DAYS_ON_MARKET.value in alert.signals
    assert alert.residual_pct < -15.0
    assert alert.confidence_level == "high"
    # Regla no negociable: ninguna señal etiqueta el inmueble como "ganga" o "bargain"
    assert all("ganga" not in s.lower() and "bargain" not in s.lower() for s in alert.signals)
    assert "NO constituye una etiqueta de 'ganga'" in alert.disclaimer


def test_quality_caveats_flag_renovation_low_comps_and_tourist_zone() -> None:
    cand = _base_candidate(
        property_entity_id="ent-sur-002",
        municipality_ine="35019",  # San Bartolomé de Tirajana (Sur Turístico)
        postal_code="35100",
        neighborhood="Playa del Inglés",
        asking_price_eur=210_000.0,
        predicted_price_eur=270_000.0,
        prediction_interval_low=225_000.0,
        uncertainty_band="high",
        condition="needs_renovation",
        year_built=None,
        vv_count_500m=240,
        comparable_count=1,
        comparable_flags=("low_comparable_count", "expanded_search_radius"),
    )
    alert = evaluate_property_discrepancy(cand)
    assert alert is not None
    assert alert.confidence_level == "low"
    caveats_joined = " ".join(alert.quality_caveats)
    assert "low_comparable_count" in caveats_joined
    assert "expanded_search_radius" in caveats_joined
    assert "needs_renovation" in caveats_joined
    assert "missing_year_built" in caveats_joined
    assert "tourist_regulation_edge_case" in caveats_joined


def test_scan_discrepancies_ranks_and_filters_overpriced_vs_underpriced() -> None:
    overpriced = _base_candidate(
        property_entity_id="ent-over",
        asking_price_eur=420_000.0,
        predicted_price_eur=320_000.0,
        prediction_interval_high=350_000.0,
    )
    underpriced = _base_candidate(
        property_entity_id="ent-under",
        asking_price_eur=250_000.0,
        predicted_price_eur=330_000.0,
        prediction_interval_low=295_000.0,
        price_drop_count=2,
        days_on_market=100,
    )
    fair = _base_candidate(property_entity_id="ent-fair")

    all_alerts = scan_discrepancies([overpriced, fair, underpriced])
    assert [a.property_entity_id for a in all_alerts] == ["ent-under", "ent-over"]

    only_over = scan_discrepancies(
        [overpriced, fair, underpriced],
        signal_filter=DiscrepancySignal.ABOVE_ESTIMATED_VALUE.value,
    )
    assert [a.property_entity_id for a in only_over] == ["ent-over"]


def test_demo_discrepancy_scan_and_markdown_output() -> None:
    alerts = build_demo_discrepancy_scan()
    assert len(alerts) >= 2
    md = format_discrepancies_markdown(alerts)
    assert "Nota metodológica" in md
    assert "NO constituye una etiqueta de 'ganga'" in md
