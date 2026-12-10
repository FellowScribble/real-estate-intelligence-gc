"""Tests offline del motor de informes PDF profesionales con galería fotográfica."""

import io

from PIL import Image

from src.ml.valuation_engine import ShapFactor, ValuationPrediction
from src.reporting.pdf_report import PropertyReportInput, generate_valuation_pdf


def _sample_prediction() -> ValuationPrediction:
    return ValuationPrediction(
        predicted_price_eur=495_077.0,
        predicted_price_per_m2=4_058.0,
        prediction_interval_low=395_553.0,
        prediction_interval_high=527_159.0,
        uncertainty_score=0.133,
        uncertainty_band="medium",
        asking_price_eur=568_000.0,
        asking_vs_predicted_pct=14.73,
        top_shap_factors=[
            ShapFactor("surface_m2", 122.0, 95_000.0, "up"),
            ShapFactor("notariado_closing_price_per_m2", 3180.0, 62_000.0, "up"),
            ShapFactor("vv_count_500m", 1043, 28_500.0, "up"),
            ShapFactor("has_elevator", False, -14_200.0, "down"),
            ShapFactor("has_garage", False, -11_800.0, "down"),
        ],
        model_name="ridge_log_target",
        model_version="v1-8fd7cd57",
        dataset_version="l3_2026-03-31_test",
        evaluated_at="2026-12-09T19:30:00+00:00",
    )


def _sample_comparables() -> list[dict[str, object]]:
    return [
        {
            "similarity_score": 91.4,
            "neighborhood": "Las Canteras",
            "postal_code": "35007",
            "surface_m2": 89.0,
            "asking_price_eur": 329_000.0,
            "asking_price_per_m2": 3696.6,
            "delta_distance_m": 210.0,
            "explanation": "A 210 m, -33 m², mismo nº hab.",
        }
    ]


def _make_dummy_png_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (320, 200), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_generate_valuation_pdf_without_and_with_photos() -> None:
    base_prop = PropertyReportInput(
        address_label="Calle Isla de Cuba 35, Las Palmas de Gran Canaria",
        municipality_ine="35016",
        postal_code="35007",
        property_type="flat",
        condition="good",
        surface_m2=122.0,
        rooms=3,
        bathrooms=2,
        floor=2,
        year_built=1982,
        has_elevator=False,
        has_terrace=True,
        has_garage=False,
        has_pool=False,
        has_sea_view=False,
        vv_count_500m=1043,
        notariado_closing_eur_m2=3180.0,
    )
    pred = _sample_prediction()
    comps = _sample_comparables()

    pdf_no_photos = generate_valuation_pdf(base_prop, pred, comps)
    assert pdf_no_photos.startswith(b"%PDF-")
    assert len(pdf_no_photos) > 10_000

    # Con 2 fotografías válidas + 1 archivo corrupto (debe ignorar el corrupto sin fallar)
    photos = [
        ("salon_principal.png", _make_dummy_png_bytes((20, 90, 140))),
        ("terraza_superior.png", _make_dummy_png_bytes((15, 148, 136))),
        ("corrupto.png", b"not-a-valid-image"),
    ]
    prop_with_photos = PropertyReportInput(**{**base_prop.__dict__, "photos": photos})
    pdf_with_photos = generate_valuation_pdf(prop_with_photos, pred, comps)
    assert pdf_with_photos.startswith(b"%PDF-")
    assert len(pdf_with_photos) > len(pdf_no_photos)
