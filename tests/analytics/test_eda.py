"""Tests offline del módulo de EDA territorial de Gran Canaria."""

import json

from src.analytics.eda import (
    compute_gran_canaria_eda,
    load_eda_inputs_offline,
    render_eda_markdown,
)
from src.config import PROJECT_ROOT


def test_offline_eda_computes_segments_notariado_spread_and_vv_pressure() -> None:
    l2_df, vv_df, notariado_df = load_eda_inputs_offline()
    summary = compute_gran_canaria_eda(l2_df, vv_df, notariado_df)

    # Segmentos territoriales clave presentes
    segments = set(summary.segment_pricing["zone_segment"].to_list())
    assert {"Las Palmas", "Sur Turístico", "Área Metropolitana", "Medianías"}.issubset(segments)

    # Brecha precio anunciado vs. cierre real del Notariado en columnas separadas
    assert summary.asking_vs_notariado.height >= 8
    assert "median_asking_eur_m2" in summary.asking_vs_notariado.columns
    assert "notariado_closing_eur_m2" in summary.asking_vs_notariado.columns
    assert "asking_vs_closing_spread_pct" in summary.asking_vs_notariado.columns

    # Presión de Vivienda Vacacional liderada por capital y sur turístico en la muestra
    top_vv_munis = set(summary.vv_pressure_by_municipality.head(3)["municipality_ine"].to_list())
    assert "35016" in top_vv_munis  # Las Palmas de Gran Canaria
    assert "35019" in top_vv_munis  # San Bartolomé de Tirajana

    # Advertencias de escasez detectadas para segmentos con poca muestra
    assert len(summary.sparsity_warnings) >= 1

    md = render_eda_markdown(summary)
    assert "Precio Anunciado vs. Precio Real de Cierre (Notariado)" in md
    assert "Vivienda Vacacional (ISTAC)" in md


def test_eda_notebook_is_valid_json_and_imports_src_module() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "01_eda_gran_canaria.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined_source = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "from src.analytics.eda import" in joined_source
