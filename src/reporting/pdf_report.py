"""Generador de informes PDF ejecutivos de valoración inmobiliaria (ReportLab + Matplotlib).

Incluye:
- Cabecera corporativa y resumen de valoración (precio estimado, €/m², rango 80%, incertidumbre).
- Ficha técnica del inmueble y contexto territorial (VV reales a 500 m y cierre Notariado CP).
- Gráfica horizontal de factores SHAP locales en euros (generada en memoria).
- Tabla de comparables cercanos (Modelo B).
- Galería opcional de fotografías subidas por el usuario (procesadas solo en memoria, sin persistir).
- Pie de trazabilidad técnica (model_name, model_version, dataset_version, fecha).
"""

import io
from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.ml.valuation_engine import ValuationPrediction
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

NAVY = colors.HexColor("#0F2942")
STEEL = colors.HexColor("#0284C7")
TEAL = colors.HexColor("#0D9488")
SLATE = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FFFBEB")
WARN_BORDER = colors.HexColor("#D97706")


@dataclass(frozen=True)
class PropertyReportInput:
    """Datos descriptivos del inmueble para maquetar el informe PDF."""

    address_label: str
    municipality_ine: str
    postal_code: str
    property_type: str
    condition: str
    surface_m2: float
    rooms: int
    bathrooms: int
    floor: int
    year_built: int
    has_elevator: bool
    has_terrace: bool
    has_garage: bool
    has_pool: bool
    has_sea_view: bool
    vv_count_500m: int
    notariado_closing_eur_m2: float
    photos: list[tuple[str, bytes]] = field(default_factory=list)


def _render_shap_chart_png(prediction: ValuationPrediction) -> io.BytesIO:
    """Genera en memoria una gráfica horizontal limpia con los factores SHAP en euros."""
    factors = list(reversed(prediction.top_shap_factors))
    labels = [f"{f.feature} ({f.value})" for f in factors]
    impacts = [f.impact_eur for f in factors]
    bar_colors = ["#0D9488" if v >= 0 else "#DC2626" for v in impacts]

    fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(labels, impacts, color=bar_colors, height=0.58)
    ax.axvline(0, color="#64748B", linewidth=0.9)
    ax.set_xlabel("Impacto estimado sobre el precio (EUR)", fontsize=8.5, color="#334155")
    ax.tick_params(axis="both", labelsize=8, colors="#1E293B")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#94A3B8")

    for bar, val in zip(bars, impacts, strict=True):
        sign = "+" if val >= 0 else ""
        x_pos = val + (
            max(abs(v) for v in impacts) * 0.02
            if val >= 0
            else -max(abs(v) for v in impacts) * 0.02
        )
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{sign}{val:,.0f} €",
            va="center",
            ha=ha,
            fontsize=7.5,
            fontweight="bold",
            color="#0F2942",
        )

    ax.margins(x=0.22)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _prepare_photo_flowable(
    photo_bytes: bytes, max_width: float, max_height: float
) -> RLImage | None:
    """Valida, convierte a RGB y escala una foto en memoria manteniendo su proporción."""
    try:
        with PILImage.open(io.BytesIO(photo_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            scale = min(max_width / w, max_height / h)
            out_buf = io.BytesIO()
            rgb.save(out_buf, format="JPEG", quality=85)
            out_buf.seek(0)
            return RLImage(out_buf, width=w * scale, height=h * scale)
    except Exception:
        return None


def generate_valuation_pdf(
    prop: PropertyReportInput,
    prediction: ValuationPrediction,
    comparables: list[dict[str, Any]],
) -> bytes:
    """Genera un informe PDF ejecutivo de valoración inmobiliaria y devuelve sus bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="Informe de Valoración Inmobiliaria — Gran Canaria",
        author="Real Estate Intelligence — Gran Canaria",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RETitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.white,
        leading=20,
    )
    subtitle_style = ParagraphStyle(
        "RESubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#E2E8F0"),
        leading=12,
    )
    section_style = ParagraphStyle(
        "RESection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "REBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=SLATE,
        leading=13,
    )
    small_muted = ParagraphStyle(
        "REMuted",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        textColor=MUTED,
        leading=11,
    )

    story: list[Any] = []
    usable_width = A4[0] - 3.6 * cm

    # 1) Banner corporativo superior
    muni_name = (
        MUNICIPALITIES_BY_INE[prop.municipality_ine].name
        if prop.municipality_ine in MUNICIPALITIES_BY_INE
        else prop.municipality_ine
    )
    banner_data = [
        [Paragraph("Real Estate Intelligence — Gran Canaria", title_style)],
        [
            Paragraph(
                f"Informe Técnico de Valoración Inmobiliaria · {muni_name} (CP {prop.postal_code}) · "
                f"Fecha: {prediction.evaluated_at[:10]}",
                subtitle_style,
            )
        ],
    ]
    banner_table = Table(banner_data, colWidths=[usable_width])
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 1), (0, 1), 11),
                ("LINEBELOW", (0, 1), (0, 1), 2.5, STEEL),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 0.4 * cm))

    # 2) Resumen ejecutivo de valoración (KPIs)
    story.append(Paragraph("1. Resumen Ejecutivo de Valoración (Modelo A)", section_style))
    diff_txt = (
        f"{prediction.asking_vs_predicted_pct:+.1f}% (Anunciado: {prediction.asking_price_eur:,.0f} €)"
        if prediction.asking_price_eur is not None
        and prediction.asking_vs_predicted_pct is not None
        else "Sin precio anunciado"
    )
    kpi_data = [
        ["Precio Estimado", "Estimado / m²", "Rango Probable (80%)", "Incertidumbre / Diferencial"],
        [
            f"{prediction.predicted_price_eur:,.0f} €",
            f"{prediction.predicted_price_per_m2:,.0f} €/m²",
            f"{prediction.prediction_interval_low:,.0f} € – {prediction.prediction_interval_high:,.0f} €",
            f"{prediction.uncertainty_band.upper()} (±{prediction.uncertainty_score * 100:.1f}%)\n{diff_txt}",
        ],
    ]
    kpi_table = Table(
        kpi_data,
        colWidths=[
            usable_width * 0.22,
            usable_width * 0.20,
            usable_width * 0.28,
            usable_width * 0.30,
        ],
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 9.5),
                ("TEXTCOLOR", (0, 1), (0, 1), NAVY),
                ("TEXTCOLOR", (1, 1), (1, 1), TEAL),
                ("GRID", (0, 0), (-1, -1), 0.6, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 0.25 * cm))

    # 3) Ficha técnica y contexto territorial
    story.append(Paragraph("2. Ficha Técnica y Contexto Territorial", section_style))
    extras_list = [
        name
        for name, enabled in (
            ("Ascensor", prop.has_elevator),
            ("Terraza", prop.has_terrace),
            ("Garaje", prop.has_garage),
            ("Piscina", prop.has_pool),
            ("Vistas al mar", prop.has_sea_view),
        )
        if enabled
    ]
    extras_str = ", ".join(extras_list) if extras_list else "Ninguno declarado"
    spec_data = [
        [
            "Dirección / Zona",
            prop.address_label,
            "Municipio (INE)",
            f"{muni_name} ({prop.municipality_ine})",
        ],
        [
            "Tipología / Estado",
            f"{prop.property_type} · {prop.condition}",
            "Código Postal",
            prop.postal_code,
        ],
        [
            "Superficie",
            f"{prop.surface_m2:.0f} m²",
            "Distribución",
            f"{prop.rooms} hab. · {prop.bathrooms} baños · Planta {prop.floor}",
        ],
        ["Año construcción", str(prop.year_built), "Extras", extras_str],
        [
            "Presión turística (ISTAC)",
            f"{prop.vv_count_500m} VV en radio de 500 m",
            "Cierre Notariado (CP)",
            f"{prop.notariado_closing_eur_m2:,.0f} €/m² (ref. separada)",
        ],
    ]
    spec_table = Table(
        spec_data,
        colWidths=[
            usable_width * 0.21,
            usable_width * 0.29,
            usable_width * 0.21,
            usable_width * 0.29,
        ],
    )
    spec_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("TEXTCOLOR", (0, 0), (-1, -1), SLATE),
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(spec_table)

    # 4) Explicabilidad local SHAP
    story.append(Paragraph("3. Factores Explicativos de la Valoración (Top 5 SHAP)", section_style))
    story.append(
        Paragraph(
            "Desglose de las cinco variables con mayor peso en la estimación respecto al valor base "
            "del mercado de Gran Canaria (verde suma valor, rojo resta valor):",
            body_style,
        )
    )
    story.append(Spacer(1, 0.15 * cm))
    shap_buf = _render_shap_chart_png(prediction)
    story.append(RLImage(shap_buf, width=usable_width * 0.94, height=usable_width * 0.37))

    # 5) Comparables cercanos (Modelo B)
    story.append(Paragraph("4. Inmuebles Comparables de Respaldo (Modelo B)", section_style))
    if comparables:
        comp_rows: list[list[str]] = [
            ["Similitud", "Zona / CP", "m²", "Precio (€)", "€/m²", "Distancia", "Detalle"]
        ]
        for c in comparables[:5]:
            comp_rows.append(
                [
                    f"{float(c['similarity_score']):.1f}%",
                    f"{c.get('neighborhood') or '-'} ({c.get('postal_code') or '-'})",
                    f"{float(c['surface_m2']):.0f}",
                    f"{float(c['asking_price_eur']):,.0f} €",
                    f"{float(c['asking_price_per_m2']):,.0f}",
                    f"{float(c['delta_distance_m']):,.0f} m",
                    str(c.get("explanation") or ""),
                ]
            )
        comp_table = Table(
            comp_rows,
            colWidths=[
                usable_width * 0.10,
                usable_width * 0.21,
                usable_width * 0.07,
                usable_width * 0.13,
                usable_width * 0.10,
                usable_width * 0.11,
                usable_width * 0.28,
            ],
        )
        comp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(comp_table)
    else:
        story.append(
            Paragraph(
                "No se encontraron comparables suficientes dentro del radio máximo.", body_style
            )
        )

    # 6) Galería fotográfica opcional aportada por el usuario (solo en memoria)
    if prop.photos:
        story.append(Paragraph("5. Documentación Fotográfica Aportada", section_style))
        story.append(
            Paragraph(
                "Imágenes adjuntadas localmente por el usuario únicamente para la generación de este "
                "documento (no almacenadas en base de datos ni en el repositorio).",
                small_muted,
            )
        )
        story.append(Spacer(1, 0.2 * cm))

        cell_w = (usable_width - 0.6 * cm) / 2.0
        cell_h = 5.4 * cm
        photo_cells: list[Any] = []
        for filename, raw_bytes in prop.photos[:6]:
            img_flow = _prepare_photo_flowable(
                raw_bytes, max_width=cell_w - 0.3 * cm, max_height=cell_h - 0.6 * cm
            )
            if img_flow is not None:
                photo_cells.append([img_flow, Paragraph(filename[:40], small_muted)])

        if photo_cells:
            grid_rows: list[list[Any]] = []
            for idx in range(0, len(photo_cells), 2):
                pair = photo_cells[idx : idx + 2]
                if len(pair) == 1:
                    pair.append("")
                grid_rows.append(pair)
            photo_table = Table(grid_rows, colWidths=[cell_w, cell_w])
            photo_table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(photo_table)

    # 7) Cautela metodológica y trazabilidad técnica
    story.append(Spacer(1, 0.4 * cm))
    caution_table = Table(
        [
            [
                Paragraph(
                    "<b>Nota metodológica y trazabilidad técnica:</b> Esta valoración es una estimación "
                    "estadística orientada a análisis inmobiliario y no sustituye una tasación oficial "
                    "homologada (ECO/805/2003). Las referencias de precio anunciado se mantienen siempre "
                    "separadas de los precios reales de cierre del Portal Estadístico del Notariado. "
                    f"<b>Modelo:</b> {prediction.model_name} ({prediction.model_version}) · "
                    f"<b>Dataset L3:</b> {prediction.dataset_version} · "
                    f"<b>Evaluado:</b> {prediction.evaluated_at}",
                    small_muted,
                )
            ]
        ],
        colWidths=[usable_width],
    )
    caution_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, WARN_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(caution_table)

    doc.build(story)
    return buffer.getvalue()
