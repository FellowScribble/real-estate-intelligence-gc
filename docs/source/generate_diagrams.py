import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = "#0F2942"
BLUE = "#0284C7"
TEAL = "#0D9488"
SLATE = "#334155"
LIGHT_BG = "#F8FAFC"
LIGHT_BLUE = "#E0F2FE"
LIGHT_TEAL = "#CCFBF1"
LIGHT_AMBER = "#FEF3C7"
AMBER = "#B45309"
LIGHT_PURPLE = "#EDE9FE"
PURPLE = "#6D28D9"
BORDER = "#CBD5E1"


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor=LIGHT_BG, edgecolor=NAVY,
             title_color=NAVY, sub_color=SLATE, title_size=9.5, sub_size=7.6, lw=1.4, radius=0.015):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3, family="DejaVu Sans")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=3, family="DejaVu Sans", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3, family="DejaVu Sans")


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.5, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title banner
    ax.text(0.5, 0.965, "Arquitectura End-to-End — Real Estate Intelligence (Gran Canaria)",
            ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY, family="DejaVu Sans")
    ax.text(0.5, 0.928, "Flujo histórico L0 → L3 · Orquestación Prefect · PostgreSQL + PostGIS · 5 Motores Analíticos · Producto",
            ha="center", va="center", fontsize=8.5, color=SLATE, family="DejaVu Sans")

    # Column background lanes
    lanes = [
        (0.015, 0.09, 0.21, 0.79, "1. FUENTES Y CONECTORES", "#F1F5F9"),
        (0.25, 0.09, 0.25, 0.79, "2. CAPAS DE DATOS (PostGIS)", "#F0F9FF"),
        (0.525, 0.09, 0.23, 0.79, "3. INTELIGENCIA Y ML", "#F0FDFA"),
        (0.78, 0.09, 0.205, 0.79, "4. PRODUCTO Y ENTREGA", "#FAF5FF"),
    ]
    for lx, ly, lw, lh, ltitle, lbg in lanes:
        rect = FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0.006,rounding_size=0.015",
                              facecolor=lbg, edgecolor=BORDER, linewidth=1.0, zorder=1)
        ax.add_patch(rect)
        ax.text(lx + lw / 2, ly + lh - 0.032, ltitle, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=NAVY, family="DejaVu Sans", zorder=2)

    # Col 1: Sources
    draw_box(ax, 0.03, 0.67, 0.18, 0.145, "Fuentes Oficiales GC",
             "Catastro INSPIRE · ISTAC (VV)\nINE Renta · Notariado (CP)\nOpenStreetMap / GRAFCAN",
             facecolor="white", edgecolor=BLUE, title_color=NAVY, title_size=8.6, sub_size=6.9)
    draw_box(ax, 0.03, 0.46, 0.18, 0.155, "Conectores de Anuncios",
             "IdealistaAPIConnector\nSecondaryWebConnector (ético)\nSampleConnector (CI/Tests)",
             facecolor="white", edgecolor=TEAL, title_color=NAVY, title_size=8.6, sub_size=6.9)
    draw_box(ax, 0.03, 0.26, 0.18, 0.135, "Contratos y Ética",
             "robots.txt + Rate Limit\nCero datos personales (RGPD)\nValidación Pydantic / Pandera",
             facecolor=LIGHT_AMBER, edgecolor=AMBER, title_color=AMBER, title_size=8.5, sub_size=6.8)
    draw_box(ax, 0.03, 0.115, 0.18, 0.10, "Prefect Orchestrator",
             "Ingesta semanal / mensual\nDesacoplada de ML",
             facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#E2E8F0", title_size=8.4, sub_size=6.8)

    # Col 2: Data Layers L0 - L3
    draw_box(ax, 0.27, 0.695, 0.21, 0.12, "L0 — Raw Data",
             "Snapshots inmutables fechados\nMetadatos + JSON / Parquet",
             facecolor="white", edgecolor=NAVY, title_size=8.8, sub_size=7.0)
    draw_box(ax, 0.27, 0.515, 0.21, 0.13, "L1 — Clean & Entity Res.",
             "Esquema canónico · Polars\nDeduplicación multi-fuente\nHistorial de precios (SCD)",
             facecolor=LIGHT_BLUE, edgecolor=BLUE, title_size=8.8, sub_size=6.9)
    draw_box(ax, 0.27, 0.32, 0.21, 0.145, "L2 — Analytical (PostGIS)",
             "EPSG:25828 · Índices GIST\nDist. playa/POIs · Densidad VV\n€/m² · Anunciado vs Notariado",
             facecolor=LIGHT_BLUE, edgecolor=BLUE, title_size=8.7, sub_size=6.8)
    draw_box(ax, 0.27, 0.125, 0.21, 0.14, "L3 — ML Dataset",
             "Point-in-time (cero leakage)\nSplit temporal + Spatial CV\nDataset versionado + SHA",
             facecolor="white", edgecolor=TEAL, title_size=8.8, sub_size=6.9)

    # Vertical arrows inside Col 2
    draw_arrow(ax, 0.375, 0.695, 0.375, 0.652, color=BLUE)
    draw_arrow(ax, 0.375, 0.515, 0.375, 0.472, color=BLUE)
    draw_arrow(ax, 0.375, 0.320, 0.375, 0.272, color=TEAL)

    # Col 3: ML & Analytical Engines
    draw_box(ax, 0.545, 0.68, 0.19, 0.135, "Modelo A · Valoración",
             "CatBoost / LightGBM / Baselines\nIntervalos incertidumbre + SHAP",
             facecolor=LIGHT_TEAL, edgecolor=TEAL, title_size=8.5, sub_size=6.8)
    draw_box(ax, 0.545, 0.515, 0.19, 0.125, "Modelo B · Comparables",
             "PostGIS ST_DWithin + KNN\nSimilitud ponderada explicable",
             facecolor="white", edgecolor=TEAL, title_size=8.5, sub_size=6.8)
    draw_box(ax, 0.545, 0.355, 0.19, 0.12, "Modelos C & D · Mercado",
             "Tendencias zona + Oferta\nDiscrepancias (sin 'gangas')",
             facecolor="white", edgecolor=BLUE, title_size=8.4, sub_size=6.8)
    draw_box(ax, 0.545, 0.125, 0.19, 0.185, "Modelo E · MLOps & Drift",
             "MLflow Model Registry\nPSI / Error drift tracking\nPolítica Champion vs Challenger\nTrazabilidad completa",
             facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#E2E8F0", title_size=8.4, sub_size=6.7)

    # Col 4: Delivery
    draw_box(ax, 0.798, 0.655, 0.17, 0.16, "FastAPI (REST)",
             "/v1/valuate · /v1/comparables\n/v1/market/trends\nOpenAPI + Trazabilidad",
             facecolor=LIGHT_PURPLE, edgecolor=PURPLE, title_color=PURPLE, title_size=8.6, sub_size=6.8)
    draw_box(ax, 0.798, 0.45, 0.17, 0.155, "Dashboard Streamlit",
             "Mapas Folium / Plotly GC\nSimulador + Comparables\nCapas VV y Notariado",
             facecolor="white", edgecolor=PURPLE, title_size=8.6, sub_size=6.8)
    draw_box(ax, 0.798, 0.25, 0.17, 0.15, "Reporting Engine",
             "Informes PDF valoración\nRango + SHAP + Mapa\nComparables y versión ML",
             facecolor="white", edgecolor=BLUE, title_size=8.6, sub_size=6.8)
    draw_box(ax, 0.798, 0.115, 0.17, 0.095, "Docker + CI/CD",
             "Compose · Pytest · Ruff\nGitHub Actions offline",
             facecolor=LIGHT_BG, edgecolor=SLATE, title_size=8.4, sub_size=6.7)

    # Cross-column arrows
    draw_arrow(ax, 0.218, 0.745, 0.262, 0.755, color=BLUE)
    draw_arrow(ax, 0.218, 0.54, 0.262, 0.725, color=TEAL, rad=-0.08)
    draw_arrow(ax, 0.488, 0.20, 0.537, 0.73, color=TEAL, rad=-0.03)
    draw_arrow(ax, 0.488, 0.39, 0.537, 0.57, color=BLUE)
    draw_arrow(ax, 0.488, 0.37, 0.537, 0.415, color=BLUE)
    draw_arrow(ax, 0.488, 0.34, 0.537, 0.22, color=NAVY)

    draw_arrow(ax, 0.74, 0.745, 0.793, 0.74, color=PURPLE)
    draw_arrow(ax, 0.74, 0.575, 0.793, 0.70, color=PURPLE)
    draw_arrow(ax, 0.74, 0.415, 0.793, 0.53, color=PURPLE)
    draw_arrow(ax, 0.883, 0.65, 0.883, 0.612, color=PURPLE)
    draw_arrow(ax, 0.883, 0.445, 0.883, 0.408, color=BLUE)

    # Footer bar
    ax.text(0.5, 0.038, "Data Quality Engine transversal en todas las transiciones (L0→L1→L2→L3): rangos, bounding box Gran Canaria, anti-leakage y privacidad RGPD",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_AMBER, edgecolor=AMBER, lw=1.0),
            family="DejaVu Sans")

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig_architecture.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_mlops_diagram():
    fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.94, "Ciclo de Vida MLOps y Desacoplamiento Ingesta vs. Reentrenamiento",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY, family="DejaVu Sans")
    ax.text(0.5, 0.875, "Cómo evita el sistema quedar obsoleto con el paso del tiempo sin reentrenar innecesariamente en cada descarga",
            ha="center", va="center", fontsize=8.3, color=SLATE, family="DejaVu Sans")

    # Top flow: Continuous Data Pipeline (Fast cycle)
    draw_box(ax, 0.02, 0.54, 0.20, 0.23, "1. Ingesta Programada",
             "Prefect / GitHub Actions\nSemanal: Anuncios\nMensual: ISTAC (VV)\nSemestral: Catastro / OSM",
             facecolor=LIGHT_BLUE, edgecolor=BLUE, title_size=8.8, sub_size=7.1)
    draw_box(ax, 0.27, 0.54, 0.20, 0.23, "2. Calidad y L0 → L2",
             "Validación Pandera / Pytest\nDeduplicación PostGIS\nActualización historial SCD\ny métricas de mercado",
             facecolor="white", edgecolor=BLUE, title_size=8.8, sub_size=7.1)
    draw_box(ax, 0.52, 0.54, 0.21, 0.23, "3. Monitorización (Mod. E)",
             "Cálculo PSI / KS (Data Drift)\nError reciente (MdAPE / MAPE)\nCobertura de intervalos\nSalud de fuentes",
             facecolor=LIGHT_AMBER, edgecolor=AMBER, title_color=AMBER, title_size=8.8, sub_size=7.1)
    draw_box(ax, 0.78, 0.54, 0.20, 0.23, "4. Decisión de Disparo",
             "¿Drift > umbral o\ncadencia cumplida?\nNO → Mantiene Champion\nSÍ → Lanza reentrenamiento",
             facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#E2E8F0", title_size=8.8, sub_size=7.0)

    draw_arrow(ax, 0.225, 0.655, 0.265, 0.655, color=BLUE, lw=1.7)
    draw_arrow(ax, 0.475, 0.655, 0.515, 0.655, color=AMBER, lw=1.7)
    draw_arrow(ax, 0.735, 0.655, 0.775, 0.655, color=NAVY, lw=1.7)

    # Bottom flow: Controlled Retraining Cycle (Slow cycle)
    draw_box(ax, 0.78, 0.13, 0.20, 0.23, "5. Nuevo Snapshot L3",
             "Corte temporal estricto\n(cero data leakage)\nVersionado dataset + SHA",
             facecolor=LIGHT_TEAL, edgecolor=TEAL, title_size=8.8, sub_size=7.1)
    draw_box(ax, 0.52, 0.13, 0.21, 0.23, "6. Benchmark en MLflow",
             "Baseline · Ridge · RF\nCatBoost · LightGBM\nSplit temporal + Spatial CV\nIntervalos + SHAP",
             facecolor="white", edgecolor=TEAL, title_size=8.8, sub_size=7.1)
    draw_box(ax, 0.27, 0.13, 0.20, 0.23, "7. Champion vs Challenger",
             "Comparación out-of-time\npor segmentos de GC\n(Capital, Sur, Medianías)",
             facecolor=LIGHT_PURPLE, edgecolor=PURPLE, title_color=PURPLE, title_size=8.7, sub_size=7.1)
    draw_box(ax, 0.02, 0.13, 0.20, 0.23, "8. Promoción y Servicio",
             "Registro en MLflow Registry\nFastAPI carga nueva versión\nTrazabilidad en cada PDF",
             facecolor=LIGHT_TEAL, edgecolor=NAVY, title_size=8.8, sub_size=7.1)

    draw_arrow(ax, 0.88, 0.535, 0.88, 0.368, color=TEAL, lw=1.8)
    ax.text(0.925, 0.45, "Sí (Drift /\nCalendario)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=TEAL, family="DejaVu Sans")

    draw_arrow(ax, 0.775, 0.245, 0.735, 0.245, color=TEAL, lw=1.7)
    draw_arrow(ax, 0.515, 0.245, 0.475, 0.245, color=PURPLE, lw=1.7)
    draw_arrow(ax, 0.265, 0.245, 0.225, 0.245, color=NAVY, lw=1.7)
    # Feedback arrow routed cleanly through the central corridor
    ax.plot([0.12, 0.12, 0.625], [0.368, 0.45, 0.45], color=SLATE, lw=1.35, ls="--", zorder=3)
    draw_arrow(ax, 0.625, 0.45, 0.625, 0.532, color=SLATE, lw=1.35)
    ax.text(0.37, 0.472, "Predicciones trazadas → Evaluación continua en datos recientes", ha="center", va="center",
            fontsize=7.4, color=SLATE, style="italic", family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))

    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(OUT_DIR, "fig_mlops.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig_mlops.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_architecture_diagram()
    make_mlops_diagram()
    print("Diagrams generated successfully.")
