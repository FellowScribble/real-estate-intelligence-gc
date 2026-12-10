"""Dashboard ejecutivo — Real Estate Intelligence (Gran Canaria).

Ejecutar localmente con:
    .venv/bin/streamlit run src/dashboard/app.py
"""

from typing import Any

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.analytics.eda import (
    compute_gran_canaria_eda,
    load_eda_inputs_from_db,
    load_eda_inputs_offline,
)
from src.api.schemas import ComparablesRequest, ValuateRequest
from src.api.service import GC_PRESET_ZONES, RealEstateIntelligenceService
from src.ingestion.geocoding import geocode_gran_canaria_address
from src.reporting.pdf_report import PropertyReportInput, generate_valuation_pdf
from src.warehouse.municipalities import GRAN_CANARIA_MUNICIPALITIES, MUNICIPALITIES_BY_INE

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&display=swap');

  html, body, [class*="css"] {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      color: #F1F5F9;
  }

  /* Lienzo medianoche profundo estilo editorial */
  #MainMenu, footer { visibility: hidden; }
  .stApp {
      background-color: #04111D;
      color: #F1F5F9;
  }
  .block-container {
      padding-top: 1.75rem;
      padding-bottom: 3rem;
      max-width: 1280px;
  }

  /* Cabecera hero editorial con serifa de alto contraste */
  .re-hero {
      background: radial-gradient(circle at 80% 10%, #102B48 0%, #07192B 55%, #04111D 100%);
      border: 1px solid #17334F;
      border-radius: 16px;
      padding: 2.1rem 2.4rem;
      margin-bottom: 1.6rem;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
  }
  .re-eyebrow {
      font-family: 'Inter', sans-serif;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #60A5FA;
      margin-bottom: 0.55rem;
  }
  .re-hero h1 {
      font-family: 'Newsreader', Georgia, serif !important;
      color: #FFFFFF !important;
      font-size: 2.45rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      margin: 0 0 0.55rem 0;
      line-height: 1.12;
  }
  .re-hero p {
      color: #CBD5E1;
      font-size: 0.96rem;
      margin: 0;
      max-width: 780px;
      line-height: 1.55;
  }

  /* Pestañas sobrias en oscuro */
  .stTabs [data-baseweb="tab-list"] {
      background-color: #091929;
      padding: 6px;
      border-radius: 999px;
      gap: 6px;
      border: 1px solid #17334F;
  }
  .stTabs [data-baseweb="tab"] {
      border-radius: 999px;
      padding: 0.5rem 1.25rem;
      font-weight: 500;
      font-size: 0.88rem;
      color: #94A3B8;
      background-color: transparent;
      border: none !important;
  }
  .stTabs [aria-selected="true"] {
      background-color: #1664FF !important;
      color: #FFFFFF !important;
      font-weight: 600;
      box-shadow: 0 2px 10px rgba(22, 100, 255, 0.35);
  }
  .stTabs [data-baseweb="tab-highlight"] { display: none; }

  /* Tarjeta de formulario oscura elegante */
  div[data-testid="stForm"] {
      background-color: #0B1E30;
      border: 1px solid #17334F;
      border-radius: 16px;
      padding: 1.5rem 1.6rem 1.35rem 1.6rem;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
  }

  /* Etiquetas de campos con lectura nítida */
  label, .stMarkdown p, .stCaption, [data-testid="stWidgetLabel"] p {
      color: #E2E8F0 !important;
  }
  .stCaption p { color: #94A3B8 !important; }

  /* Tarjetas KPI editoriales */
  .re-kpi-card {
      background: #0B1E30;
      border: 1px solid #1A3654;
      border-top: 2px solid #1664FF;
      border-radius: 14px;
      padding: 1.15rem 1.25rem;
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
      height: 100%;
  }
  .re-kpi-card.accent-teal { border-top-color: #2DD4BF; }
  .re-kpi-card.accent-blue { border-top-color: #60A5FA; }
  .re-kpi-card.accent-amber { border-top-color: #FBBF24; }
  .re-kpi-label {
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #94A3B8;
      margin-bottom: 0.4rem;
  }
  .re-kpi-value {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 1.65rem;
      font-weight: 600;
      color: #FFFFFF;
      line-height: 1.15;
  }
  .re-kpi-sub {
      font-size: 0.80rem;
      color: #94A3B8;
      margin-top: 0.35rem;
  }

  /* Títulos de sección con serifa */
  .re-section-title {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 1.32rem;
      font-weight: 600;
      color: #FFFFFF;
      margin: 1.25rem 0 0.75rem 0;
      padding-bottom: 0.4rem;
      border-bottom: 1px solid #17334F;
  }
  .re-panel-label {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 1.12rem;
      font-weight: 600;
      color: #FFFFFF;
      margin-bottom: 0.45rem;
  }

  /* Botones cápsula estilo Intercom (azul eléctrico + borde blanco secundario) */
  .stButton > button {
      border-radius: 999px !important;
      font-weight: 600 !important;
      font-size: 0.88rem !important;
      padding: 0.5rem 1.35rem !important;
      background-color: transparent !important;
      color: #FFFFFF !important;
      border: 1px solid #476482 !important;
      transition: all 0.16s ease;
  }
  .stButton > button:hover {
      border-color: #FFFFFF !important;
      background-color: rgba(255, 255, 255, 0.07) !important;
  }
  div[data-testid="stFormSubmitButton"] > button,
  .stDownloadButton > button,
  button[data-testid="stBaseButton-primary"] {
      border-radius: 999px !important;
      font-weight: 600 !important;
      font-size: 0.90rem !important;
      padding: 0.58rem 1.5rem !important;
      background-color: #1664FF !important;
      color: #FFFFFF !important;
      border: 1px solid #1664FF !important;
      box-shadow: 0 4px 14px rgba(22, 100, 255, 0.32);
  }
  div[data-testid="stFormSubmitButton"] > button:hover,
  .stDownloadButton > button:hover,
  button[data-testid="stBaseButton-primary"]:hover {
      background-color: #2E76FF !important;
      border-color: #2E76FF !important;
  }

  /* Barra lateral oscura refinada */
  section[data-testid="stSidebar"] {
      background-color: #071625;
      border-right: 1px solid #17334F;
  }
  .re-brand {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 1.3rem;
      font-weight: 600;
      color: #FFFFFF;
      margin-bottom: 0.1rem;
  }
  .re-brand-sub {
      font-size: 0.78rem;
      color: #94A3B8;
      margin-bottom: 1.15rem;
  }
  .re-side-box {
      background: #0B1E30;
      border: 1px solid #17334F;
      border-radius: 12px;
      padding: 0.95rem 1.05rem;
      font-size: 0.82rem;
      color: #CBD5E1;
      line-height: 1.55;
      margin-bottom: 0.95rem;
  }
  .re-side-box h4 {
      font-family: 'Inter', sans-serif !important;
      font-size: 0.70rem;
      font-weight: 700;
      letter-spacing: 0.11em;
      text-transform: uppercase;
      color: #60A5FA;
      margin: 0 0 0.5rem 0;
  }
  .re-side-box code {
      background: #132C44;
      color: #E2E8F0;
      padding: 0.12rem 0.38rem;
      border-radius: 5px;
      font-size: 0.75rem;
  }
  .re-side-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0.32rem 0;
      border-bottom: 1px solid #142B42;
      font-size: 0.78rem;
      color: #CBD5E1;
  }
  .re-side-meta:last-child { border-bottom: none; }
  .re-pill {
      display: inline-block;
      padding: 0.14rem 0.55rem;
      border-radius: 999px;
      font-size: 0.71rem;
      font-weight: 600;
  }
  .re-pill-ok { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.35); }
  .re-pill-warn { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.35); }
</style>
"""


@st.cache_resource
def load_service() -> RealEstateIntelligenceService:
    """Inicializa y cachea el servicio de valoración (Champion + PostGIS/offline)."""
    svc = RealEstateIntelligenceService()
    svc.get_engine()
    return svc


def _kpi_card_html(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"re-kpi-card {accent}".strip()
    sub_html = f'<div class="re-kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="{cls}">'
        f'<div class="re-kpi-label">{label}</div>'
        f'<div class="re-kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )


def _build_valuation_map(
    target_lat: float,
    target_lon: float,
    target_label: str,
    comparables: list[dict[str, Any]],
    initial_radius_m: float = 500.0,
) -> folium.Map:
    """Construye un mapa OpenStreetMap auto-ajustado con radio inicial, líneas y leyenda."""
    fmap = folium.Map(location=[target_lat, target_lon], zoom_start=14, tiles="OpenStreetMap")

    folium.Circle(
        location=[target_lat, target_lon],
        radius=initial_radius_m,
        color="#0284C7",
        weight=1.5,
        dash_array="5,5",
        fill=True,
        fill_color="#0284C7",
        fill_opacity=0.08,
        tooltip=f"Radio inicial de referencia ({initial_radius_m:.0f} m)",
    ).add_to(fmap)

    folium.Marker(
        location=[target_lat, target_lon],
        popup=f"<b>Vivienda a valorar</b><br>{target_label}",
        tooltip="Inmueble objetivo",
        icon=folium.Icon(color="darkblue", icon="home", prefix="fa"),
    ).add_to(fmap)

    bounds: list[list[float]] = [[target_lat, target_lon]]
    for idx, comp in enumerate(comparables, start=1):
        c_lat = comp.get("latitude")
        c_lon = comp.get("longitude")
        if c_lat is None or c_lon is None:
            continue

        sim = float(comp["similarity_score"])
        dist_m = float(comp["delta_distance_m"])
        marker_color = "darkgreen" if sim >= 80 else ("green" if sim >= 60 else "orange")
        line_color = "#0D9488" if sim >= 80 else ("#16A34A" if sim >= 60 else "#D97706")

        folium.PolyLine(
            locations=[[target_lat, target_lon], [c_lat, c_lon]],
            color=line_color,
            weight=2,
            opacity=0.7,
            dash_array="4,6",
            tooltip=f"Comparable #{idx}: a {dist_m:,.0f} m ({sim:.1f}% similitud)",
        ).add_to(fmap)

        popup_html = (
            f"<b>Comparable #{idx} — {sim:.1f}% similitud</b><br>"
            f"{comp.get('neighborhood') or 'Gran Canaria'} ({comp.get('postal_code') or '-'})<br>"
            f"Precio: <b>{comp['asking_price_eur']:,.0f} €</b> "
            f"({comp['asking_price_per_m2']:,.0f} €/m²)<br>"
            f"Superficie: {comp['surface_m2']:.0f} m² · {comp['explanation']}"
        )
        folium.Marker(
            location=[c_lat, c_lon],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"#{idx} ({sim:.0f}%) · {comp['asking_price_eur']:,.0f} € · {dist_m:,.0f} m",
            icon=folium.Icon(color=marker_color, icon="building", prefix="fa"),
        ).add_to(fmap)
        bounds.append([float(c_lat), float(c_lon)])

    if len(bounds) > 1:
        fmap.fit_bounds(bounds, padding=(38, 38))

    legend_html = """
    <div style="position: fixed; bottom: 12px; left: 12px; z-index: 9999;
                background: rgba(11, 30, 48, 0.94); padding: 8px 11px; border-radius: 8px;
                border: 1px solid #1E3A54; box-shadow: 0 4px 12px rgba(0,0,0,0.35);
                font-family: Inter, sans-serif; font-size: 11px; color: #F1F5F9; line-height: 1.55;">
      <b style="color:#FFFFFF;">Leyenda</b><br>
      <span style="color:#60A5FA;font-weight:700;">■</span> Inmueble a valorar<br>
      <span style="color:#2DD4BF;font-weight:700;">■</span> Similitud alta (&ge; 80%)<br>
      <span style="color:#22C55E;font-weight:700;">■</span> Similitud media (60–79%)<br>
      <span style="color:#FBBF24;font-weight:700;">■</span> Similitud baja (&lt; 60%)
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))
    return fmap


def _build_island_overview_map(vv_pressure_df: pd.DataFrame) -> folium.Map:
    """Mapa interactivo de Gran Canaria con las zonas clave y presión de Vivienda Vacacional."""
    fmap = folium.Map(location=[27.96, -15.58], zoom_start=10, tiles="OpenStreetMap")

    vv_by_ine = (
        dict(zip(vv_pressure_df["municipality_ine"], vv_pressure_df["vv_count"], strict=False))
        if not vv_pressure_df.empty
        else {}
    )

    for label, preset in GC_PRESET_ZONES.items():
        ine = str(preset["municipality_ine"])
        muni_vv = int(vv_by_ine.get(ine, 0))
        radius = max(7, min(26, 6 + (muni_vv / 200)))
        color = "#B91C1C" if muni_vv >= 1500 else ("#D97706" if muni_vv >= 300 else "#0284C7")
        folium.CircleMarker(
            location=[float(preset["latitude"]), float(preset["longitude"])],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.65,
            popup=(
                f"<b>{label}</b><br>"
                f"Cierre Notariado ref.: <b>{preset['notariado_m2']:,.0f} €/m²</b><br>"
                f"Viviendas Vacacionales en el municipio: <b>{muni_vv:,}</b>"
            ),
            tooltip=f"{label} — {muni_vv:,} VV",
        ).add_to(fmap)

    return fmap


def _init_location_state() -> None:
    """Inicializa el estado de ubicación con un punto de referencia válido en Las Canteras."""
    default_preset = GC_PRESET_ZONES["Las Canteras (35007)"]
    defaults = {
        "loc_address_label": "Las Canteras, Las Palmas de Gran Canaria",
        "loc_municipality_ine": str(default_preset["municipality_ine"]),
        "loc_postal_code": str(default_preset["postal_code"]),
        "loc_latitude": float(default_preset["latitude"]),
        "loc_longitude": float(default_preset["longitude"]),
        "loc_status_msg": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_app() -> None:
    st.set_page_config(
        page_title="Real Estate Intelligence — Gran Canaria",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_location_state()

    service = load_service()
    health = service.check_health()

    # =========================================================================
    # BARRA LATERAL: GUÍA CONCISA + ESTADO TÉCNICO
    # =========================================================================
    with st.sidebar:
        st.markdown('<div class="re-brand">Real Estate Intelligence</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="re-brand-sub">Gran Canaria · Analítica y Valoración</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="re-side-box">
              <h4>Sobre el proyecto</h4>
              Plataforma de ingeniería de datos, análisis geoespacial y Machine Learning
              enfocada en los 21 municipios de Gran Canaria. Combina modelos con intervalos
              al 80%, explicabilidad SHAP, comparables PostGIS y fuentes abiertas oficiales.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="re-side-box">
              <h4>Guía rápida de prueba</h4>
              <b>1. Ubica el inmueble:</b> escribe una calle (ej. <i>Calle Víctor Hugo 58, Las Palmas</i>)
              y pulsa <b>Ubicar dirección</b>.<br><br>
              <b>2. Rellena la ficha:</b> introduce superficie, habitaciones, estado y el precio de un anuncio real.<br><br>
              <b>3. Analiza y exporta:</b> revisa los factores SHAP, los comparables y descarga el <b>Informe PDF</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        pg_badge = (
            '<span class="re-pill re-pill-ok">PostGIS activo</span>'
            if health["postgres_connected"]
            else '<span class="re-pill re-pill-warn">Modo offline</span>'
        )
        st.markdown(
            f"""
            <div class="re-side-box">
              <h4>Estado del sistema</h4>
              <div class="re-side-meta"><span>Base de datos</span><span>{pg_badge}</span></div>
              <div class="re-side-meta"><span>Modelo activo</span><code>{health["active_model_name"]}</code></div>
              <div class="re-side-meta"><span>Versión</span><code>{health["active_model_version"]}</code></div>
              <div class="re-side-meta"><span>Dataset L3</span><code>{health["dataset_version"][:18]}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Detalle arquitectónico, métricas y despliegue en README.md.")

    # Cabecera editorial principal
    st.markdown(
        """
        <div class="re-hero">
          <div class="re-eyebrow">Gran Canaria · Real Estate Analytics</div>
          <h1>Real Estate Intelligence</h1>
          <p>Valoración explicable con intervalos al 80% y SHAP · Comparables geoespaciales PostGIS ·
             Tendencias de oferta frente a cierres del Notariado · Detección cautelosa de discrepancias</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_val, tab_map, tab_trends, tab_opp = st.tabs(
        [
            "Simulador de Valoración",
            "Mapa de Gran Canaria y VV",
            "Tendencias de Mercado",
            "Detector de Discrepancias",
        ]
    )

    # =========================================================================
    # TAB 1 — SIMULADOR DE VALORACIÓN + DIRECCIÓN + PDF CON FOTOS
    # =========================================================================
    with tab_val:
        st.markdown(
            '<div class="re-section-title">1. Ubicación del inmueble</div>', unsafe_allow_html=True
        )
        col_addr, col_btn, col_preset = st.columns([2.5, 0.9, 1.6])
        with col_addr:
            address_query = st.text_input(
                "Dirección en Gran Canaria (búsqueda OpenStreetMap)",
                placeholder="Ej. Calle Víctor Hugo 58, Las Palmas de Gran Canaria",
                key="address_search_input",
            )
        with col_btn:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            locate_clicked = st.button("Ubicar dirección", use_container_width=True)
        with col_preset:
            preset_names = list(GC_PRESET_ZONES.keys())
            selected_preset_name = st.selectbox(
                "O elegir zona de referencia",
                options=["(Mantener ubicación actual)", *preset_names],
                index=0,
            )

        if locate_clicked and address_query.strip():
            with st.spinner("Localizando dirección en Gran Canaria..."):
                geo = geocode_gran_canaria_address(address_query)
            if geo is not None:
                st.session_state["loc_address_label"] = geo.display_name
                st.session_state["loc_municipality_ine"] = geo.municipality_ine
                if geo.postal_code:
                    st.session_state["loc_postal_code"] = geo.postal_code
                st.session_state["loc_latitude"] = geo.latitude
                st.session_state["loc_longitude"] = geo.longitude
                st.session_state["loc_status_msg"] = (
                    f"Ubicación localizada: {geo.display_name} "
                    f"(CP {st.session_state['loc_postal_code']} · "
                    f"{MUNICIPALITIES_BY_INE[geo.municipality_ine].name})"
                )
            else:
                st.warning(
                    "No se localizó esa dirección dentro de Gran Canaria. "
                    "Añade el municipio (ej. 'Calle Triana 40, Las Palmas') o usa una zona de referencia."
                )

        if selected_preset_name != "(Mantener ubicación actual)":
            preset = GC_PRESET_ZONES[selected_preset_name]
            st.session_state["loc_address_label"] = selected_preset_name
            st.session_state["loc_municipality_ine"] = str(preset["municipality_ine"])
            st.session_state["loc_postal_code"] = str(preset["postal_code"])
            st.session_state["loc_latitude"] = float(preset["latitude"])
            st.session_state["loc_longitude"] = float(preset["longitude"])
            st.session_state["loc_status_msg"] = f"Zona aplicada: {selected_preset_name}"

        if st.session_state["loc_status_msg"]:
            st.success(st.session_state["loc_status_msg"])
        else:
            st.caption(
                f"Ubicación activa: **{st.session_state['loc_address_label']}** "
                f"(CP {st.session_state['loc_postal_code']})"
            )

        st.markdown(
            '<div class="re-section-title">2. Ficha técnica del inmueble</div>',
            unsafe_allow_html=True,
        )
        muni_options = {f"{m.name} ({m.ine_code})": m.ine_code for m in GRAN_CANARIA_MUNICIPALITIES}
        muni_keys = list(muni_options.keys())
        current_ine = st.session_state["loc_municipality_ine"]
        default_muni_label = f"{MUNICIPALITIES_BY_INE[current_ine].name} ({current_ine})"
        default_muni_idx = (
            muni_keys.index(default_muni_label) if default_muni_label in muni_keys else 0
        )

        with st.form("valuation_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                selected_muni_label = st.selectbox(
                    "Municipio (INE)", options=muni_keys, index=default_muni_idx
                )
                postal_code = st.text_input(
                    "Código Postal", value=str(st.session_state["loc_postal_code"])
                )
            with c2:
                property_type = st.selectbox(
                    "Tipo de vivienda",
                    options=["flat", "penthouse", "duplex", "house", "chalet", "studio"],
                    format_func=lambda x: {
                        "flat": "Piso",
                        "penthouse": "Ático",
                        "duplex": "Dúplex",
                        "house": "Casa",
                        "chalet": "Chalet",
                        "studio": "Estudio",
                    }[x],
                )
                condition = st.selectbox(
                    "Estado de conservación",
                    options=["good", "new", "needs_renovation"],
                    format_func=lambda x: {
                        "good": "Buen estado",
                        "new": "Obra nueva",
                        "needs_renovation": "A reformar",
                    }[x],
                )
            with c3:
                surface_m2 = st.number_input(
                    "Superficie construida (m²)",
                    min_value=20.0,
                    max_value=1000.0,
                    value=90.0,
                    step=1.0,
                )
                rooms = st.number_input("Habitaciones", min_value=0, max_value=12, value=3, step=1)
            with c4:
                bathrooms = st.number_input("Baños", min_value=1, max_value=8, value=2, step=1)
                floor = st.number_input("Planta", min_value=0, max_value=30, value=2, step=1)

            c5, c6 = st.columns([1, 2])
            with c5:
                year_built = st.number_input(
                    "Año de construcción", min_value=1920, max_value=2026, value=1995, step=1
                )
            with c6:
                asking_input = st.number_input(
                    "Precio anunciado en portal (€) — opcional (0 = sin referencia)",
                    min_value=0.0,
                    max_value=5_000_000.0,
                    value=350_000.0,
                    step=5_000.0,
                )

            ex1, ex2, ex3, ex4, ex5 = st.columns(5)
            with ex1:
                has_elevator = st.checkbox("Ascensor", value=True)
            with ex2:
                has_terrace = st.checkbox("Terraza", value=True)
            with ex3:
                has_garage = st.checkbox("Garaje", value=False)
            with ex4:
                has_pool = st.checkbox("Piscina", value=False)
            with ex5:
                has_sea_view = st.checkbox("Vistas al mar", value=False)

            with st.expander("Ajuste fino de coordenadas (opcional)", expanded=False):
                lat_col, lon_col = st.columns(2)
                with lat_col:
                    latitude = st.number_input(
                        "Latitud (WGS84)",
                        value=float(st.session_state["loc_latitude"]),
                        format="%.5f",
                    )
                with lon_col:
                    longitude = st.number_input(
                        "Longitud (WGS84)",
                        value=float(st.session_state["loc_longitude"]),
                        format="%.5f",
                    )

            uploaded_photos = st.file_uploader(
                "Fotografías opcionales para el Informe PDF (máx. 6 imágenes JPG o PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help=(
                    "Cumplimiento RGPD: adjunta únicamente imágenes de estancias o vistas sin "
                    "personas. Se procesan en memoria y no se guardan en base de datos."
                ),
            )

            submitted = st.form_submit_button("Valorar vivienda y generar informe", type="primary")

        if submitted:
            municipality_ine = muni_options[selected_muni_label]
            asking_val = asking_input if asking_input > 0 else None
            val_req = ValuateRequest(
                municipality_ine=municipality_ine,
                postal_code=postal_code,
                property_type=property_type,
                condition=condition,
                surface_m2=float(surface_m2),
                rooms=int(rooms),
                bathrooms=int(bathrooms),
                floor=int(floor),
                year_built=int(year_built),
                has_elevator=has_elevator,
                has_terrace=has_terrace,
                has_garage=has_garage,
                has_pool=has_pool,
                has_sea_view=has_sea_view,
                latitude=float(latitude),
                longitude=float(longitude),
                asking_price_eur=asking_val,
            )
            pred, vv_500m, notariado_m2 = service.valuate(val_req)

            comp_req = ComparablesRequest(
                latitude=float(latitude),
                longitude=float(longitude),
                municipality_ine=municipality_ine,
                operation="sale",
                property_type=property_type,
                surface_m2=float(surface_m2),
                rooms=int(rooms),
                condition=condition,
                year_built=int(year_built),
                asking_price_eur=asking_val,
                top_k=5,
            )
            comp_res, comp_backend = service.find_comparables(comp_req)
            comp_dicts = [c.to_dict() for c in comp_res.comparables]

            photos_payload = [(f.name, f.getvalue()) for f in (uploaded_photos or [])[:6]]
            report_input = PropertyReportInput(
                address_label=str(st.session_state["loc_address_label"]),
                municipality_ine=municipality_ine,
                postal_code=postal_code,
                property_type=property_type,
                condition=condition,
                surface_m2=float(surface_m2),
                rooms=int(rooms),
                bathrooms=int(bathrooms),
                floor=int(floor),
                year_built=int(year_built),
                has_elevator=has_elevator,
                has_terrace=has_terrace,
                has_garage=has_garage,
                has_pool=has_pool,
                has_sea_view=has_sea_view,
                vv_count_500m=vv_500m,
                notariado_closing_eur_m2=notariado_m2,
                photos=photos_payload,
            )
            pdf_bytes = generate_valuation_pdf(report_input, pred, comp_dicts)

            st.session_state["last_valuation"] = {
                "pred": pred,
                "vv_500m": vv_500m,
                "notariado_m2": notariado_m2,
                "asking_val": asking_val,
                "postal_code": postal_code,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "surface_m2": float(surface_m2),
                "address_label": str(st.session_state["loc_address_label"]),
                "comp_res": comp_res,
                "comp_backend": comp_backend,
                "comp_dicts": comp_dicts,
                "pdf_bytes": pdf_bytes,
                "photo_count": len(photos_payload),
            }

        if "last_valuation" in st.session_state:
            res = st.session_state["last_valuation"]
            pred = res["pred"]
            comp_res = res["comp_res"]
            comp_dicts = res["comp_dicts"]

            hdr_l, hdr_r = st.columns([2.3, 1])
            with hdr_l:
                st.markdown(
                    '<div class="re-section-title">3. Resultado de valoración y explicabilidad</div>',
                    unsafe_allow_html=True,
                )
            with hdr_r:
                st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
                photo_note = f" ({res['photo_count']} fotos)" if res["photo_count"] > 0 else ""
                st.download_button(
                    label=f"Descargar informe PDF{photo_note}",
                    data=res["pdf_bytes"],
                    file_name=f"valoracion_gc_{res['postal_code']}_{pred.evaluated_at[:10]}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                _kpi_card_html(
                    "Precio estimado",
                    f"{pred.predicted_price_eur:,.0f} €",
                    f"Modelo {pred.model_name}",
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                _kpi_card_html(
                    "Estimado por m²",
                    f"{pred.predicted_price_per_m2:,.0f} €/m²",
                    f"Notariado CP {res['postal_code']}: {res['notariado_m2']:,.0f} €/m²",
                    accent="accent-teal",
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                _kpi_card_html(
                    "Rango probable (80%)",
                    f"{pred.prediction_interval_low:,.0f} – {pred.prediction_interval_high:,.0f} €",
                    f"Incertidumbre {pred.uncertainty_band} (±{pred.uncertainty_score * 100:.1f}%)",
                    accent="accent-blue",
                ),
                unsafe_allow_html=True,
            )
            if pred.asking_vs_predicted_pct is not None and res["asking_val"]:
                diff_eur = res["asking_val"] - pred.predicted_price_eur
                k4.markdown(
                    _kpi_card_html(
                        "Anunciado vs. Estimado",
                        f"{pred.asking_vs_predicted_pct:+.1f}%",
                        f"Diferencia: {diff_eur:+,.0f} € (anuncio: {res['asking_val']:,.0f} €)",
                        accent="accent-amber",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                k4.markdown(
                    _kpi_card_html(
                        "Presión turística (500 m)",
                        f"{res['vv_500m']:,} VV",
                        "Registro oficial ISTAC (PostGIS)",
                        accent="accent-amber",
                    ),
                    unsafe_allow_html=True,
                )

            st.caption(
                f"Contexto territorial: **{res['vv_500m']:,}** Viviendas Vacacionales en 500 m · "
                f"Cierre Notariado ref. CP {res['postal_code']}: **{res['notariado_m2']:,.0f} €/m²** · "
                f"Versión `{pred.model_version}` · Dataset `{pred.dataset_version}`"
            )

            left_col, right_col = st.columns([1, 1.15], gap="large")
            with left_col:
                st.markdown(
                    '<div class="re-panel-label">Factores explicativos (Top 5 SHAP en €)</div>',
                    unsafe_allow_html=True,
                )
                shap_df = pd.DataFrame(
                    [
                        {
                            "Factor": f"{f.feature} = {f.value}",
                            "Impacto (€)": f.impact_eur,
                            "Dirección": "Incrementa valor"
                            if f.impact_eur >= 0
                            else "Reduce valor",
                        }
                        for f in pred.top_shap_factors
                    ]
                )
                fig_shap = px.bar(
                    shap_df.iloc[::-1],
                    x="Impacto (€)",
                    y="Factor",
                    orientation="h",
                    color="Dirección",
                    color_discrete_map={"Incrementa valor": "#2DD4BF", "Reduce valor": "#F87171"},
                )
                fig_shap.update_layout(
                    height=360,
                    margin=dict(l=10, r=15, t=12, b=10),
                    paper_bgcolor="#0B1E30",
                    plot_bgcolor="#071625",
                    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                fig_shap.update_xaxes(gridcolor="#17334F", zerolinecolor="#475569")
                fig_shap.update_yaxes(gridcolor="#17334F")
                st.plotly_chart(fig_shap, use_container_width=True)

            with right_col:
                st.markdown(
                    '<div class="re-panel-label">Comparables cercanos (Modelo B)</div>',
                    unsafe_allow_html=True,
                )
                fmap = _build_valuation_map(
                    res["latitude"],
                    res["longitude"],
                    f"{res['address_label']} ({res['surface_m2']:.0f} m²)",
                    comp_dicts,
                    initial_radius_m=comp_res.radius_initial_m,
                )
                components.html(fmap._repr_html_(), height=360)
                st.caption(
                    f"Motor: `{res['comp_backend']}` · Radio usado: {comp_res.radius_used_m:,.0f} m · "
                    f"Mediana comparables: {comp_res.comparable_median_eur_m2 or '-'} €/m²"
                )

            if comp_dicts:
                st.markdown(
                    '<div class="re-section-title">Detalle de comparables seleccionados</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    pd.DataFrame(comp_dicts)[
                        [
                            "similarity_score",
                            "neighborhood",
                            "postal_code",
                            "property_type",
                            "surface_m2",
                            "rooms",
                            "asking_price_eur",
                            "asking_price_per_m2",
                            "delta_distance_m",
                            "explanation",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

    # =========================================================================
    # TAB 2 — MAPA DE GRAN CANARIA Y PRESIÓN VV (ISTAC REAL)
    # =========================================================================
    with tab_map:
        st.markdown(
            '<div class="re-section-title">Mapa territorial de Gran Canaria y Viviendas Vacacionales (ISTAC)</div>',
            unsafe_allow_html=True,
        )
        try:
            l2_df, vv_df, not_df = load_eda_inputs_from_db()
            source_msg = (
                f"Datos consultados en tiempo real desde PostgreSQL + PostGIS "
                f"({vv_df.height:,} Viviendas Vacacionales registradas en Gran Canaria)."
            )
        except Exception:
            l2_df, vv_df, not_df = load_eda_inputs_offline()
            source_msg = (
                "Mostrando datos de muestra offline (inicia PostgreSQL + PostGIS para consultar "
                "el registro completo de Viviendas Vacacionales)."
            )

        st.info(source_msg)
        eda = compute_gran_canaria_eda(l2_df, vv_df, not_df)
        vv_pd = pd.DataFrame(eda.vv_pressure_by_municipality.to_dicts())

        m_col1, m_col2 = st.columns([1.2, 1], gap="large")
        with m_col1:
            island_map = _build_island_overview_map(vv_pd)
            components.html(island_map._repr_html_(), height=470)
        with m_col2:
            if not vv_pd.empty:
                fig_vv = px.bar(
                    vv_pd.head(10).iloc[::-1],
                    x="vv_count",
                    y="municipality_name",
                    orientation="h",
                    color="zone_segment",
                    color_discrete_sequence=["#1664FF", "#2DD4BF", "#60A5FA", "#FBBF24", "#A78BFA"],
                    title="Top 10 municipios por Viviendas Vacacionales",
                    labels={"vv_count": "Viviendas Vacacionales", "municipality_name": "Municipio"},
                )
                fig_vv.update_layout(
                    height=470,
                    margin=dict(l=10, r=15, t=42, b=10),
                    paper_bgcolor="#0B1E30",
                    plot_bgcolor="#071625",
                    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
                    title_font=dict(family="Newsreader, Georgia, serif", size=17, color="#FFFFFF"),
                )
                fig_vv.update_xaxes(gridcolor="#17334F")
                st.plotly_chart(fig_vv, use_container_width=True)

    # =========================================================================
    # TAB 3 — TENDENCIAS (ANUNCIADO VS. NOTARIADO E ISTAC)
    # =========================================================================
    with tab_trends:
        st.markdown(
            '<div class="re-section-title">Evolución y brecha: Precio Anunciado vs. Cierre Real (Notariado) vs. ISTAC</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Separación metodológica estricta: el precio anunciado (oferta) se muestra siempre "
            "diferenciado del precio real de cierre ante notario y del valor tasado oficial."
        )
        zone_level = st.radio(
            "Nivel de agrupación:",
            options=["zone_segment", "postal_code", "municipality"],
            format_func=lambda x: {
                "zone_segment": "Segmento de Gran Canaria",
                "postal_code": "Código Postal",
                "municipality": "Municipio",
            }[x],
            horizontal=True,
        )
        trends = service.get_market_trends(zone_type=zone_level)
        trends_df = pd.DataFrame(
            [
                {
                    "Zona": z["zone_label"],
                    "Precio Anunciado (€/m²)": z["latest_asking_eur_m2"],
                    "Cierre Real Notariado (€/m²)": z["latest_notariado_closing_eur_m2"],
                    "Valor Tasado ISTAC (€/m²)": z["latest_istac_appraised_eur_m2"],
                    "Brecha vs. Notariado (%)": z["latest_spread_vs_notariado_pct"],
                    "Variación acum. (%)": z["cumulative_asking_change_pct"],
                    "Tendencia": z["trend_direction"],
                }
                for z in trends
            ]
        )
        if not trends_df.empty:
            fig_t = go.Figure()
            fig_t.add_bar(
                name="Precio Anunciado (€/m²)",
                x=trends_df["Zona"],
                y=trends_df["Precio Anunciado (€/m²)"],
                marker_color="#1664FF",
            )
            fig_t.add_bar(
                name="Cierre Real Notariado (€/m²)",
                x=trends_df["Zona"],
                y=trends_df["Cierre Real Notariado (€/m²)"],
                marker_color="#2DD4BF",
            )
            fig_t.add_bar(
                name="Valor Tasado ISTAC (€/m²)",
                x=trends_df["Zona"],
                y=trends_df["Valor Tasado ISTAC (€/m²)"],
                marker_color="#94A3B8",
            )
            fig_t.update_layout(
                barmode="group",
                height=420,
                yaxis_title="€/m²",
                paper_bgcolor="#0B1E30",
                plot_bgcolor="#071625",
                font=dict(family="Inter, sans-serif", color="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_t.update_yaxes(gridcolor="#17334F")
            st.plotly_chart(fig_t, use_container_width=True)
            st.dataframe(trends_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4 — DETECTOR DE DISCREPANCIAS (MODELO D)
    # =========================================================================
    with tab_opp:
        st.markdown(
            '<div class="re-section-title">Detector de Discrepancias Estadísticas (Modelo D)</div>',
            unsafe_allow_html=True,
        )
        disclaimer, alerts = service.get_opportunities()
        st.warning(disclaimer)

        sig_filter = st.selectbox(
            "Filtrar por señal estadística:",
            options=[
                "Todas",
                "below_estimated_value",
                "above_estimated_value",
                "repeated_price_drops",
                "prolonged_days_on_market",
            ],
        )
        filtered = (
            alerts if sig_filter == "Todas" else [a for a in alerts if sig_filter in a.signals]
        )
        if filtered:
            opp_df = pd.DataFrame(
                [
                    {
                        "Inmueble": a.property_entity_id[:10],
                        "Barrio": a.neighborhood,
                        "CP": a.postal_code,
                        "Anunciado (€)": a.asking_price_eur,
                        "Estimado Mod. A (€)": a.predicted_price_eur,
                        "Residual (%)": a.residual_pct,
                        "Señales": ", ".join(a.signals),
                        "Confianza": a.confidence_level,
                        "Cautelas de calidad": " | ".join(a.quality_caveats),
                    }
                    for a in filtered
                ]
            )
            st.dataframe(opp_df, use_container_width=True, hide_index=True)
        else:
            st.info("No se registran discrepancias para ese filtro.")


if __name__ == "__main__":
    render_app()
