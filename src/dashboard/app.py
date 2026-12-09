"""Dashboard interactivo — Real Estate Intelligence (Gran Canaria).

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
from src.warehouse.municipalities import GRAN_CANARIA_MUNICIPALITIES, MUNICIPALITIES_BY_INE


@st.cache_resource
def load_service() -> RealEstateIntelligenceService:
    """Inicializa y cachea el servicio de valoración (Champion + PostGIS/offline)."""
    svc = RealEstateIntelligenceService()
    svc.get_engine()
    return svc


def _build_valuation_map(
    target_lat: float,
    target_lon: float,
    target_label: str,
    comparables: list[dict[str, Any]],
    initial_radius_m: float = 500.0,
) -> folium.Map:
    """Construye un mapa Folium auto-ajustado con radio inicial, líneas de distancia y leyenda."""
    fmap = folium.Map(location=[target_lat, target_lon], zoom_start=14, tiles="OpenStreetMap")

    # Círculo visual del radio inicial de búsqueda (p. ej. 500 m en zona urbana)
    folium.Circle(
        location=[target_lat, target_lon],
        radius=initial_radius_m,
        color="#0284c7",
        weight=1.5,
        dash_array="5,5",
        fill=True,
        fill_color="#0284c7",
        fill_opacity=0.08,
        tooltip=f"Radio inicial ideal ({initial_radius_m:.0f} m)",
    ).add_to(fmap)

    folium.Marker(
        location=[target_lat, target_lon],
        popup=f"<b>Vivienda a valorar</b><br>{target_label}",
        tooltip="Inmueble objetivo",
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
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
        line_color = "#0d9488" if sim >= 80 else ("#16a34a" if sim >= 60 else "#d97706")

        # Línea discontinua conectando el inmueble objetivo con cada comparable
        folium.PolyLine(
            locations=[[target_lat, target_lon], [c_lat, c_lon]],
            color=line_color,
            weight=2,
            opacity=0.65,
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
        fmap.fit_bounds(bounds, padding=(35, 35))

    legend_html = """
    <div style="position: fixed; bottom: 12px; left: 12px; z-index: 9999;
                background: rgba(255,255,255,0.92); padding: 8px 10px; border-radius: 6px;
                border: 1px solid #cbd5e1; font-size: 11px; color: #1e293b; line-height: 1.5;">
      <b>Leyenda</b><br>
      🔵 Inmueble a valorar<br>
      🟢 Similitud alta (≥ 80%)<br>
      🟩 Similitud media (60–79%)<br>
      🟠 Similitud baja (&lt; 60%)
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
        color = "#dc2626" if muni_vv >= 1500 else ("#d97706" if muni_vv >= 300 else "#0284c7")
        folium.CircleMarker(
            location=[float(preset["latitude"]), float(preset["longitude"])],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.65,
            popup=(
                f"<b>{label}</b><br>"
                f"Cierre Notariado ref.: <b>{preset['notariado_m2']:,.0f} €/m²</b><br>"
                f"VV registradas en el municipio: <b>{muni_vv:,}</b>"
            ),
            tooltip=f"{label} — {muni_vv:,} VV",
        ).add_to(fmap)

    return fmap


def render_app() -> None:
    st.set_page_config(
        page_title="Real Estate Intelligence — Gran Canaria",
        page_icon="🏝️",
        layout="wide",
    )

    service = load_service()
    health = service.check_health()

    # Barra lateral: estado técnico y trazabilidad en vivo
    with st.sidebar:
        st.title("🏝️ Real Estate GC")
        st.caption("Inteligencia Inmobiliaria · Gran Canaria")
        st.divider()
        pg_badge = "🟢 Conectado" if health["postgres_connected"] else "🟡 Modo offline"
        st.markdown(f"**PostgreSQL + PostGIS:** {pg_badge}")
        st.markdown(f"**Modelo activo:** `{health['active_model_name']}`")
        st.markdown(f"**Versión:** `{health['active_model_version']}`")
        st.markdown(f"**Dataset L3:** `{health['dataset_version']}`")
        st.divider()
        st.info(
            "Consejo para tu prueba humana: abre Idealista o Fotocasa en otra pestaña, "
            "copia los datos de un piso real de Gran Canaria en el Simulador y compara "
            "la estimación, el rango al 80% y los factores SHAP."
        )

    st.title("Real Estate Intelligence — Gran Canaria")
    st.caption(
        "Valoración explicable (Modelo A + SHAP) · Comparables PostGIS (Modelo B) · "
        "Tendencias Anunciado vs. Notariado (Modelo C) · Discrepancias con cautelas (Modelo D)"
    )

    tab_val, tab_map, tab_trends, tab_opp = st.tabs(
        [
            "🏠 Simulador de Valoración",
            "🗺️ Mapa GC y Vivienda Vacacional",
            "📈 Tendencias (Anunciado vs. Notariado)",
            "🔍 Detector de Discrepancias",
        ]
    )

    # =========================================================================
    # TAB 1 — SIMULADOR DE VALORACIÓN + SHAP + COMPARABLES
    # =========================================================================
    with tab_val:
        st.subheader("Valora una vivienda real o simulada en Gran Canaria")
        preset_names = list(GC_PRESET_ZONES.keys())
        col_preset, col_muni = st.columns([2, 2])
        with col_preset:
            selected_preset_name = st.selectbox(
                "Zona rápida de Gran Canaria (rellena CP y coordenadas)",
                options=preset_names,
                index=0,
            )
        preset = GC_PRESET_ZONES[selected_preset_name]
        muni_options = {f"{m.name} ({m.ine_code})": m.ine_code for m in GRAN_CANARIA_MUNICIPALITIES}
        default_muni_label = f"{MUNICIPALITIES_BY_INE[preset['municipality_ine']].name} ({preset['municipality_ine']})"
        with col_muni:
            selected_muni_label = st.selectbox(
                "Municipio oficial (21 municipios INE)",
                options=list(muni_options.keys()),
                index=list(muni_options.keys()).index(default_muni_label),
            )
        municipality_ine = muni_options[selected_muni_label]

        with st.form("valuation_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                postal_code = st.text_input("Código Postal", value=str(preset["postal_code"]))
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
            with c2:
                surface_m2 = st.number_input(
                    "Superficie (m²)", min_value=20.0, max_value=1000.0, value=88.0, step=1.0
                )
                condition = st.selectbox(
                    "Estado",
                    options=["good", "new", "needs_renovation"],
                    format_func=lambda x: {
                        "good": "Buen estado",
                        "new": "Obra nueva",
                        "needs_renovation": "A reformar",
                    }[x],
                )
            with c3:
                rooms = st.number_input("Habitaciones", min_value=0, max_value=12, value=3, step=1)
                bathrooms = st.number_input("Baños", min_value=1, max_value=8, value=2, step=1)
            with c4:
                floor = st.number_input("Planta", min_value=0, max_value=30, value=3, step=1)
                year_built = st.number_input(
                    "Año de construcción", min_value=1920, max_value=2026, value=1995, step=1
                )

            c5, c6, c7 = st.columns([1.2, 1.2, 1.6])
            with c5:
                latitude = st.number_input(
                    "Latitud (WGS84)", value=float(preset["latitude"]), format="%.5f"
                )
            with c6:
                longitude = st.number_input(
                    "Longitud (WGS84)", value=float(preset["longitude"]), format="%.5f"
                )
            with c7:
                asking_input = st.number_input(
                    "Precio anunciado en portal (€) — opcional (0 = sin precio)",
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

            submitted = st.form_submit_button(
                "🔮 Valorar vivienda y buscar comparables", type="primary"
            )

        if submitted:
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

            # KPIs principales
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Precio estimado", f"{pred.predicted_price_eur:,.0f} €")
            k2.metric("Precio estimado / m²", f"{pred.predicted_price_per_m2:,.0f} €/m²")
            k3.metric(
                "Rango probable (80%)",
                f"{pred.prediction_interval_low:,.0f} € – {pred.prediction_interval_high:,.0f} €",
                help=f"Incertidumbre: {pred.uncertainty_band} (±{pred.uncertainty_score * 100:.1f}%)",
            )
            if pred.asking_vs_predicted_pct is not None:
                k4.metric(
                    "Anunciado vs. Estimado",
                    f"{pred.asking_vs_predicted_pct:+.1f}%",
                    delta=f"{asking_val - pred.predicted_price_eur:+,.0f} €"
                    if asking_val
                    else None,
                    delta_color="inverse",
                )
            else:
                k4.metric(
                    "Incertidumbre",
                    f"{pred.uncertainty_band.upper()} (±{pred.uncertainty_score * 100:.1f}%)",
                )

            st.caption(
                f"Contexto territorial resuelto: **{vv_500m}** Viviendas Vacacionales en 500 m · "
                f"Cierre Notariado ref. CP {postal_code}: **{notariado_m2:,.0f} €/m²** · "
                f"Modelo `{pred.model_name}` (`{pred.model_version}`) · Dataset `{pred.dataset_version}`"
            )

            # SHAP + Mapa Comparables en paralelo
            left_col, right_col = st.columns([1, 1.15])
            with left_col:
                st.markdown("#### Explicabilidad local (Top 5 factores SHAP en €)")
                shap_df = pd.DataFrame(
                    [
                        {
                            "Factor": f"{f.feature} = {f.value}",
                            "Impacto (€)": f.impact_eur,
                            "Dirección": "Sube precio" if f.impact_eur >= 0 else "Baja precio",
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
                    color_discrete_map={"Sube precio": "#0d9488", "Baja precio": "#dc2626"},
                )
                fig_shap.update_layout(
                    height=340, margin=dict(l=10, r=10, t=20, b=10), showlegend=True
                )
                st.plotly_chart(fig_shap, use_container_width=True)

            with right_col:
                st.markdown("#### Comparables cercanos (Modelo B)")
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
                fmap = _build_valuation_map(
                    float(latitude),
                    float(longitude),
                    f"{selected_preset_name} ({surface_m2:.0f} m²)",
                    comp_dicts,
                    initial_radius_m=comp_res.radius_initial_m,
                )
                components.html(fmap._repr_html_(), height=340)
                st.caption(
                    f"Motor: `{comp_backend}` · Radio usado: {comp_res.radius_used_m:,.0f} m · "
                    f"Mediana comparables: {comp_res.comparable_median_eur_m2 or '-'} €/m²"
                )

            if comp_dicts:
                st.markdown("##### Detalle de comparables seleccionados")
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
        st.subheader("Mapa territorial de Gran Canaria y Viviendas Vacacionales (ISTAC)")
        try:
            l2_df, vv_df, not_df = load_eda_inputs_from_db()
            source_msg = f"Datos leídos en vivo desde PostgreSQL + PostGIS ({vv_df.height:,} Viviendas Vacacionales reales)."
        except Exception:
            l2_df, vv_df, not_df = load_eda_inputs_offline()
            source_msg = "Mostrando datos de muestra offline (enciende PostgreSQL con Podman para ver las 10.779 VV reales)."

        st.info(source_msg)
        eda = compute_gran_canaria_eda(l2_df, vv_df, not_df)
        vv_pd = pd.DataFrame(eda.vv_pressure_by_municipality.to_dicts())

        m_col1, m_col2 = st.columns([1.2, 1])
        with m_col1:
            island_map = _build_island_overview_map(vv_pd)
            components.html(island_map._repr_html_(), height=460)
        with m_col2:
            if not vv_pd.empty:
                fig_vv = px.bar(
                    vv_pd.head(10).iloc[::-1],
                    x="vv_count",
                    y="municipality_name",
                    orientation="h",
                    color="zone_segment",
                    title="Top 10 municipios de Gran Canaria por Viviendas Vacacionales",
                    labels={"vv_count": "Viviendas Vacacionales", "municipality_name": "Municipio"},
                )
                fig_vv.update_layout(height=460, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_vv, use_container_width=True)

    # =========================================================================
    # TAB 3 — TENDENCIAS (ANUNCIADO VS. NOTARIADO E ISTAC)
    # =========================================================================
    with tab_trends:
        st.subheader("Evolución y brecha: Precio Anunciado vs. Cierre Real (Notariado) vs. ISTAC")
        st.caption(
            "Regla metodológica estricta: jamás mezclamos precio anunciado (oferta) con "
            "precios reales de cierre ante notario ni valores tasados del ISTAC."
        )
        zone_level = st.radio(
            "Agrupar por:",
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
                marker_color="#0284c7",
            )
            fig_t.add_bar(
                name="Cierre Real Notariado (€/m²)",
                x=trends_df["Zona"],
                y=trends_df["Cierre Real Notariado (€/m²)"],
                marker_color="#0d9488",
            )
            fig_t.add_bar(
                name="Valor Tasado ISTAC (€/m²)",
                x=trends_df["Zona"],
                y=trends_df["Valor Tasado ISTAC (€/m²)"],
                marker_color="#64748b",
            )
            fig_t.update_layout(barmode="group", height=420, yaxis_title="€/m²")
            st.plotly_chart(fig_t, use_container_width=True)
            st.dataframe(trends_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4 — DETECTOR DE DISCREPANCIAS (MODELO D)
    # =========================================================================
    with tab_opp:
        st.subheader("Detector de Discrepancias Estadísticas (Modelo D)")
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
            st.info("No hay discrepancias para ese filtro.")


if __name__ == "__main__":
    render_app()
