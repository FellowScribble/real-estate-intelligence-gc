"""Aplicación FastAPI principal — Real Estate Intelligence (Gran Canaria)."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response

from src.api.schemas import (
    ComparablesRequest,
    ComparablesResponse,
    GeocodeResponse,
    HealthResponse,
    MarketTrendsResponse,
    OpportunitiesResponse,
    PdfReportRequest,
    ShapFactorResponse,
    TerritoryVVResponse,
    ValuateRequest,
    ValuateResponse,
)
from src.api.service import RealEstateIntelligenceService, get_service
from src.ingestion.geocoding import geocode_gran_canaria_address
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

WEB_INDEX_PATH = Path(__file__).resolve().parents[1] / "web" / "index.html"
ServiceDep = Annotated[RealEstateIntelligenceService, Depends(get_service)]

app = FastAPI(
    title="Real Estate Intelligence — Gran Canaria API",
    description=(
        "API REST de valoración inmobiliaria explicable (Modelo A + SHAP + intervalos 80%), "
        "comparables geoespaciales PostGIS (Modelo B), tendencias separando precio anunciado "
        "vs. Notariado/ISTAC (Modelo C) y detección cautelosa de discrepancias (Modelo D)."
    ),
    version="0.3.0",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_web_app() -> HTMLResponse:
    """Sirve la aplicación web interactiva de Real Estate Intelligence — Gran Canaria."""
    if not WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
    return HTMLResponse(content=WEB_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(service: ServiceDep) -> HealthResponse:
    """Comprueba estado de la API, PostgreSQL + PostGIS y versión del Champion activo."""
    return HealthResponse(**service.check_health())


@app.post("/v1/valuate", response_model=ValuateResponse, tags=["Valuation (Model A)"])
def valuate_property(request: ValuateRequest, service: ServiceDep) -> ValuateResponse:
    """Valora una vivienda en Gran Canaria devolviendo rango al 80%, SHAP y trazabilidad."""
    try:
        pred, vv_500m, notariado_m2 = service.valuate(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ValuateResponse(
        predicted_price_eur=pred.predicted_price_eur,
        predicted_price_per_m2=pred.predicted_price_per_m2,
        prediction_interval_low=pred.prediction_interval_low,
        prediction_interval_high=pred.prediction_interval_high,
        uncertainty_score=pred.uncertainty_score,
        uncertainty_band=pred.uncertainty_band,
        asking_price_eur=pred.asking_price_eur,
        asking_vs_predicted_pct=pred.asking_vs_predicted_pct,
        top_shap_factors=[
            ShapFactorResponse(
                feature=f.feature,
                value=f.value,
                impact_eur=f.impact_eur,
                direction=f.direction,
            )
            for f in pred.top_shap_factors
        ],
        model_name=pred.model_name,
        model_version=pred.model_version,
        dataset_version=pred.dataset_version,
        prediction_date=pred.evaluated_at,
        resolved_vv_count_500m=vv_500m,
        resolved_notariado_closing_eur_m2=notariado_m2,
    )


@app.post("/v1/comparables", response_model=ComparablesResponse, tags=["Comparables (Model B)"])
def find_comparables(request: ComparablesRequest, service: ServiceDep) -> ComparablesResponse:
    """Devuelve el Top-K de inmuebles comparables con similitud ponderada y deltas."""
    try:
        res, backend = service.find_comparables(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ComparablesResponse(
        **res.to_dict(),
        source_backend=backend,
    )


@app.get("/v1/market/trends", response_model=MarketTrendsResponse, tags=["Market (Model C)"])
def get_market_trends(
    service: ServiceDep,
    zone_type: Annotated[
        str,
        Query(pattern="^(postal_code|municipality|zone_segment)$"),
    ] = "postal_code",
) -> MarketTrendsResponse:
    """Devuelve tendencias de Gran Canaria separando precio anunciado, Notariado e ISTAC."""
    zones = service.get_market_trends(zone_type=zone_type)
    return MarketTrendsResponse(
        zone_type=zone_type,
        methodology_note=(
            "Las curvas de precio anunciado (asking price), precio real de cierre ante notario "
            "(Notariado) y valor tasado (ISTAC) se muestran siempre en campos separados."
        ),
        zones=zones,
    )


@app.get(
    "/v1/opportunities", response_model=OpportunitiesResponse, tags=["Opportunities (Model D)"]
)
def get_opportunities(
    service: ServiceDep,
    signal: Annotated[
        str | None,
        Query(
            description="Filtro opcional por señal (ej. below_estimated_value, repeated_price_drops)."
        ),
    ] = None,
) -> OpportunitiesResponse:
    """Devuelve discrepancias estadísticas con banderas de calidad (nunca 'gangas')."""
    disclaimer, alerts = service.get_opportunities(signal=signal)
    return OpportunitiesResponse(
        disclaimer=disclaimer,
        total_alerts=len(alerts),
        alerts=[a.to_dict() for a in alerts],
    )


@app.get("/v1/geocode", response_model=GeocodeResponse, tags=["Territory"])
def geocode_address(
    q: Annotated[str, Query(min_length=3, max_length=200, description="Dirección en Gran Canaria")],
) -> GeocodeResponse:
    """Geocodifica una dirección dentro de Gran Canaria mediante OpenStreetMap Nominatim."""
    geo = geocode_gran_canaria_address(q)
    if geo is None:
        return GeocodeResponse(found=False)
    muni = MUNICIPALITIES_BY_INE.get(geo.municipality_ine)
    return GeocodeResponse(
        found=True,
        display_name=geo.display_name,
        municipality_ine=geo.municipality_ine,
        municipality_name=muni.name if muni else None,
        postal_code=geo.postal_code,
        latitude=geo.latitude,
        longitude=geo.longitude,
    )


@app.get("/v1/territory/vv", response_model=TerritoryVVResponse, tags=["Territory"])
def get_territory_vv(service: ServiceDep) -> TerritoryVVResponse:
    """Devuelve distribución municipal de Viviendas Vacacionales (ISTAC / PostGIS)."""
    return TerritoryVVResponse(**service.get_territory_vv_summary())


@app.post("/v1/report/pdf", tags=["Reporting"])
def create_valuation_pdf(request: PdfReportRequest, service: ServiceDep) -> Response:
    """Genera y descarga el informe ejecutivo de valoración en formato PDF (A4)."""
    try:
        pdf_bytes = service.generate_pdf_report(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    filename = f"valoracion_gran_canaria_{request.postal_code}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
