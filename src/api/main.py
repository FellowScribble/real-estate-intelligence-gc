"""Aplicación FastAPI principal — Real Estate Intelligence (Gran Canaria)."""

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query

from src.api.schemas import (
    ComparablesRequest,
    ComparablesResponse,
    HealthResponse,
    MarketTrendsResponse,
    OpportunitiesResponse,
    ShapFactorResponse,
    ValuateRequest,
    ValuateResponse,
)
from src.api.service import RealEstateIntelligenceService, get_service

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
