"""Definición centralizada de cadencias (cron) para los 5 flows de Prefect."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FlowScheduleSpec:
    """Especificación declarativa de calendario para cada pipeline desacoplado."""

    flow_name: str
    cron: str
    timezone: str
    cadence_description: str
    decoupled_from_retraining: bool


PIPELINE_SCHEDULES: tuple[FlowScheduleSpec, ...] = (
    FlowScheduleSpec(
        flow_name="ingest_official_sources_flow",
        cron="0 3 1 * *",  # Día 1 de cada mes a las 03:00 (Canarias)
        timezone="Atlantic/Canary",
        cadence_description="Mensual (ISTAC VV) / Semestral (Catastro INSPIRE)",
        decoupled_from_retraining=True,
    ),
    FlowScheduleSpec(
        flow_name="ingest_listings_flow",
        cron="0 4 * * 1",  # Todos los lunes a las 04:00 (Canarias)
        timezone="Atlantic/Canary",
        cadence_description="Semanal (conectores enchufables de anuncios)",
        decoupled_from_retraining=True,
    ),
    FlowScheduleSpec(
        flow_name="transform_l0_to_l2_flow",
        cron="30 4 * * 1",  # Lunes 04:30 tras ingesta de anuncios
        timezone="Atlantic/Canary",
        cadence_description="Semanal (limpieza L1, Entity Resolution y features PostGIS L2)",
        decoupled_from_retraining=True,
    ),
    FlowScheduleSpec(
        flow_name="monitor_market_flow",
        cron="0 5 * * 1",  # Lunes 05:00 tras actualización L2
        timezone="Atlantic/Canary",
        cadence_description="Semanal (Modelo E: PSI/KS drift y salud de mercado)",
        decoupled_from_retraining=True,
    ),
    FlowScheduleSpec(
        flow_name="train_valuation_flow",
        cron="0 6 1 * *",  # Mensual o bajo demanda cuando monitor_market_flow detecta drift
        timezone="Atlantic/Canary",
        cadence_description="Mensual / por umbral de drift (L3 + MLflow + Champion vs. Challenger)",
        decoupled_from_retraining=False,
    ),
)
