---
name: re-gc-product-delivery
description: >-
  Use this skill when building or maintaining Prefect orchestration pipelines,
  FastAPI endpoints, the Streamlit interactive dashboard (Plotly + Folium),
  PDF valuation reports, Docker Compose setup, Pytest suites, or GitHub CI/CD
  and portfolio documentation.
---

# Product Delivery, Orchestration & MLOps (`v1 -> v3`)

Use this workflow to turn the data layers and ML engines into a reproducible, portfolio-grade software product.

## Component Standards

1. **Docker & Local Reproducibility:**
   - Maintain a clean `docker-compose.yml` running `postgres` (with `postgis/postgis` image), `mlflow`, `api` (FastAPI), and `dashboard` (Streamlit).
   - Provide `.env.example` with safe defaults so any reviewer can boot the full stack with `docker compose up`.
2. **Prefect Pipelines (`src/pipelines/`):**
   - Separate independent flows:
     - `ingest_official_sources_flow` (Catastro, ISTAC, INE, OSM — scheduled monthly/semiannually)
     - `ingest_listings_flow` (Idealista API / ethical web / sample — scheduled weekly)
     - `transform_l0_to_l2_flow` (cleaning, deduplication, PostGIS spatial features, data quality checks)
     - `monitor_market_flow` (Model E drift + market snapshots)
     - `train_valuation_flow` (L3 snapshot + MLflow benchmark + Champion/Challenger check — decoupled from ingestion)
3. **FastAPI Service (`src/api/`):**
   - Typed Pydantic request/response schemas + automatic OpenAPI/Swagger docs.
   - Core endpoints:
     - `GET /health` (DB + PostGIS + active model status)
     - `POST /v1/valuate` (returns valuation, interval, uncertainty, SHAP top factors, `model_version`, `dataset_version`, `prediction_date`)
     - `POST /v1/comparables` (returns top-K spatial + feature comparables)
     - `GET /v1/market/trends` (zone trends separating asking vs. Notariado closing prices)
     - `GET /v1/opportunities` (flagged discrepancies with explicit quality caveats)
4. **Streamlit Dashboard & Reporting Engine (`src/dashboard/`, `src/reporting/`):**
   - Interactive Gran Canaria map (`Folium` / `Plotly`) with municipality/postal-code heatmaps, VV density overlays, and clickable comparable properties.
   - Valuation simulator view + **Exportable Professional Valuation Report (PDF)** containing property summary, estimated range, SHAP drivers, comparable map/table, local trend chart, and model traceability footer.
5. **Testing, Linting & GitHub CI (`.github/workflows/ci.yml`):**
   - `ruff check .` & `ruff format --check .`
   - `pytest` executing unit + integration tests against `SampleConnector` (zero secret/network dependency).

## Verification Checklist Before Marking a Milestone Done

1. `docker compose config` validates cleanly.
2. `ruff check .` passes with zero errors.
3. `pytest` passes offline with `SampleConnector`.
4. `README.md` accurately reflects current commands, architecture diagram, and measured benchmark metrics.
