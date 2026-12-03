---
name: ml-valuation-lifecycle
description: >-
  Use this skill when training, benchmarking, evaluating, explaining, or
  monitoring any of the 5 analytical/ML engines (Property Valuation, Comparable
  Finder, Market Trends, Opportunity Detector, Market Monitor) with CatBoost,
  LightGBM, Scikit-learn, PostGIS, SHAP, and MLflow.
---

# Machine Learning & Analytical Engines Lifecycle

Follow this runbook to develop, validate, and track all **5 core engines** with strict reproducibility and business explainability.

## The 5 Engines & Technical Standards

### 1. Model A — Property Valuation Model (Highest Priority)
- **Benchmark ladder (always log all in MLflow):**
  1. Baseline: median `€/m²` by `(municipality, neighborhood, property_type)` × `surface_m2`.
  2. Linear / Ridge Regression (regularized baseline with log-target option).
  3. Random Forest.
  4. **CatBoost** (primary candidate, native categorical handling).
  5. **LightGBM** (challenger comparison).
- **Validation protocol (strict):**
  - **Temporal split (*out-of-time*):** train on earlier observations, evaluate on the most recent unseen period.
  - **Spatial CV (*GroupKFold* by postal code / neighborhood):** test geographic generalization across Gran Canaria (capital urbano vs. sur turístico vs. medianías).
- **Required outputs per valuation:**
  - `predicted_price_eur`, `predicted_price_per_m2`
  - `prediction_interval_low` / `prediction_interval_high` (Quantile Regression `alpha=0.1/0.9` or Conformal Prediction)
  - `uncertainty_score` / expected error band
  - `asking_vs_predicted_pct` (when an asking price exists)
  - Top `SHAP` feature contributions (local explainability)
  - `model_version`, `dataset_version`, `evaluated_at`

### 2. Model B — Comparable Property Engine (High Priority)
- Hybrid spatial + attribute similarity engine (not generative AI):
  1. Filter candidate comparables in PostGIS within adaptive radius (`ST_DWithin`, e.g., 500 m urban / 2 km rural), same `operation` and compatible `property_type`, recent observation window.
  2. Compute weighted distance on normalized features: geographic distance, `surface_m2`, `rooms`, `condition`, `year_built`, and `observed_at` recency.
  3. Return top-K ranked comparables with explicit similarity scores and deltas (`Δm²`, `Δdist`, `Δ€/m²`) to justify Model A's estimate.

### 3. Model C — Market Trend Engine
- Compute time series by municipality, postal code, and neighborhood: median `€/m²`, active supply count, new vs. withdrawn listings, price-cut share, and seasonality (when historical depth allows).
- **Mandatory separation:** Always display **asking price** indices separately from **Notariado real closing prices** and **ISTAC appraised values**.

### 4. Model D — Opportunity Detection
- Flag statistical discrepancies: large negative or positive residual vs. Model A + comparables, consecutive price drops, prolonged `days_on_market`, or sudden local supply shifts.
- **Mandatory caveat:** Never auto-label a listing as a "bargain" (*ganga*). Attach confidence & data-quality flags (e.g., low comparable count, missing condition, possible renovation need, or tourist-regulation edge case).

### 5. Model E — Market Monitoring & Drift (Decoupled from Retraining)
- Track on every ingestion batch: feature distribution drift (PSI / KS test), missingness spikes, new/removed listing rates, and realized `MAPE`/`MdAPE` on fresh observations.
- **Champion vs. Challenger policy:** Trigger retraining only via scheduled cadence or drift threshold; promote a new MLflow model version only if it beats the current Champion on out-of-time `MdAPE`, `MAPE`, and interval coverage without regression on core zones.

## Metrics & MLflow Tracking

Log on every experiment run:
- Metrics: `MdAPE` (median absolute percentage error), `MAPE`, `MAE (€)`, `MAE (€/m²)`, `RMSE`, `R²`, interval coverage (`80%` target), plus **segmented metrics** (`Las Palmas`, `Sur Turístico`, `Área Metropolitana`, `Medianías`).
- Artifacts: residual plots, SHAP summary, feature schema, `dataset_version`, git commit hash, and exact conda/pyproject lock info.

## Verification

1. Run anti-leakage unit tests (`pytest tests/ml/test_leakage.py`).
2. Confirm the winning model beats the zone-median baseline across all major Gran Canaria segments before registering it in MLflow.
