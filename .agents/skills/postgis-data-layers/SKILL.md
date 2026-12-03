---
name: postgis-data-layers
description: >-
  Use this skill when designing or modifying PostgreSQL + PostGIS schemas, SQL
  migrations, spatial indexes, Polars/Pandas transformations across layers L0
  to L3, cross-source entity resolution/deduplication, or geospatial feature
  engineering for Gran Canaria.
---

# PostgreSQL + PostGIS Data Layers (`L0 -> L3`)

Use this workflow to build and maintain the historical, traceable data warehouse in **PostgreSQL + PostGIS** using **Polars** (primary) and **GeoPandas/Shapely** (spatial transforms).

## 4-Layer Architecture

1. **`L0` — Raw (`l0_*` tables / parquet snapshots):**
   - Store unmodified source records with `batch_id`, `source_name`, `observed_at`, and `raw_json` (or immutable file path).
   - Never update or delete historical observations.
2. **`L1` — Clean (`l1_listings_observations`, `l1_properties`, `l1_catastro_buildings`, `l1_vv_registry`, `l1_ine_income`, `l1_notariado_cp`):**
   - Normalize units, enums, currency, coordinates (`geom` in `EPSG:4326` + projected `geom_utm` in `EPSG:25828` for exact meters), and municipality codes.
   - Run **Cross-Source Entity Resolution (Deduplication)** to assign a canonical `property_entity_id` across multiple listing sources (e.g., Idealista API + secondary web source) using spatial proximity (`ST_DWithin` in meters) + surface tolerance + rooms + property type.
   - Maintain temporal price history (SCD Type 2 / observation timeline) to compute `first_seen_at`, `last_seen_at`, `days_on_market`, `price_drop_count`, and `is_active`.
3. **`L2` — Analytical (`l2_property_features`, `l2_zone_metrics`):**
   - Compute `price_per_m2`, rolling neighborhood/postal-code stats, supply density, listing age, and asking-vs-closing spread against Notariado postal-code benchmarks.
   - Compute Gran Canaria **PostGIS spatial features** (using `EPSG:25828` with `GIST` indexes):
     - Distance to nearest beach and coastline (`ST_Distance`).
     - Distance to key urban/tourist hubs (Las Canteras, Triana, Maspalomas, Airport LPA).
     - Count/density of registered **Viviendas Vacacionales (VV)** within 250 m and 500 m (`ST_DWithin`).
     - Nearest Catastro building match (`year_built`, building density) and INE census-tract net income (`ST_Within`).
     - Nearby OSM POIs (bus stops, supermarkets, schools, hospitals, parks).
4. **`L3` — ML Dataset (`l3_training_snapshots` + versioned Parquet exports):**
   - Materialize strictly **point-in-time** feature sets (`feature_as_of_date`) so no future listing prices, future zone averages, or future price drops leak into training rows.
   - Tag every dataset build with a deterministic `dataset_version` (date + schema hash + git SHA).

## Data Quality Engine Checks (Mandatory on Every Pipeline Run)

Validate with Pytest/Pandera before promoting `L0 -> L1 -> L2 -> L3`:
- No out-of-island coordinates (Gran Canaria bounding box check).
- Plausible ranges (`price_eur` > 15,000 for sales; `surface_m2` between 15 and 2,000; `price_per_m2` outlier flagging without silent dropping).
- Zero personal data columns (no phone/email regex leaks).
- Anti-leakage assertion: `feature_as_of_date <= target_observed_at` on every `L3` row.

## Verification

1. Verify `GIST` spatial indexes exist on all geometry columns (`EXPLAIN ANALYZE` on `ST_DWithin` queries).
2. Run `pytest tests/data/` covering cleaning, deduplication, spatial joins, and leakage guards.
