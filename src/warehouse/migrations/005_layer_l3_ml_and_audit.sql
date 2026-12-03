-- =============================================================================
-- 005_layer_l3_ml_and_audit.sql
-- Capa L3 (ML Dataset point-in-time sin data leakage) y auditoría trazable de
-- predicciones servidas por los motores analíticos.
-- =============================================================================

CREATE TABLE IF NOT EXISTS l3_ml_snapshots (
    dataset_version TEXT PRIMARY KEY,
    feature_as_of_date DATE NOT NULL,
    schema_hash TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    parquet_path TEXT NOT NULL,
    split_strategy TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Registro relacional point-in-time con restricción estricta anti-data leakage
CREATE TABLE IF NOT EXISTS l3_training_rows (
    snapshot_row_id BIGSERIAL PRIMARY KEY,
    dataset_version TEXT NOT NULL REFERENCES l3_ml_snapshots (dataset_version),
    property_entity_id UUID NOT NULL REFERENCES l1_properties (property_entity_id),
    feature_as_of_date TIMESTAMPTZ NOT NULL,
    target_observed_at TIMESTAMPTZ NOT NULL,
    split_partition TEXT NOT NULL CHECK (split_partition IN ('train', 'val', 'test_oot')),
    spatial_fold SMALLINT CHECK (spatial_fold >= 0),
    target_price_eur DOUBLE PRECISION NOT NULL CHECK (target_price_eur > 0),
    features_json JSONB NOT NULL,
    CONSTRAINT chk_no_future_leakage CHECK (feature_as_of_date <= target_observed_at)
);

CREATE INDEX IF NOT EXISTS idx_l3_training_version_split
    ON l3_training_rows (dataset_version, split_partition);

-- Trazabilidad total de cada valoración servida por API, Dashboard o PDF
CREATE TABLE IF NOT EXISTS ml_prediction_audit (
    prediction_id UUID PRIMARY KEY,
    property_entity_id UUID REFERENCES l1_properties (property_entity_id),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dataset_version TEXT NOT NULL REFERENCES l3_ml_snapshots (dataset_version),
    prediction_date TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    predicted_price_eur DOUBLE PRECISION NOT NULL CHECK (predicted_price_eur > 0),
    predicted_price_per_m2 DOUBLE PRECISION NOT NULL CHECK (predicted_price_per_m2 > 0),
    prediction_interval_low DOUBLE PRECISION NOT NULL CHECK (prediction_interval_low > 0),
    prediction_interval_high DOUBLE PRECISION NOT NULL CHECK (
        prediction_interval_high >= prediction_interval_low
    ),
    uncertainty_score DOUBLE PRECISION NOT NULL CHECK (uncertainty_score >= 0),
    asking_price_eur DOUBLE PRECISION CHECK (asking_price_eur > 0),
    asking_vs_predicted_pct DOUBLE PRECISION,
    top_shap_factors JSONB NOT NULL DEFAULT '[]'::jsonb,
    comparable_ids JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_ml_pred_audit_model_date
    ON ml_prediction_audit (model_name, model_version, prediction_date DESC);
