-- =============================================================================
-- 002_layer_l0_raw.sql
-- Capa L0 (Raw): snapshots inmutables y auditoría de lotes de ingesta.
-- Regla: NUNCA sobrescribir ni borrar observaciones históricas en L0.
-- =============================================================================

CREATE TABLE IF NOT EXISTS l0_ingestion_batches (
    batch_id UUID PRIMARY KEY,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('listings', 'official')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    row_count INTEGER NOT NULL DEFAULT 0 CHECK (row_count >= 0),
    raw_snapshot_path TEXT,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_l0_batches_source_started
    ON l0_ingestion_batches (source_name, started_at DESC);

CREATE TABLE IF NOT EXISTS l0_raw_listings (
    raw_id BIGSERIAL PRIMARY KEY,
    batch_id UUID NOT NULL REFERENCES l0_ingestion_batches (batch_id),
    source_name TEXT NOT NULL,
    source_listing_id TEXT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    raw_payload JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_l0_raw_listings_source_observed
    ON l0_raw_listings (source_name, observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_l0_raw_listings_batch
    ON l0_raw_listings (batch_id);

CREATE TABLE IF NOT EXISTS l0_raw_official_snapshots (
    snapshot_id BIGSERIAL PRIMARY KEY,
    batch_id UUID NOT NULL REFERENCES l0_ingestion_batches (batch_id),
    source_name TEXT NOT NULL,
    reference_period TEXT,
    file_path TEXT NOT NULL,
    checksum_sha256 TEXT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_l0_official_source_observed
    ON l0_raw_official_snapshots (source_name, observed_at DESC);
