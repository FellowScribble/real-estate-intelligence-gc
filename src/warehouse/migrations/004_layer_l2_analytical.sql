-- =============================================================================
-- 004_layer_l2_analytical.sql
-- Capa L2 (Analytical): variables espaciales PostGIS (metros en EPSG:25828),
-- métricas temporales del inmueble y series de zona separando precio anunciado
-- de cierre real (Notariado) y valor tasado (ISTAC).
-- =============================================================================

CREATE TABLE IF NOT EXISTS l2_property_features (
    property_entity_id UUID NOT NULL REFERENCES l1_properties (property_entity_id),
    as_of_date DATE NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('sale', 'rent')),
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    postal_code VARCHAR(10),
    neighborhood TEXT,
    asking_price_eur DOUBLE PRECISION NOT NULL CHECK (asking_price_eur > 0),
    asking_price_per_m2 DOUBLE PRECISION NOT NULL CHECK (asking_price_per_m2 > 0),
    days_on_market INTEGER NOT NULL DEFAULT 0 CHECK (days_on_market >= 0),
    price_drop_count INTEGER NOT NULL DEFAULT 0 CHECK (price_drop_count >= 0),
    cumulative_price_change_pct DOUBLE PRECISION,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    -- Features espaciales en metros (calculadas sobre EPSG:25828)
    dist_nearest_beach_m DOUBLE PRECISION CHECK (dist_nearest_beach_m >= 0),
    dist_coastline_m DOUBLE PRECISION CHECK (dist_coastline_m >= 0),
    dist_las_canteras_m DOUBLE PRECISION CHECK (dist_las_canteras_m >= 0),
    dist_triana_m DOUBLE PRECISION CHECK (dist_triana_m >= 0),
    dist_maspalomas_m DOUBLE PRECISION CHECK (dist_maspalomas_m >= 0),
    dist_airport_lpa_m DOUBLE PRECISION CHECK (dist_airport_lpa_m >= 0),
    vv_count_250m INTEGER CHECK (vv_count_250m >= 0),
    vv_count_500m INTEGER CHECK (vv_count_500m >= 0),
    bus_stops_500m INTEGER CHECK (bus_stops_500m >= 0),
    supermarkets_500m INTEGER CHECK (supermarkets_500m >= 0),
    schools_1000m INTEGER CHECK (schools_1000m >= 0),
    parks_500m INTEGER CHECK (parks_500m >= 0),

    -- Enriquecimiento territorial oficial
    catastro_year_built SMALLINT,
    ine_net_income_household_eur DOUBLE PRECISION,
    notariado_closing_price_per_m2 DOUBLE PRECISION,
    asking_vs_notariado_spread_pct DOUBLE PRECISION,

    geom_utm GEOMETRY(Point, 25828) NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (property_entity_id, as_of_date, operation)
);

CREATE INDEX IF NOT EXISTS idx_l2_prop_features_geom_utm
    ON l2_property_features USING GIST (geom_utm);

CREATE INDEX IF NOT EXISTS idx_l2_prop_features_zone_date
    ON l2_property_features (municipality_ine, postal_code, as_of_date DESC);

CREATE TABLE IF NOT EXISTS l2_zone_metrics (
    zone_type TEXT NOT NULL CHECK (zone_type IN ('municipality', 'postal_code', 'neighborhood')),
    zone_code TEXT NOT NULL,
    period_date DATE NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('sale', 'rent')),
    active_listings_count INTEGER NOT NULL DEFAULT 0 CHECK (active_listings_count >= 0),
    new_listings_count INTEGER NOT NULL DEFAULT 0 CHECK (new_listings_count >= 0),
    withdrawn_listings_count INTEGER NOT NULL DEFAULT 0 CHECK (withdrawn_listings_count >= 0),

    -- Curvas separadas explícitamente (nunca mezclar oferta con cierre real ni tasación)
    median_asking_price_per_m2 DOUBLE PRECISION,
    p25_asking_price_per_m2 DOUBLE PRECISION,
    p75_asking_price_per_m2 DOUBLE PRECISION,
    price_cut_share DOUBLE PRECISION CHECK (price_cut_share BETWEEN 0 AND 1),
    notariado_closing_price_per_m2 DOUBLE PRECISION,
    istac_appraised_price_per_m2 DOUBLE PRECISION,

    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (zone_type, zone_code, period_date, operation)
);

CREATE INDEX IF NOT EXISTS idx_l2_zone_metrics_period
    ON l2_zone_metrics (zone_type, period_date DESC);
