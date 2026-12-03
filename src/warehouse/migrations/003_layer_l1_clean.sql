-- =============================================================================
-- 003_layer_l1_clean.sql
-- Capa L1 (Clean & Entity Resolution):
--   - Esquema canónico de inmuebles y línea temporal histórica de precios (SCD).
--   - Capas territoriales oficiales de Gran Canaria con geometrías EPSG:4326
--     (almacenamiento) y EPSG:25828 (ETRS89 / UTM 28N en metros) + índices GIST.
-- =============================================================================

-- Entidad física deduplicada entre múltiples fuentes de anuncios
CREATE TABLE IF NOT EXISTS l1_properties (
    property_entity_id UUID PRIMARY KEY,
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    postal_code VARCHAR(10),
    neighborhood TEXT,
    property_type TEXT NOT NULL CHECK (
        property_type IN ('flat', 'penthouse', 'duplex', 'house', 'chalet', 'studio', 'other')
    ),
    surface_m2 DOUBLE PRECISION NOT NULL CHECK (surface_m2 > 0),
    rooms SMALLINT CHECK (rooms >= 0),
    bathrooms SMALLINT CHECK (bathrooms >= 0),
    floor SMALLINT,
    has_elevator BOOLEAN,
    year_built SMALLINT CHECK (year_built BETWEEN 1700 AND 2100),
    geom GEOMETRY(Point, 4326) NOT NULL,
    geom_utm GEOMETRY(Point, 25828) NOT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_l1_properties_geom
    ON l1_properties USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_l1_properties_geom_utm
    ON l1_properties USING GIST (geom_utm);

CREATE INDEX IF NOT EXISTS idx_l1_properties_municipality
    ON l1_properties (municipality_ine, postal_code);

-- Observaciones históricas de cada anuncio (precio anunciado / asking price)
CREATE TABLE IF NOT EXISTS l1_listing_observations (
    observation_id BIGSERIAL PRIMARY KEY,
    listing_uid TEXT NOT NULL,
    property_entity_id UUID REFERENCES l1_properties (property_entity_id),
    batch_id UUID NOT NULL REFERENCES l0_ingestion_batches (batch_id),
    source_name TEXT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('sale', 'rent')),
    property_type TEXT NOT NULL CHECK (
        property_type IN ('flat', 'penthouse', 'duplex', 'house', 'chalet', 'studio', 'other')
    ),
    price_eur DOUBLE PRECISION NOT NULL CHECK (price_eur > 0),
    surface_m2 DOUBLE PRECISION NOT NULL CHECK (surface_m2 > 0),
    rooms SMALLINT CHECK (rooms >= 0),
    bathrooms SMALLINT CHECK (bathrooms >= 0),
    floor SMALLINT,
    has_elevator BOOLEAN,
    condition TEXT CHECK (condition IN ('new', 'good', 'needs_renovation')),
    year_built SMALLINT CHECK (year_built BETWEEN 1700 AND 2100),
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    postal_code VARCHAR(10),
    neighborhood TEXT,
    has_terrace BOOLEAN,
    has_garage BOOLEAN,
    has_pool BOOLEAN,
    has_sea_view BOOLEAN,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    geom GEOMETRY(Point, 4326) NOT NULL,
    geom_utm GEOMETRY(Point, 25828) NOT NULL,
    UNIQUE (listing_uid, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_l1_obs_geom_utm
    ON l1_listing_observations USING GIST (geom_utm);

CREATE INDEX IF NOT EXISTS idx_l1_obs_entity_time
    ON l1_listing_observations (property_entity_id, observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_l1_obs_municipality_time
    ON l1_listing_observations (municipality_ine, operation, observed_at DESC);

-- Edificios del Catastro INSPIRE (BU)
CREATE TABLE IF NOT EXISTS l1_catastro_buildings (
    cadastral_ref TEXT PRIMARY KEY,
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    year_built SMALLINT CHECK (year_built BETWEEN 1500 AND 2100),
    built_area_m2 DOUBLE PRECISION CHECK (built_area_m2 > 0),
    dwelling_count INTEGER CHECK (dwelling_count >= 0),
    current_use TEXT,
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL,
    geom_utm GEOMETRY(MultiPolygon, 25828) NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_l1_catastro_geom_utm
    ON l1_catastro_buildings USING GIST (geom_utm);

-- Registro oficial de Viviendas Vacacionales (ISTAC / Datos Abiertos Canarias)
CREATE TABLE IF NOT EXISTS l1_vv_registry (
    vv_code TEXT PRIMARY KEY,
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    bed_capacity INTEGER CHECK (bed_capacity >= 0),
    property_modality TEXT,
    geom GEOMETRY(Point, 4326) NOT NULL,
    geom_utm GEOMETRY(Point, 25828) NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_l1_vv_geom_utm
    ON l1_vv_registry USING GIST (geom_utm);

-- Atlas de Distribución de Renta de los Hogares (INE por sección censal)
CREATE TABLE IF NOT EXISTS l1_ine_income (
    census_tract_code TEXT NOT NULL,
    reference_year SMALLINT NOT NULL,
    municipality_ine CHAR(5) NOT NULL REFERENCES l1_municipalities_gc (municipality_ine),
    net_income_person_eur DOUBLE PRECISION,
    net_income_household_eur DOUBLE PRECISION,
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL,
    geom_utm GEOMETRY(MultiPolygon, 25828) NOT NULL,
    PRIMARY KEY (census_tract_code, reference_year)
);

CREATE INDEX IF NOT EXISTS idx_l1_ine_income_geom_utm
    ON l1_ine_income USING GIST (geom_utm);

-- Precios REALES de cierre ante notario por código postal (Portal Estadístico del Notariado)
CREATE TABLE IF NOT EXISTS l1_notariado_cp (
    postal_code VARCHAR(10) NOT NULL,
    reference_quarter VARCHAR(10) NOT NULL,
    housing_segment TEXT NOT NULL CHECK (housing_segment IN ('all', 'new', 'second_hand')),
    municipality_ine CHAR(5) REFERENCES l1_municipalities_gc (municipality_ine),
    closing_price_per_m2 DOUBLE PRECISION NOT NULL CHECK (closing_price_per_m2 > 0),
    sales_count INTEGER CHECK (sales_count >= 0),
    mean_surface_m2 DOUBLE PRECISION CHECK (mean_surface_m2 > 0),
    observed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (postal_code, reference_quarter, housing_segment)
);

-- Puntos de interés y costa (OpenStreetMap / IDECanarias)
CREATE TABLE IF NOT EXISTS l1_osm_pois (
    osm_id TEXT NOT NULL,
    poi_category TEXT NOT NULL CHECK (
        poi_category IN (
            'beach', 'coastline', 'bus_stop', 'school', 'hospital', 'supermarket', 'park', 'hub'
        )
    ),
    name TEXT,
    geom GEOMETRY(Geometry, 4326) NOT NULL,
    geom_utm GEOMETRY(Geometry, 25828) NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (osm_id, poi_category)
);

CREATE INDEX IF NOT EXISTS idx_l1_osm_pois_geom_utm
    ON l1_osm_pois USING GIST (geom_utm);

CREATE INDEX IF NOT EXISTS idx_l1_osm_pois_category
    ON l1_osm_pois (poi_category);
