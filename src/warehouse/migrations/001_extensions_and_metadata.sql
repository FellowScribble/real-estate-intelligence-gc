-- =============================================================================
-- 001_extensions_and_metadata.sql
-- Habilita PostGIS, control de migraciones y tabla maestra de los 21 municipios
-- oficiales de Gran Canaria (provincia 35).
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS schema_migrations (
    filename TEXT PRIMARY KEY,
    checksum_sha256 TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS l1_municipalities_gc (
    municipality_ine CHAR(5) PRIMARY KEY,
    municipality_name TEXT NOT NULL UNIQUE,
    zone_segment TEXT NOT NULL,
    typical_area TEXT NOT NULL
);

INSERT INTO l1_municipalities_gc (municipality_ine, municipality_name, zone_segment, typical_area)
VALUES
    ('35001', 'Agaete', 'Norte / Noroeste', 'Noroeste / Costa'),
    ('35002', 'Agüimes', 'Sureste', 'Sureste'),
    ('35005', 'Artenara', 'Medianías', 'Cumbre / Medianías'),
    ('35006', 'Arucas', 'Área Metropolitana', 'Norte / Área Metropolitana'),
    ('35008', 'Firgas', 'Medianías', 'Norte / Medianías'),
    ('35009', 'Gáldar', 'Norte / Noroeste', 'Noroeste'),
    ('35011', 'Ingenio', 'Sureste', 'Sureste'),
    ('35012', 'Mogán', 'Sur Turístico', 'Suroeste / Turístico'),
    ('35013', 'Moya', 'Medianías', 'Norte / Medianías'),
    ('35016', 'Las Palmas de Gran Canaria', 'Las Palmas', 'Capital / Urbano'),
    ('35019', 'San Bartolomé de Tirajana', 'Sur Turístico', 'Sur / Turístico (Maspalomas)'),
    ('35020', 'La Aldea de San Nicolás', 'Oeste', 'Oeste'),
    ('35021', 'Santa Brígida', 'Área Metropolitana', 'Centro / Residencial'),
    ('35022', 'Santa Lucía de Tirajana', 'Sureste', 'Sureste / Vecindario'),
    ('35023', 'Santa María de Guía', 'Norte / Noroeste', 'Noroeste'),
    ('35025', 'Tejeda', 'Medianías', 'Cumbre'),
    ('35026', 'Telde', 'Área Metropolitana', 'Este / Área Metropolitana'),
    ('35027', 'Teror', 'Medianías', 'Norte / Medianías'),
    ('35031', 'Valleseco', 'Medianías', 'Medianías'),
    ('35032', 'Valsequillo de Gran Canaria', 'Medianías', 'Medianías'),
    ('35033', 'Vega de San Mateo', 'Medianías', 'Medianías')
ON CONFLICT (municipality_ine) DO NOTHING;
