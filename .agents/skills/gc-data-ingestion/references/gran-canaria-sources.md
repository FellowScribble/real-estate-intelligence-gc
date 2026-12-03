# Gran Canaria Data Sources Reference

## 1. The 21 Municipalities of Gran Canaria (Province `35`)

| Código INE | Municipio | Zona típica |
| :--- | :--- | :--- |
| `35001` | Agaete | Noroeste / Costa |
| `35002` | Agüimes | Sureste |
| `35005` | Artenara | Cumbre / Medianías |
| `35006` | Arucas | Norte / Área Metropolitana |
| `35008` | Firgas | Norte / Medianías |
| `35009` | Gáldar | Noroeste |
| `35011` | Ingenio | Sureste |
| `35012` | Mogán | Suroeste / Turístico |
| `35013` | Moya | Norte / Medianías |
| `35016` | Las Palmas de Gran Canaria | Capital / Urbano |
| `35019` | San Bartolomé de Tirajana | Sur / Turístico (Maspalomas) |
| `35020` | La Aldea de San Nicolás | Oeste |
| `35021` | Santa Brígida | Centro / Residencial |
| `35022` | Santa Lucía de Tirajana | Sureste / Vecindario |
| `35023` | Santa María de Guía | Noroeste |
| `35025` | Tejeda | Cumbre |
| `35026` | Telde | Este / Área Metropolitana |
| `35027` | Teror | Norte / Medianías |
| `35031` | Valleseco | Medianías |
| `35032` | Valsequillo de Gran Canaria | Medianías |
| `35033` | Vega de San Mateo | Medianías |

**Bounding Box Gran Canaria (EPSG:4326):**
- Latitude: `27.72` to `28.19`
- Longitude: `-15.85` to `-15.35`
- Recommended projected CRS for metric distance/buffer calculations in PostGIS: **EPSG:25828** (ETRS89 / UTM zone 28N, standard for Canary Islands).

## 2. Official Sources & Refresh Cadences

| Source | Access Method | Cadence | Key Features |
| :--- | :--- | :--- | :--- |
| **Catastro INSPIRE** | ATOM feeds (`BU`, `CP`, `AD`) per INE code | Semestral | Building polygons, `year_built`, built area, dwelling count, land use |
| **ISTAC — Viviendas Vacacionales** | `datos.canarias.es` CKAN CSV/JSON | Mensual | Registered VV coordinates, bed capacity (`plazas`), municipality |
| **ISTAC — Valor Tasado / IPV** | ISTAC REST/SDMX API | Trimestral | Appraised `€/m²`, quarterly housing price index |
| **Portal Estadístico del Notariado** | `penotariado.com/inmobiliario` | Trimestral | Real **closing** `€/m²`, sales count, mean surface by postal code |
| **INE Atlas de Renta** | Official INE CSV + Census Tract GeoJSON/SHP | Anual | Mean net income per person and household by *sección censal* |
| **OpenStreetMap / IDECanarias** | Overpass API / Geofabrik Canary Islands | Trimestral | Distances to beaches/coastline, Guaguas/Global stops, POIs, elevation |

## 3. Canonical `L1` Listing Schema Contract

Required normalized fields across all listing connectors (`IdealistaAPIConnector`, `SecondaryWebConnector`, `SampleConnector`):
- `listing_uid` (str): deterministic hash of `(source_name, source_listing_id)`
- `source_name` (str): origin identifier
- `observed_at` (datetime UTC): observation timestamp
- `operation` (enum): `sale` | `rent`
- `property_type` (enum): `flat` | `penthouse` | `duplex` | `house` | `chalet` | `studio` | `other`
- `price_eur` (float > 0)
- `surface_m2` (float > 0)
- `rooms` (int >= 0, nullable)
- `bathrooms` (int >= 0, nullable)
- `floor` (int, nullable)
- `has_elevator` (bool, nullable)
- `condition` (enum, nullable): `new` | `good` | `needs_renovation`
- `year_built` (int, nullable; enriched from Catastro when missing)
- `municipality_ine` (str, 5 digits in Gran Canaria list)
- `postal_code` (str, nullable)
- `neighborhood` (str, nullable)
- `latitude` / `longitude` (float, validated inside Gran Canaria bbox)
- `has_terrace`, `has_garage`, `has_pool`, `has_sea_view` (bool, nullable)
