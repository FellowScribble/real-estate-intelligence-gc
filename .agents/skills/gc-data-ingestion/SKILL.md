---
name: gc-data-ingestion
description: >-
  Use this skill when building, modifying, testing, or running data ingestion
  connectors for Gran Canaria real estate data (Catastro INSPIRE, ISTAC, INE,
  Notariado, OpenStreetMap, Idealista API, ethical secondary web connectors, or
  sample connectors) and storing raw snapshots in layer L0.
---

# Gran Canaria Multi-Source Data Ingestion

Use this workflow to ingest heterogeneous real estate and territorial data for **Gran Canaria** into layer **L0 (Raw)** using a clean, pluggable **Adapter / Connector** architecture.

## Core Design Pattern

Every listings source must implement a common interface (`BaseListingsConnector`) and output raw immutable payloads with ingestion metadata (`source_name`, `observed_at`, `batch_id`, `raw_payload`).

1. **Listings Connectors (Individual Properties):**
   - `IdealistaAPIConnector`: Official OAuth2 (`client_credentials`) client against `https://api.idealista.com/3.5/es/search`. Respect monthly quota strictly; load credentials only from `.env`.
   - `SecondaryWebConnector`: Ethical HTTP extractor for local/secondary real estate websites whose `robots.txt` and Terms of Use permit automated access.
   - `SampleConnector`: Deterministic offline dataset in `data/sample/` so `pytest`, CI, and local demos run cleanly with zero external credentials.
2. **Official Territorial & Market Connectors (100% Open Data):**
   - `CatastroINSPIREConnector`: Downloads official ATOM/GML building (`BU`) and parcel (`CP`) feeds for the 21 municipalities of Gran Canaria.
   - `ISTACConnector`: Consumes `datos.canarias.es` APIs/CKAN resources (Valor Tasado, IPV, and Registro General de Viviendas Vacacionales with coordinates).
   - `INERentaConnector`: Ingests Atlas de Distribución de Renta de los Hogares by census tract (*sección censal*).
   - `NotariadoConnector`: Ingests official closing prices (`€/m²`, sales volume, mean area) by postal code from `penotariado.com`.
   - `OSMGeoConnector`: Fetches beaches, coastline, bus stops (Guaguas/Global), schools, hospitals, supermarkets, and parks for Gran Canaria via Overpass/Geofabrik.

Consult [gran-canaria-sources.md](./references/gran-canaria-sources.md) for exact municipality INE codes, endpoints, refresh cadences, and canonical `L1` field mappings.

## Mandatory Ethical, Legal & Privacy Checklist

Before adding or modifying any web connector:
1. Verify `robots.txt` and Terms of Use for the target domain; abort and discard the source if automated extraction is prohibited.
2. Never bypass CAPTCHAs, anti-bot walls, or authenticated/private endpoints.
3. Enforce polite rate limiting (3–5 s delay between requests), honest `User-Agent`, exponential backoff on 429/5xx, and local caching in `L0`.
4. Strip all personal data (owner/agent names, phone numbers, emails, personal photos) before writing to `L0`/`L1`.
5. Confirm `data/raw/` and `.env` remain excluded in `.gitignore`.

## Implementation & Validation Steps

1. Define/update the Pydantic schema contract for raw metadata and canonical `L1` listings.
2. Write immutable dated snapshots to `data/raw/<source>/dt=YYYY-MM-DD/` and/or PostgreSQL `l0_*` tables (never overwrite historical batches).
3. Add unit tests in `tests/ingestion/` using recorded fixtures/mocks (no live network dependency in CI).
4. Validate with:
   - `pytest tests/ingestion/`
   - `ruff check src/ingestion tests/ingestion`
   - Dry-run check verifying row counts, null rates, and Gran Canaria bounding-box coordinates (`lat` in `[27.70, 28.20]`, `lon` in `[-15.86, -15.35]`).
