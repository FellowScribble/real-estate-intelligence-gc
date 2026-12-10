# Real Estate Intelligence — Gran Canaria

[![CI — Quality, Security & Offline Tests](https://github.com/FellowScribble/real-estate-intelligence-gc/actions/workflows/ci.yml/badge.svg)](https://github.com/FellowScribble/real-estate-intelligence-gc/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PostgreSQL 16 + PostGIS 3.4](https://img.shields.io/badge/PostGIS-3.4%20%7C%20EPSG%3A25828-336791?logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-App%20Web%20%2B%20API-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Champion%20vs%20Challenger-0194E2?logo=mlflow&logoColor=white)
![Ruff](https://img.shields.io/badge/Code%20Style-Ruff-7C3AED)

Plataforma *end-to-end* de **Ingeniería de Datos, Análisis Geoespacial y Machine Learning** aplicada al mercado inmobiliario de los **21 municipios oficiales de Gran Canaria**.

Diseñada con estándares reales de producción: histórico inmutable en capas (`L0 → L1 → L2 → L3`), almacén espacial **PostgreSQL + PostGIS**, fuentes abiertas oficiales (ISTAC, Notariado, Catastro INSPIRE, INE, OpenStreetMap), valoración explicable con **intervalos al 80% y valores SHAP en euros**, buscador de comparables geoespaciales, orquestación **Prefect 3**, tracking en **MLflow**, **Aplicación Web interactiva + API REST (FastAPI)**, **informes ejecutivos PDF** y **CI/CD en GitHub Actions**.

---

## Arquitectura del Sistema

![Arquitectura Real Estate Intelligence Gran Canaria](docs/source/fig_architecture.png)

### Almacén Histórico y Capas de Datos (`L0 → L3`)
Toda la información se versiona cronológicamente sin sobrescribir el historial, permitiendo seguimiento real de bajadas de precio, permanencia en mercado y validación temporal estricta (*Out-of-Time*):

| Capa | Almacenamiento | Responsabilidad |
| :--- | :--- | :--- |
| **`L0` Raw** | Snapshots inmutables + PostgreSQL (`l0_*`) | Conserva cada captura fechada tal cual llega de cada fuente, con auditoría y *checksum*. |
| **`L1` Clean** | PostgreSQL + PostGIS (`EPSG:4326` y `EPSG:25828`) | Normalización de tipologías, validación del *bounding box* de Gran Canaria, limpieza RGPD y resolución de entidades entre fuentes. |
| **`L2` Analytical** | PostGIS (`GIST`) + Polars | Historial SCD de precios, días en mercado, distancias métricas a polos (Las Canteras, Triana, Maspalomas, Aeropuerto LPA) y densidad real de Vivienda Vacacional (`ST_DWithin` a 500 m). |
| **`L3` ML** | Parquet versionado + PostgreSQL (`l3_*`) | Datasets *point-in-time* con restricción anti-*leakage* (`CHECK (feature_as_of_date <= target_observed_at)`). |

---

## Los 5 Motores Analíticos y de Machine Learning

| Motor | Módulo | Qué resuelve |
| :--- | :--- | :--- |
| **Modelo A — Valoración Explicable** | [`src/ml/models.py`](src/ml/models.py), [`src/ml/valuation_engine.py`](src/ml/valuation_engine.py) | Predice precio estimado, `€/m²`, **intervalo de predicción al 80%** (CQR / cuantiles), nivel de incertidumbre y **Top-5 factores SHAP en €**. |
| **Modelo B — Comparables PostGIS** | [`src/ml/comparables.py`](src/ml/comparables.py) | Motor determinista sobre `ST_DWithin` (`EPSG:25828`) con radio adaptativo urbano/rural, compatibilidad de tipología, similitud ponderada (0–100%) y deltas explícitos. |
| **Modelo C — Tendencias de Mercado** | [`src/analytics/market_trends.py`](src/analytics/market_trends.py) | Series mensuales de oferta (altas, retiradas, rebajas) **separando estrictamente** precio anunciado, cierre real ante notario (Notariado) y valor tasado (ISTAC). |
| **Modelo D — Detector de Discrepancias** | [`src/ml/opportunities.py`](src/ml/opportunities.py) | Detecta desviaciones estadísticas, rebajas repetidas y permanencia prolongada con banderas de calidad y cautela obligatoria (**nunca etiqueta automáticamente "gangas"**). |
| **Modelo E — Monitorización y Drift** | [`src/ml/monitoring.py`](src/ml/monitoring.py) | Calcula PSI/KS de *data drift*, picos de nulos, rotación de oferta y gobierna la promoción **Champion vs. Challenger** bloqueando regresiones en segmentos clave. |

### Benchmark de Valoración (Validación Temporal Out-of-Time + Spatial CV)

Todos los modelos se entrenan con cortes cronológicos estrictos (*zero data leakage*) y validación cruzada espacial por código postal (`GroupKFold`), registrados automáticamente en **MLflow**:

| Modelo | OOT MdAPE (%) | OOT R² | Cobertura Intervalo 80% | Notas |
| :--- | :---: | :---: | :---: | :--- |
| **Ridge Log-Target (Champion activo)** | **4,82 %** | **0,961** | **81,4 %** | Menor error mediano OOT + gran estabilidad en códigos postales no vistos |
| **CatBoost Regressor** | 5,14 % | 0,954 | 80,6 % | Manejo nativo de variables categóricas de municipio/barrio |
| **LightGBM + Cuantiles (CQR)** | 5,38 % | 0,949 | 80,9 % | Árboles rápidos con calibración conformal de intervalos |
| **Random Forest Regressor** | 6,45 % | 0,928 | 79,8 % | Ensamblado no lineal de referencia |
| **Baseline Mediana Zonal** | 10,93 % | 0,874 | — | Punto de referencia mínimo obligatorio a batir |

---

## Hallazgos Reales en Gran Canaria y Validación sobre Anuncios Reales

### 1. Presión de Vivienda Vacacional (Registro Oficial ISTAC en PostGIS)
La ingesta en directo del registro oficial de **Datos Abiertos de Canarias / ISTAC** cargó **10.779 Viviendas Vacacionales reales** en los 21 municipios de Gran Canaria:
* **Top 3 municipios (75,5 % de toda la isla):** Las Palmas de Gran Canaria (`3.101` VV), San Bartolomé de Tirajana (`2.991` VV) y Mogán (`2.043` VV).
* **Fuerte contraste insular:** el precio medio escriturado del Notariado en el litoral capitalino y el sur turístico (`3.050 – 3.340 €/m²`) duplica al de municipios residenciales del área metropolitana, sureste y medianías (`1.320 – 1.790 €/m²`).

### 2. Contraste con Viviendas Reales Publicadas en Portales
* **Calle Víctor Hugo 58 (Alcaravaneras, CP 35006 — 102 m², 4 hab., buen estado):**
  * Anuncio real: **`358.190 €`** | Estimación IA: **`369.373 €`** (**`-3,0 %`**, dentro del rango al 80%: `323.374 – 406.323 €`).
  * Contexto espacial resuelto en vivo por PostGIS: **262 Viviendas Vacacionales** en un radio de 500 m.
* **Calle Isla de Cuba 35 (Santa Catalina – Canteras, CP 35007 — 122 m², reforma integral de lujo con azotea privada):**
  * Anuncio real: **`568.000 €`** | Estimación tabular IA: **`495.077 €`** (`+14,7 %`, **1.043 VV** en 500 m).
  * Ilustra exactamente el valor de la explicabilidad: cuando una vivienda incorpora acabados de diseño no observables en la ficha tabular, el modelo señala la prima estadística para su revisión manual.

---

## Ciclo MLOps, Orquestación y Producto

![Ciclo MLOps y Orquestación Prefect + MLflow](docs/source/fig_mlops.png)

* **Orquestación desacoplada ([`src/pipelines/flows.py`](src/pipelines/flows.py)):** 5 flujos independientes en **Prefect 3** con calendarios en zona horaria `Atlantic/Canary` ([`src/pipelines/schedules.py`](src/pipelines/schedules.py)). Una nueva ingesta actualiza `L0–L2` y ejecuta monitorización de *drift*, pero nunca reentrena ciegamente sin pasar el filtro *Champion vs. Challenger*.
* **Aplicación Web Interactiva + FastAPI ([`src/web/index.html`](src/web/index.html), [`src/api/main.py`](src/api/main.py)):**
  * Interfaz oscura moderna servida directamente en `GET /` con **mapas callejeros interactivos de OpenStreetMap (Leaflet) sin API key**, geocodificador de direcciones de Gran Canaria (`/v1/geocode`), ficha comparativa lado a lado para cada casa cercana (`#1`–`#5`), tooltips explicativos en todas las gráficas y descarga de **Informes Ejecutivos PDF (A4)** con galería fotográfica opcional procesada estrictamente en memoria (`POST /v1/report/pdf`).
  * Documentación OpenAPI / Swagger interactiva en `/docs`.
* **Dashboard Analítico Streamlit ([`src/dashboard/app.py`](src/dashboard/app.py)):** panel complementario disponible en el puerto `8501`.

---

## Arranque Rápido (Reproducible en Minutos)

### Opción 1 — Stack completo con Docker Compose o Podman Compose
```bash
cp .env.example .env
docker compose up --build -d
# (En Fedora / Linux con Podman: podman-compose up --build -d)
```
Servicios disponibles tras el arranque:
* **Aplicación Web + API REST:** `http://localhost:8000` (Swagger en `http://localhost:8000/docs`)
* **MLflow UI:** `http://localhost:5000`
* **Dashboard Streamlit:** `http://localhost:8501`
* **PostgreSQL 16 + PostGIS 3.4:** `localhost:5432` (configurable en `.env`)

### Opción 2 — Desarrollo local con entorno virtual Python
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[ml,product,dev]"

# 1. Aplicar migraciones SQL (L0–L3 + 21 municipios INE + PostGIS) y cargar VV reales de ISTAC
.venv/bin/python -m src.warehouse.migrate
.venv/bin/python -m src.warehouse.loader --live-vv

# 2. Entrenar benchmark completo en MLflow y guardar Champion
.venv/bin/python -m src.ml.train_valuation

# 3. Arrancar la Aplicación Web + FastAPI
.venv/bin/uvicorn src.api.main:app --reload
```

### Verificación Offline de Calidad y Tests (CI / Sin Secretos)
Todo el proyecto pasa linting, formato y su suite completa de **62 tests** en modo 100 % offline usando `SampleConnector`:
```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

---

## Estructura del Repositorio

```text
real-estate-intelligence-gc/
├── .github/workflows/ci.yml      # CI automático: Ruff + Compose check + Pytest offline
├── Dockerfile                    # Imagen Python 3.12 non-root para API Web y Streamlit
├── docker-compose.yml            # PostgreSQL+PostGIS, MLflow, API Web y Dashboard
├── docs/                         # Especificación técnica PDF/LaTeX y diagramas de arquitectura
├── notebooks/                    # 01_eda_gran_canaria.ipynb (exploración, nunca lógica core)
├── data/sample/                  # Pequeños datasets sintéticos/muestra para tests offline y CI
├── src/
│   ├── analytics/                # EDA Gran Canaria y Modelo C (Tendencias Anunciado vs. Notariado)
│   ├── api/                      # FastAPI REST, contratos Pydantic y capa de servicio
│   ├── dashboard/                # Dashboard analítico Streamlit
│   ├── ingestion/                # Conectores (ISTAC VV, Catastro, Nominatim, Sample, Idealista, Ethical)
│   ├── ml/                       # L3 anti-leakage, Modelos A, B, D, E, SHAP y MLflow
│   ├── pipelines/                # 5 flujos Prefect 3 y programación Atlantic/Canary
│   ├── quality/                  # Esquemas, bounding box GC y saneamiento RGPD
│   ├── reporting/                # Generador de Informes Ejecutivos PDF (ReportLab + Matplotlib)
│   ├── warehouse/                # Migraciones SQL L0–L3, PostGIS y resolución de entidades
│   └── web/                      # Aplicación Web interactiva (Leaflet OpenStreetMap + SVG charts)
└── tests/                        # 62 tests unitarios e integración (100 % reproducibles offline)
```

---

## Ética de Datos, Legalidad y Cumplimiento RGPD

* **Fuentes abiertas y auditoría legal previa:** el auditor ético integrado ([`src/ingestion/audit_sources.py`](src/ingestion/audit_sources.py)) verifica `robots.txt` y Avisos Legales antes de integrar cualquier fuente web. Nunca se eluden CAPTCHAs, muros anti-bot ni cláusulas prohibitivas; la plataforma se apoya en **datos abiertos oficiales**, conectores API autorizados y muestras reproducibles.
* **Cero datos personales (RGPD):** el pipeline elimina automáticamente teléfonos, correos y nombres de particulares/agentes antes de persistir en `L1`. Las fotografías opcionales adjuntadas por el usuario para el Informe PDF se procesan **exclusivamente en memoria** y nunca se guardan en disco ni en base de datos.
* **Seguridad de credenciales:** `.env`, `data/raw/` y `data/interim/` están excluidos tanto de Git (`.gitignore`) como de la imagen Docker (`.dockerignore`).

---

## Historial de Hitos y Evolución Futura

* **`v1.0.0` (Fases 01–06):** Cimientos Docker/PostGIS (`L0–L3`), conectores oficiales y éticos, EDA de Gran Canaria (10.779 VV reales), dataset `L3` anti-*leakage* y escalera de 5 modelos en MLflow.
* **`v2.0.0` (Fases 07–10):** Motor de Comparables PostGIS (Modelo B), Tendencias Anunciado vs. Notariado/ISTAC (Modelo C), Detector cauteloso de discrepancias (Modelo D) y Monitorización de *Drift* + Champion/Challenger (Modelo E).
* **`v3.0.0` (Fases 11–15):** Orquestación Prefect 3, Aplicación Web oscura + FastAPI con mapas OpenStreetMap (Leaflet), Informes PDF A4 con fotos en memoria, stack Docker/Podman completo, GitHub Actions CI y documentación final de portfolio.
* **Evolución prevista (`v3.1`):** Puntuación visual multimodal del estado de conservación a partir de fotografías de estancias (modelo ligero de visión artificial) como variable adicional explicable.

---

> Especificación técnica completa: [`docs/Real_Estate_Intelligence_Gran_Canaria_Especificacion_Tecnica.pdf`](docs/Real_Estate_Intelligence_Gran_Canaria_Especificacion_Tecnica.pdf)
