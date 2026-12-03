# Real Estate Intelligence — Gran Canaria (`real-estate-intelligence-gc`)

Este archivo define las reglas permanentes del workspace para el desarrollo de **Real Estate Intelligence**, un proyecto profesional de Ingeniería de Datos, Análisis Geoespacial y Machine Learning aplicado al mercado inmobiliario de **Gran Canaria**, diseñado con estándares de producción para portfolio técnico y aprendizaje profundo.

## 1. Principios de Ingeniería (No negociables)
- **Producto y arquitectura real, no notebooks aislados:** Toda la lógica reutilizable vive en `src/` como paquetes Python limpios, tipados y testeados. Los notebooks en `notebooks/` son solo para EDA y prototipado exploratorio.
- **Datos históricos primero (`L0 -> L1 -> L2 -> L3`):** Nunca sobrescribir el historial. Cada ingesta guarda snapshots fechados para habilitar análisis temporal, seguimiento de cambios de precio y validación *out-of-time*.
- **Trazabilidad total:** Toda predicción o informe debe registrar `model_version`, `dataset_version`, `prediction_date`, métricas de incertidumbre y comparables que la respaldan.
- **Reproducibilidad y calidad CV:** Todo el entorno debe arrancar con `docker compose up`, pasar `pytest` (incluyendo un modo offline con `SampleConnector`) y cumplir formato/linting con `ruff`.

## 2. Reglas de Datos, Ética y Privacidad (RGPD)
- **Nunca subir datos crudos de terceros ni credenciales a Git:** Las carpetas `data/raw/`, `data/interim/`, `.env` y cachés de API/scraping están excluidas en `.gitignore`. Solo se permiten pequeños datasets sintéticos o de muestra abierta en `data/sample/` para tests y CI.
- **Scraping estrictamente ético y respetuoso:**
  - Comprobar siempre `robots.txt` y Términos de Uso antes de integrar una fuente web; descartar fuentes que lo prohíban.
  - **Prohibido** intentar saltarse CAPTCHAs, muros anti-bot, logins privados o controles de acceso.
  - Aplicar *rate limiting* conservador (3–5 s), `User-Agent` identificable y caché local en `L0`.
- **Cero datos personales:** Nunca almacenar ni registrar teléfonos, nombres de particulares/agentes, correos electrónicos ni fotos con personas.

## 3. Reglas de Machine Learning y Modelado
- **Cero Data Leakage:** Cualquier imputación, *scaling*, *target encoding* o agregación por zona debe ajustarse únicamente sobre el conjunto de entrenamiento respetando cortes temporales (*out-of-time*) y validación espacial (*spatial CV* por municipio/barrio).
- **Separar siempre precio anunciado (*asking price*) de precio real de cierre (*closing price*):** Usar el Portal Estadístico del Notariado e ISTAC como referencia de cierres/tasaciones sin mezclar ambas magnitudes.
- **Explicabilidad y cautela de negocio:**
  - Todo modelo de valoración devuelve precio estimado, intervalo de estimación, `€/m²`, indicador de incertidumbre, contribución de variables (`SHAP`) y comparables reales.
  - El detector de oportunidades **nunca** etiqueta automáticamente un inmueble como "ganga"; reporta discrepancias estadísticas con advertencias de calidad/estado/comparables.
- **Desacoplar ingesta de reentrenamiento:** Una nueva ingesta actualiza `L0–L2` y ejecuta monitorización de *drift*, pero no dispara reentrenamiento automático sin superar políticas de *Champion vs. Challenger* en MLflow.

## 4. Hitos del Proyecto y Skills Disponibles
Trabajamos en **3 hitos entregables** que agrupan las 15 fases del roadmap:
- **v1 (Cimientos y ML Base):** Docker + PostgreSQL/PostGIS + Conectores oficiales y de anuncios + `L0–L3` + EDA Gran Canaria + Baseline vs. CatBoost/LightGBM en MLflow.
- **v2 (Inteligencia Inmobiliaria):** Intervalos de incertidumbre + SHAP + Motor de Comparables geoespaciales + Tendencias de mercado + Detector de discrepancias.
- **v3 (Producto y MLOps):** Prefect + Monitorización/Drift + FastAPI + Dashboard Streamlit + Informes PDF + CI/CD y documentación final.

Consulta siempre la skill correspondiente en `.agents/skills/` según la tarea:
- `gc-data-ingestion`: Conectores multi-fuente (Catastro, ISTAC, INE, Notariado, OSM, Idealista API, scraper ético, muestra).
- `postgis-data-layers`: Esquemas PostgreSQL/PostGIS, capas `L0–L3`, deduplicación y *feature engineering* espacial.
- `ml-valuation-lifecycle`: Modelos A–E, validación temporal/espacial, MLflow, SHAP, comparables y *drift*.
- `re-gc-product-delivery`: Prefect, FastAPI, Streamlit, informes PDF, Docker, Pytest y CI/CD.
