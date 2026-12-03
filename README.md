# Real Estate Intelligence — Gran Canaria

Sistema autónomo *end-to-end* de **Ingeniería de Datos, Análisis Geoespacial y Machine Learning** aplicado al mercado inmobiliario de **Gran Canaria**.

> **Propósito:** Proyecto técnico de portfolio y aprendizaje profesional construido con estándares de producción (histórico de datos `L0–L3`, PostgreSQL + PostGIS, fuentes abiertas oficiales + conectores de anuncios enchufables, CatBoost/LightGBM con explicabilidad e intervalos de incertidumbre, motor de comparables geoespaciales, MLflow, Prefect, FastAPI, Streamlit y Docker).

## Documentación Técnica
- Especificación técnica y blueprint completo: [`docs/Real_Estate_Intelligence_Gran_Canaria_Especificacion_Tecnica.pdf`](docs/Real_Estate_Intelligence_Gran_Canaria_Especificacion_Tecnica.pdf)
- Reglas del workspace para el agente: [`AGENTS.md`](AGENTS.md)
- Skills especializadas del proyecto: [`.agents/skills/`](.agents/skills/)

## Hitos de Desarrollo
- **v1 — Cimientos y ML Base:** Docker + PostGIS + ingesta multi-fuente (Catastro, ISTAC, INE, Notariado, OSM + conectores de anuncios) + capas `L0–L3` + EDA + Baseline vs. CatBoost/LightGBM en MLflow.
- **v2 — Inteligencia Inmobiliaria:** Intervalos de predicción + SHAP + Motor de Comparables (PostGIS) + Tendencias (anunciado vs. cierre real) + Detector de discrepancias.
- **v3 — Producto y MLOps:** Prefect + Monitorización/Drift + FastAPI + Dashboard Streamlit + Informes PDF + CI/CD.
