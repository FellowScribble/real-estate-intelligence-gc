# =============================================================================
# Real Estate Intelligence — Gran Canaria
# Imagen reproducible para la App Web + FastAPI (puerto 8000) y Streamlit (8501)
# Compatible con Docker y Podman.
# =============================================================================

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    HOME=/tmp

WORKDIR /app

# libgomp1 es necesaria para LightGBM/CatBoost en Linux slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Instalamos dependencias primero para aprovechar la caché de capas
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[ml,product]"

# Datos de muestra offline y configuración visual
COPY data/sample ./data/sample
COPY .streamlit ./.streamlit

# Usuario sin privilegios (seguridad en producción)
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/processed/models /app/data/raw /app/data/interim \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
