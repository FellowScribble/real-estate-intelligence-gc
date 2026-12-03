"""Gestión de conexiones a PostgreSQL + PostGIS."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from sqlalchemy import Engine, create_engine

from src.config import Settings, get_settings


def get_engine(settings: Settings | None = None) -> Engine:
    """Crea un motor SQLAlchemy conectado a PostgreSQL mediante psycopg3."""
    cfg = settings or get_settings()
    return create_engine(cfg.database_url, pool_pre_ping=True)


@contextmanager
def get_connection(settings: Settings | None = None) -> Iterator[psycopg.Connection]:
    """Abre una conexión directa psycopg3 con cierre seguro al salir del bloque."""
    cfg = settings or get_settings()
    with psycopg.connect(cfg.psycopg_dsn) as conn:
        yield conn


def check_postgis_health(settings: Settings | None = None) -> dict[str, str]:
    """Comprueba la conectividad con PostgreSQL y la versión activa de PostGIS."""
    with get_connection(settings) as conn, conn.cursor() as cur:
        cur.execute("SELECT version(), PostGIS_Version();")
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("No se pudo obtener respuesta de PostgreSQL/PostGIS.")
        return {
            "postgres_version": str(row[0]),
            "postgis_version": str(row[1]),
        }
