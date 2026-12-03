"""Ejecutor idempotente de migraciones SQL para las capas L0 -> L3."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, get_settings
from src.warehouse.db import get_connection

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


@dataclass(frozen=True)
class MigrationFile:
    """Representa un archivo SQL versionado listo para ejecutarse en orden."""

    filename: str
    path: Path
    checksum_sha256: str


def compute_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 de un archivo para detectar cambios inesperados."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[MigrationFile]:
    """Descubre y ordena todos los archivos `.sql` de migración."""
    if not migrations_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de migraciones: {migrations_dir}")

    sql_files = sorted(migrations_dir.glob("*.sql"))
    return [
        MigrationFile(
            filename=sql_path.name,
            path=sql_path,
            checksum_sha256=compute_sha256(sql_path),
        )
        for sql_path in sql_files
    ]


def apply_migrations(
    settings: Settings | None = None,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> list[str]:
    """Aplica de forma idempotente todas las migraciones pendientes en PostgreSQL."""
    migrations = discover_migrations(migrations_dir)
    applied_now: list[str] = []

    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    checksum_sha256 TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute("SELECT filename, checksum_sha256 FROM schema_migrations;")
            already_applied = dict(cur.fetchall())

            for migration in migrations:
                existing_checksum = already_applied.get(migration.filename)
                if existing_checksum is not None:
                    if existing_checksum != migration.checksum_sha256:
                        raise RuntimeError(
                            f"La migración ya aplicada '{migration.filename}' fue modificada "
                            "después de ejecutarse. Crea una nueva migración en su lugar."
                        )
                    continue

                sql_text = migration.path.read_text(encoding="utf-8")
                cur.execute(sql_text)
                cur.execute(
                    """
                    INSERT INTO schema_migrations (filename, checksum_sha256)
                    VALUES (%s, %s)
                    ON CONFLICT (filename) DO NOTHING;
                    """,
                    (migration.filename, migration.checksum_sha256),
                )
                applied_now.append(migration.filename)

        conn.commit()

    return applied_now


def main() -> None:
    """Punto de entrada CLI: `python -m src.warehouse.migrate`."""
    settings = get_settings()
    applied = apply_migrations(settings=settings)
    if applied:
        print(f"Migraciones aplicadas correctamente: {', '.join(applied)}")
    else:
        print("La base de datos ya está actualizada. Sin migraciones pendientes.")


if __name__ == "__main__":
    main()
