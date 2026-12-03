"""Tests de migraciones PostGIS (L0 -> L3), municipios de Gran Canaria y runner."""

from pathlib import Path
from typing import Any

import pytest

from src.warehouse.migrate import apply_migrations, discover_migrations
from src.warehouse.municipalities import (
    GRAN_CANARIA_MUNICIPALITIES,
    is_valid_gc_municipality,
    is_within_gc_bbox,
)


def test_gran_canaria_has_21_official_municipalities() -> None:
    assert len(GRAN_CANARIA_MUNICIPALITIES) == 21
    assert is_valid_gc_municipality("35016")  # Las Palmas de Gran Canaria
    assert is_valid_gc_municipality("35019")  # San Bartolomé de Tirajana
    assert is_valid_gc_municipality("35012")  # Mogán
    assert not is_valid_gc_municipality("28079")  # Madrid


def test_gran_canaria_bbox_validation() -> None:
    assert is_within_gc_bbox(28.140, -15.435)  # Playa de Las Canteras
    assert is_within_gc_bbox(27.760, -15.586)  # Maspalomas
    assert not is_within_gc_bbox(40.416, -3.703)  # Madrid
    assert not is_within_gc_bbox(28.463, -16.251)  # Santa Cruz de Tenerife


def test_migrations_are_ordered_and_cover_l0_to_l3() -> None:
    migrations = discover_migrations()
    filenames = [m.filename for m in migrations]
    assert filenames == [
        "001_extensions_and_metadata.sql",
        "002_layer_l0_raw.sql",
        "003_layer_l1_clean.sql",
        "004_layer_l2_analytical.sql",
        "005_layer_l3_ml_and_audit.sql",
    ]


def test_sql_schema_enforces_postgis_gist_and_anti_leakage() -> None:
    migrations = {m.filename: m.path.read_text(encoding="utf-8") for m in discover_migrations()}

    # 1) PostGIS + los 21 códigos INE en la migración inicial
    m001 = migrations["001_extensions_and_metadata.sql"]
    assert "CREATE EXTENSION IF NOT EXISTS postgis" in m001
    for municipality in GRAN_CANARIA_MUNICIPALITIES:
        assert f"'{municipality.ine_code}'" in m001

    # 2) Índices espaciales GIST y proyección métrica EPSG:25828 en L1 y L2
    m003 = migrations["003_layer_l1_clean.sql"]
    assert m003.count("USING GIST") >= 7
    assert "25828" in m003
    assert "closing_price_per_m2" in m003

    m004 = migrations["004_layer_l2_analytical.sql"]
    assert "USING GIST" in m004
    assert "notariado_closing_price_per_m2" in m004
    assert "istac_appraised_price_per_m2" in m004

    # 3) Regla anti-data leakage y auditoría en L3
    m005 = migrations["005_layer_l3_ml_and_audit.sql"]
    assert "CHECK (feature_as_of_date <= target_observed_at)" in m005
    assert "ml_prediction_audit" in m005


class _FakeCursor:
    def __init__(self, applied: dict[str, str]) -> None:
        self._applied = applied
        self.executed_sql: list[str] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        self.executed_sql.append(sql)
        if "INSERT INTO schema_migrations" in sql and params is not None:
            self._applied[str(params[0])] = str(params[1])

    def fetchall(self) -> list[tuple[str, str]]:
        return list(self._applied.items())


class _FakeConnection:
    def __init__(self, applied: dict[str, str]) -> None:
        self._applied = applied
        self.committed = False

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._applied)

    def commit(self) -> None:
        self.committed = True


def test_apply_migrations_is_idempotent_and_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sql_file = tmp_path / "001_test.sql"
    sql_file.write_text("SELECT 1;", encoding="utf-8")

    applied_store: dict[str, str] = {}
    monkeypatch.setattr(
        "src.warehouse.migrate.get_connection",
        lambda _settings=None: _FakeConnection(applied_store),
    )

    first_run = apply_migrations(migrations_dir=tmp_path)
    assert first_run == ["001_test.sql"]

    # Segunda ejecución: idempotente, no vuelve a aplicar nada
    second_run = apply_migrations(migrations_dir=tmp_path)
    assert second_run == []

    # Si alguien modifica una migración ya aplicada, debe abortar con error
    sql_file.write_text("SELECT 2;", encoding="utf-8")
    with pytest.raises(RuntimeError, match="fue modificada"):
        apply_migrations(migrations_dir=tmp_path)
