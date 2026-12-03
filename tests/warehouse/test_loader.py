"""Tests offline del cargador PostGIS (verificando SQL espacial EPSG:25828 e idempotencia)."""

from datetime import UTC, datetime
from typing import Any

from src.ingestion.listings.sample import SampleConnector
from src.ingestion.official.istac_vv import VVRecord
from src.warehouse.loader import (
    DEFAULT_NOTARIADO_SAMPLE_PATH,
    load_listings_to_postgis,
    load_notariado_csv_to_postgis,
    load_vv_records_to_postgis,
)
from src.warehouse.pipeline import build_l1_and_l2_frames


class _RecordingCursor:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.batch_sizes: list[int] = []

    def __enter__(self) -> "_RecordingCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, _params: Any = None) -> None:
        self.executed.append(sql)

    def executemany(self, sql: str, params_seq: list[Any]) -> None:
        self.executed.append(sql)
        self.batch_sizes.append(len(params_seq))


class _RecordingConn:
    def __init__(self) -> None:
        self.cur = _RecordingCursor()

    def cursor(self) -> _RecordingCursor:
        return self.cur


def test_postgis_loader_executes_spatial_25828_and_st_dwithin(tmp_path: Any) -> None:
    from src.ingestion.base import L0SnapshotStore

    conn = _RecordingConn()
    vv_records = [
        VVRecord(
            vv_code="VV-1",
            municipality_ine="35016",
            bed_capacity=4,
            property_modality="VV",
            latitude=28.139,
            longitude=-15.435,
            observed_at=datetime(2026, 3, 1, tzinfo=UTC),
        )
    ]

    vv_n = load_vv_records_to_postgis(conn, vv_records)
    not_n = load_notariado_csv_to_postgis(conn, DEFAULT_NOTARIADO_SAMPLE_PATH)

    res = SampleConnector().run(snapshot_store=L0SnapshotStore(base_dir=tmp_path))
    frames = build_l1_and_l2_frames(res.listings, vv_records=vv_records)
    l0_n, prop_n, obs_n, l2_n = load_listings_to_postgis(conn, res, frames)

    assert vv_n == 1
    assert not_n == 10
    assert l0_n == 15
    assert prop_n == 12
    assert obs_n == 15
    assert l2_n == 12

    all_sql = "\n".join(conn.cur.executed)
    assert "ST_Transform(ST_SetSRID(ST_MakePoint" in all_sql
    assert "25828" in all_sql
    assert "ST_DWithin(f.geom_utm, v.geom_utm, 250.0)" in all_sql
    assert "ST_DWithin(f.geom_utm, v.geom_utm, 500.0)" in all_sql
    assert "asking_vs_notariado_spread_pct" in all_sql
