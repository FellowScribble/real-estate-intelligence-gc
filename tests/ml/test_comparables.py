"""Tests del Modelo B — Motor de Comparables Geoespaciales (PostGIS y memoria)."""

from datetime import UTC, datetime
from typing import Any

from src.ml.comparables import (
    ComparableCandidate,
    TargetPropertyQuery,
    are_property_types_compatible,
    default_adaptive_radius_m,
    find_comparables_in_memory,
    find_comparables_postgis,
    format_comparables_markdown,
    load_sample_candidates,
)


def test_adaptive_radius_and_property_type_compatibility() -> None:
    assert default_adaptive_radius_m("35016") == 500.0  # Las Palmas (urbano denso)
    assert default_adaptive_radius_m("35019") == 500.0  # Sur Turístico
    assert default_adaptive_radius_m("35026") == 1_000.0  # Telde (Área Metropolitana)
    assert default_adaptive_radius_m("35025") == 3_000.0  # Tejeda (Medianías)

    assert are_property_types_compatible("flat", "penthouse")
    assert are_property_types_compatible("house", "chalet")
    assert not are_property_types_compatible("flat", "chalet")


def test_comparable_ranking_orders_closest_most_similar_first() -> None:
    ref_date = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)
    target = TargetPropertyQuery(
        latitude=28.1398,
        longitude=-15.4352,
        municipality_ine="35016",
        operation="sale",
        property_type="flat",
        surface_m2=88.0,
        rooms=3,
        condition="good",
        year_built=1985,
        asking_price_eur=330_000.0,
        reference_date=ref_date,
        exclude_entity_id="self-id",
    )

    candidates = [
        # Sí mismo -> debe excluirse
        ComparableCandidate(
            property_entity_id="self-id",
            municipality_ine="35016",
            postal_code="35007",
            neighborhood="Las Canteras",
            operation="sale",
            property_type="flat",
            surface_m2=88.0,
            rooms=3,
            condition="good",
            year_built=1985,
            asking_price_eur=330_000.0,
            asking_price_per_m2=3750.0,
            latitude=28.1398,
            longitude=-15.4352,
            observed_at=datetime(2026, 3, 10, tzinfo=UTC),
        ),
        # Comparable #1 casi gemelo a ~100 m
        ComparableCandidate(
            property_entity_id="comp-best",
            municipality_ine="35016",
            postal_code="35007",
            neighborhood="Las Canteras",
            operation="sale",
            property_type="flat",
            surface_m2=90.0,
            rooms=3,
            condition="good",
            year_built=1988,
            asking_price_eur=342_000.0,
            asking_price_per_m2=3800.0,
            latitude=28.1390,
            longitude=-15.4355,
            observed_at=datetime(2026, 3, 12, tzinfo=UTC),
        ),
        # Comparable #2 más lejos y más distinto (ático 120 m²)
        ComparableCandidate(
            property_entity_id="comp-second",
            municipality_ine="35016",
            postal_code="35010",
            neighborhood="Guanarteme",
            operation="sale",
            property_type="penthouse",
            surface_m2=120.0,
            rooms=4,
            condition="new",
            year_built=2022,
            asking_price_eur=460_000.0,
            asking_price_per_m2=3833.3,
            latitude=28.1365,
            longitude=-15.4380,
            observed_at=datetime(2026, 2, 1, tzinfo=UTC),
        ),
        # Alquiler -> operación incompatible, debe ignorarse
        ComparableCandidate(
            property_entity_id="comp-rent",
            municipality_ine="35016",
            postal_code="35007",
            neighborhood="Las Canteras",
            operation="rent",
            property_type="flat",
            surface_m2=88.0,
            rooms=3,
            condition="good",
            year_built=1985,
            asking_price_eur=1350.0,
            asking_price_per_m2=15.3,
            latitude=28.1397,
            longitude=-15.4352,
            observed_at=datetime(2026, 3, 12, tzinfo=UTC),
        ),
        # Chalet -> tipología incompatible con piso, debe ignorarse
        ComparableCandidate(
            property_entity_id="comp-chalet",
            municipality_ine="35016",
            postal_code="35007",
            neighborhood="Las Canteras",
            operation="sale",
            property_type="chalet",
            surface_m2=200.0,
            rooms=4,
            condition="good",
            year_built=2000,
            asking_price_eur=700_000.0,
            asking_price_per_m2=3500.0,
            latitude=28.1397,
            longitude=-15.4351,
            observed_at=datetime(2026, 3, 12, tzinfo=UTC),
        ),
    ]

    result = find_comparables_in_memory(target, candidates, top_k=5)
    ids = [m.property_entity_id for m in result.comparables]
    assert ids == ["comp-best", "comp-second"]
    assert result.comparables[0].similarity_score > result.comparables[1].similarity_score
    assert result.comparables[0].delta_surface_m2 == 2.0
    assert result.comparables[0].delta_rooms == 0
    assert "low_comparable_count" in result.confidence_flags
    assert result.comparable_median_eur_m2 is not None
    assert result.comparable_implied_price_eur is not None


def test_sample_candidates_expand_radius_and_format_markdown() -> None:
    target = TargetPropertyQuery(
        latitude=28.1385,
        longitude=-15.4360,
        municipality_ine="35016",
        operation="sale",
        property_type="flat",
        surface_m2=85.0,
        rooms=3,
        condition="good",
        reference_date=datetime(2026, 3, 15, tzinfo=UTC),
    )
    res = find_comparables_in_memory(target, load_sample_candidates(), top_k=3)
    assert len(res.comparables) == 3
    assert res.radius_expanded is True
    assert "expanded_search_radius" in res.confidence_flags
    md = format_comparables_markdown(res)
    assert "Las Canteras" in md


class _FakePostGISCursor:
    def __init__(self) -> None:
        self.executed_sql: list[str] = []

    def __enter__(self) -> "_FakePostGISCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, _params: Any = None) -> None:
        self.executed_sql.append(sql)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [
            (
                "entity-pg-1",
                "35016",
                "35007",
                "Las Canteras",
                "sale",
                "flat",
                88.0,
                3,
                "good",
                1982,
                329_000.0,
                3738.64,
                28.1398,
                -15.4352,
                datetime(2026, 2, 22, 12, 0, tzinfo=UTC),
                145.0,
            )
        ]


class _FakePostGISConn:
    def __init__(self) -> None:
        self.cur = _FakePostGISCursor()

    def cursor(self) -> _FakePostGISCursor:
        return self.cur


def test_find_comparables_postgis_uses_st_dwithin_25828() -> None:
    conn = _FakePostGISConn()
    target = TargetPropertyQuery(
        latitude=28.1385,
        longitude=-15.4360,
        municipality_ine="35016",
        operation="sale",
        property_type="flat",
        surface_m2=85.0,
        rooms=3,
        reference_date=datetime(2026, 3, 15, tzinfo=UTC),
    )
    res = find_comparables_postgis(conn, target, top_k=1)
    assert len(res.comparables) == 1
    assert res.comparables[0].delta_distance_m == 145.0
    assert "ST_DWithin" in conn.cur.executed_sql[0]
    assert "25828" in conn.cur.executed_sql[0]
