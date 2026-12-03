"""Construcción de snapshots L3 point-in-time, versionado y guardianes anti-data leakage."""

import hashlib
import subprocess
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.config import PROJECT_ROOT
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

TARGET_COL = "target_price_eur"

NUMERIC_FEATURES: tuple[str, ...] = (
    "surface_m2",
    "rooms",
    "bathrooms",
    "floor",
    "year_built",
    "dist_las_canteras_m",
    "dist_triana_m",
    "dist_maspalomas_m",
    "dist_airport_lpa_m",
    "vv_count_500m",
    "notariado_closing_price_per_m2",
)

BOOLEAN_FEATURES: tuple[str, ...] = (
    "has_elevator",
    "has_terrace",
    "has_garage",
    "has_pool",
    "has_sea_view",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "municipality_ine",
    "zone_segment",
    "postal_code",
    "property_type",
    "condition",
)

FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES

# Columnas estrictamente prohibidas en X por introducir data leakage directo o futuro
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        TARGET_COL,
        "price_eur",
        "asking_price_eur",
        "asking_price_per_m2",
        "price_per_m2",
        "cumulative_price_change_pct",
        "future_price_eur",
        "target_observed_at",
    }
)


@dataclass(frozen=True)
class L3SnapshotMetadata:
    """Metadatos trazables de un corte L3 congelado para entrenamiento."""

    dataset_version: str
    feature_as_of_date: str
    schema_hash: str
    git_sha: str
    row_count: int
    feature_columns: tuple[str, ...]


def get_current_git_sha() -> str:
    """Obtiene el hash corto del commit Git actual para trazabilidad en MLflow."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def compute_schema_hash(feature_columns: tuple[str, ...] = FEATURE_COLUMNS) -> str:
    """Calcula una huella determinista de la lista exacta de columnas de entrada."""
    raw = "|".join(feature_columns).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:10]


def build_dataset_version(
    as_of_date: date,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    git_sha: str | None = None,
) -> L3SnapshotMetadata:
    """Genera el identificador determinista `l3_<fecha>_<schema>_<sha>`."""
    sha = git_sha or get_current_git_sha()
    schema_hash = compute_schema_hash(feature_columns)
    version = f"l3_{as_of_date.isoformat()}_{schema_hash}_{sha}"
    return L3SnapshotMetadata(
        dataset_version=version,
        feature_as_of_date=as_of_date.isoformat(),
        schema_hash=schema_hash,
        git_sha=sha,
        row_count=0,
        feature_columns=feature_columns,
    )


def assert_no_data_leakage(
    df: pd.DataFrame,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> None:
    """Valida reglas estrictas anti-leakage antes de entrenar cualquier modelo."""
    forbidden_present = set(feature_columns).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    if forbidden_present:
        raise ValueError(
            f"Data leakage detectado: columnas prohibidas en features: {sorted(forbidden_present)}"
        )

    if "feature_as_of_date" not in df.columns or "target_observed_at" not in df.columns:
        raise ValueError("El dataset L3 debe incluir 'feature_as_of_date' y 'target_observed_at'.")

    feat_ts = pd.to_datetime(df["feature_as_of_date"], utc=True)
    target_ts = pd.to_datetime(df["target_observed_at"], utc=True)
    future_rows = int((feat_ts > target_ts).sum())
    if future_rows > 0:
        raise ValueError(
            f"Data leakage temporal detectado: {future_rows} filas tienen "
            "feature_as_of_date > target_observed_at."
        )


def split_out_of_time(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide cronológicamente (train pasado -> test futuro) garantizando separación estricta."""
    if not (0.05 <= test_fraction <= 0.50):
        raise ValueError("test_fraction debe estar entre 0.05 y 0.50.")

    ordered = df.sort_values("target_observed_at").reset_index(drop=True)
    cutoff_idx = int(len(ordered) * (1.0 - test_fraction))
    cutoff_ts = ordered.loc[cutoff_idx, "target_observed_at"]

    train_df = ordered[ordered["target_observed_at"] < cutoff_ts].copy().reset_index(drop=True)
    test_df = ordered[ordered["target_observed_at"] >= cutoff_ts].copy().reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError("El corte temporal out-of-time produjo un conjunto vacío.")

    return train_df, test_df


# Perfil calibrado de micro-zonas reales de Gran Canaria (referencias €/m² Notariado + VV real)
_GC_ZONE_PROFILES: tuple[dict[str, object], ...] = (
    {
        "municipality_ine": "35016",
        "postal_code": "35007",
        "neighborhood": "Las Canteras",
        "base_notariado_m2": 3180.0,
        "asking_premium": 1.15,
        "vv_mean": 520,
        "d_canteras": 220.0,
        "d_triana": 3900.0,
        "d_maspalomas": 47500.0,
        "d_airport": 23500.0,
        "weight": 0.14,
    },
    {
        "municipality_ine": "35016",
        "postal_code": "35002",
        "neighborhood": "Triana",
        "base_notariado_m2": 3050.0,
        "asking_premium": 1.14,
        "vv_mean": 210,
        "d_canteras": 3900.0,
        "d_triana": 250.0,
        "d_maspalomas": 44200.0,
        "d_airport": 19800.0,
        "weight": 0.10,
    },
    {
        "municipality_ine": "35016",
        "postal_code": "35010",
        "neighborhood": "Guanarteme",
        "base_notariado_m2": 2920.0,
        "asking_premium": 1.16,
        "vv_mean": 340,
        "d_canteras": 680.0,
        "d_triana": 4100.0,
        "d_maspalomas": 47100.0,
        "d_airport": 24100.0,
        "weight": 0.11,
    },
    {
        "municipality_ine": "35019",
        "postal_code": "35100",
        "neighborhood": "Playa del Inglés / Meloneras",
        "base_notariado_m2": 3150.0,
        "asking_premium": 1.13,
        "vv_mean": 260,
        "d_canteras": 46000.0,
        "d_triana": 43000.0,
        "d_maspalomas": 1800.0,
        "d_airport": 28500.0,
        "weight": 0.14,
    },
    {
        "municipality_ine": "35012",
        "postal_code": "35130",
        "neighborhood": "Puerto Rico / Arguineguín",
        "base_notariado_m2": 3340.0,
        "asking_premium": 1.15,
        "vv_mean": 195,
        "d_canteras": 48500.0,
        "d_triana": 46500.0,
        "d_maspalomas": 13500.0,
        "d_airport": 39000.0,
        "weight": 0.10,
    },
    {
        "municipality_ine": "35026",
        "postal_code": "35200",
        "neighborhood": "Telde / San Gregorio",
        "base_notariado_m2": 1790.0,
        "asking_premium": 1.12,
        "vv_mean": 28,
        "d_canteras": 15800.0,
        "d_triana": 12200.0,
        "d_maspalomas": 33100.0,
        "d_airport": 7800.0,
        "weight": 0.11,
    },
    {
        "municipality_ine": "35006",
        "postal_code": "35400",
        "neighborhood": "Arucas",
        "base_notariado_m2": 1620.0,
        "asking_premium": 1.10,
        "vv_mean": 18,
        "d_canteras": 9400.0,
        "d_triana": 10800.0,
        "d_maspalomas": 42500.0,
        "d_airport": 24500.0,
        "weight": 0.08,
    },
    {
        "municipality_ine": "35021",
        "postal_code": "35300",
        "neighborhood": "Santa Brígida",
        "base_notariado_m2": 1950.0,
        "asking_premium": 1.11,
        "vv_mean": 22,
        "d_canteras": 11500.0,
        "d_triana": 9500.0,
        "d_maspalomas": 35600.0,
        "d_airport": 16200.0,
        "weight": 0.07,
    },
    {
        "municipality_ine": "35022",
        "postal_code": "35110",
        "neighborhood": "Vecindario",
        "base_notariado_m2": 1540.0,
        "asking_premium": 1.12,
        "vv_mean": 34,
        "d_canteras": 32500.0,
        "d_triana": 29200.0,
        "d_maspalomas": 18100.0,
        "d_airport": 11400.0,
        "weight": 0.08,
    },
    {
        "municipality_ine": "35025",
        "postal_code": "35360",
        "neighborhood": "Tejeda / Medianías",
        "base_notariado_m2": 1320.0,
        "asking_premium": 1.09,
        "vv_mean": 44,
        "d_canteras": 23800.0,
        "d_triana": 23200.0,
        "d_maspalomas": 28600.0,
        "d_airport": 23600.0,
        "weight": 0.07,
    },
)


def generate_calibrated_gc_l3_dataset(
    n_samples: int = 480,
    seed: int = 42,
) -> tuple[pd.DataFrame, L3SnapshotMetadata]:
    """Genera un snapshot L3 determinista de Gran Canaria (oct 2025 -> mar 2026) sin leakage."""
    rng = np.random.default_rng(seed)
    weights = np.array([float(z["weight"]) for z in _GC_ZONE_PROFILES])
    weights = weights / weights.sum()

    start_dt = datetime(2025, 10, 1, 9, 0, tzinfo=UTC)
    prop_types = ["flat", "penthouse", "duplex", "house", "chalet", "studio"]
    prop_type_weights = [0.54, 0.10, 0.11, 0.10, 0.08, 0.07]
    prop_type_mult = {
        "flat": 1.00,
        "penthouse": 1.14,
        "duplex": 1.05,
        "house": 0.96,
        "chalet": 1.12,
        "studio": 1.06,
    }

    conditions = ["new", "good", "needs_renovation"]
    condition_weights = [0.16, 0.66, 0.18]
    condition_mult = {"new": 1.16, "good": 1.00, "needs_renovation": 0.83}

    rows: list[dict[str, object]] = []
    for i in range(n_samples):
        zone = _GC_ZONE_PROFILES[int(rng.choice(len(_GC_ZONE_PROFILES), p=weights))]
        ine = str(zone["municipality_ine"])
        segment = MUNICIPALITIES_BY_INE[ine].zone_segment

        day_offset = int(rng.integers(0, 180))
        target_dt = start_dt + timedelta(days=day_offset)
        # Features congeladas estrictamente ANTES o en el instante de observación
        feature_dt = target_dt - timedelta(hours=int(rng.integers(1, 24)))

        p_type = str(rng.choice(prop_types, p=prop_type_weights))
        cond = str(rng.choice(conditions, p=condition_weights))

        if p_type == "studio":
            surface = float(np.clip(rng.normal(42, 8), 24, 65))
            rooms = 0
            bathrooms = 1
        elif p_type in ("chalet", "house"):
            surface = float(np.clip(rng.normal(165, 42), 85, 340))
            rooms = int(np.clip(round(surface / 42), 2, 6))
            bathrooms = int(np.clip(round(rooms * 0.7), 1, 4))
        else:
            surface = float(np.clip(rng.normal(90, 24), 42, 185))
            rooms = int(np.clip(round(surface / 30), 1, 5))
            bathrooms = int(np.clip(round(rooms * 0.6), 1, 3))

        floor = 0 if p_type in ("chalet", "house") else int(rng.integers(0, 8))
        has_elevator = bool(floor >= 2 and rng.random() < 0.82)
        has_terrace = bool(p_type in ("penthouse", "chalet", "duplex") or rng.random() < 0.45)
        has_garage = bool(p_type in ("chalet", "duplex") or rng.random() < 0.48)
        has_pool = bool(segment == "Sur Turístico" and rng.random() < 0.62)
        has_sea_view = bool((segment in ("Las Palmas", "Sur Turístico")) and rng.random() < 0.35)
        year_built = int(rng.integers(1965, 2025))
        if cond == "new":
            year_built = int(rng.integers(2020, 2026))

        vv_500m = max(
            0, int(rng.normal(float(zone["vv_mean"]), max(8.0, float(zone["vv_mean"]) * 0.2)))
        )
        d_canteras = max(50.0, float(rng.normal(float(zone["d_canteras"]), 250.0)))
        d_triana = max(50.0, float(rng.normal(float(zone["d_triana"]), 250.0)))
        d_maspalomas = max(80.0, float(rng.normal(float(zone["d_maspalomas"]), 350.0)))
        d_airport = max(1000.0, float(rng.normal(float(zone["d_airport"]), 400.0)))

        # Generación realista del precio anunciado calibrada a Gran Canaria + tendencia temporal suave
        notariado_m2 = float(zone["base_notariado_m2"])
        time_trend = 1.0 + 0.025 * (day_offset / 180.0)
        size_discount = (surface / 90.0) ** (-0.12)
        extras_mult = (
            (1.06 if has_sea_view else 1.0)
            * (1.05 if has_garage else 1.0)
            * (1.04 if has_terrace else 1.0)
            * (1.05 if has_pool else 1.0)
            * (1.03 if has_elevator else 1.0)
        )
        age_mult = 1.0 - max(0, 2025 - year_built) * 0.0018
        vv_pressure_mult = 1.0 + min(vv_500m, 600) * 0.00018
        noise = float(rng.lognormal(mean=0.0, sigma=0.065))

        eur_m2 = (
            notariado_m2
            * float(zone["asking_premium"])
            * prop_type_mult[p_type]
            * condition_mult[cond]
            * size_discount
            * extras_mult
            * age_mult
            * vv_pressure_mult
            * time_trend
            * noise
        )
        target_price_eur = round(eur_m2 * surface, -2)

        rows.append(
            {
                "property_entity_id": f"gc-l3-{i:04d}",
                "feature_as_of_date": feature_dt,
                "target_observed_at": target_dt,
                "municipality_ine": ine,
                "zone_segment": segment,
                "postal_code": str(zone["postal_code"]),
                "property_type": p_type,
                "condition": cond,
                "surface_m2": round(surface, 1),
                "rooms": rooms,
                "bathrooms": bathrooms,
                "floor": floor,
                "year_built": year_built,
                "has_elevator": has_elevator,
                "has_terrace": has_terrace,
                "has_garage": has_garage,
                "has_pool": has_pool,
                "has_sea_view": has_sea_view,
                "dist_las_canteras_m": round(d_canteras, 1),
                "dist_triana_m": round(d_triana, 1),
                "dist_maspalomas_m": round(d_maspalomas, 1),
                "dist_airport_lpa_m": round(d_airport, 1),
                "vv_count_500m": vv_500m,
                "notariado_closing_price_per_m2": notariado_m2,
                TARGET_COL: float(target_price_eur),
            }
        )

    df = pd.DataFrame(rows)
    assert_no_data_leakage(df, FEATURE_COLUMNS)

    base_meta = build_dataset_version(as_of_date=date(2026, 3, 31))
    meta = L3SnapshotMetadata(
        dataset_version=base_meta.dataset_version,
        feature_as_of_date=base_meta.feature_as_of_date,
        schema_hash=base_meta.schema_hash,
        git_sha=base_meta.git_sha,
        row_count=len(df),
        feature_columns=FEATURE_COLUMNS,
    )
    return df, meta


def save_l3_snapshot_parquet(
    df: pd.DataFrame,
    meta: L3SnapshotMetadata,
    output_dir: Path | None = None,
) -> Path:
    """Guarda el snapshot L3 versionado en Parquet dentro de `data/processed/l3/`."""
    target_dir = output_dir or (PROJECT_ROOT / "data" / "processed" / "l3")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{meta.dataset_version}.parquet"
    pl.DataFrame(df.to_dict(orient="list")).write_parquet(out_path)
    return out_path
