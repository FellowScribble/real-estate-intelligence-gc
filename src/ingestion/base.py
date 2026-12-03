"""Interfaz base de conectores (patrón Adapter) y almacén inmutable de snapshots L0."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config import PROJECT_ROOT
from src.quality.checks import (
    QualityReport,
    detect_pii_in_payload,
    run_l1_quality_checks,
    strip_pii_fields,
)
from src.quality.schemas import CanonicalListing, RawBatchMetadata


class L0SnapshotStore:
    """Guarda snapshots inmutables fechados en `data/raw/<source>/dt=YYYY-MM-DD/`."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or (PROJECT_ROOT / "data" / "raw")

    def write_jsonl_snapshot(
        self,
        source_name: str,
        source_type: str,
        records: list[dict[str, Any]],
        observed_at: datetime | None = None,
    ) -> RawBatchMetadata:
        """Escribe un lote JSONL inmutable sin sobrescribir snapshots anteriores."""
        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        batch_id = uuid4()
        date_partition = obs_dt.strftime("%Y-%m-%d")
        target_dir = self.base_dir / source_name / f"dt={date_partition}"
        target_dir.mkdir(parents=True, exist_ok=True)

        snapshot_file = target_dir / f"batch_{batch_id}.jsonl"
        meta_file = target_dir / f"batch_{batch_id}.meta.json"

        # Garantía de inmutabilidad + limpieza RGPD antes de tocar disco
        with snapshot_file.open("x", encoding="utf-8") as handle:
            for record in records:
                sanitized = strip_pii_fields(record)
                pii_hits = detect_pii_in_payload(sanitized)
                if pii_hits:
                    raise ValueError(
                        f"Bloqueado guardado L0 por posible fuga RGPD en '{source_name}': {pii_hits}"
                    )
                envelope = {
                    "batch_id": str(batch_id),
                    "source_name": source_name,
                    "observed_at": obs_dt.isoformat(),
                    "raw_payload": sanitized,
                }
                handle.write(json.dumps(envelope, ensure_ascii=False) + "\n")

        metadata = RawBatchMetadata(
            batch_id=batch_id,
            source_name=source_name,
            source_type=source_type,
            observed_at=obs_dt,
            row_count=len(records),
            snapshot_path=str(snapshot_file),
        )
        meta_file.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return metadata


@dataclass
class IngestionResult:
    """Resultado trazable de una ejecución completa de ingesta (`L0` + `L1`)."""

    metadata: RawBatchMetadata
    listings: list[CanonicalListing]
    quality_report: QualityReport


class BaseListingsConnector(ABC):
    """Contrato común (Adapter) para todos los conectores de anuncios individuales."""

    source_name: str

    @abstractmethod
    def fetch_raw(self) -> list[dict[str, Any]]:
        """Obtiene registros crudos desde la fuente (API, web ética o muestra offline)."""

    @abstractmethod
    def normalize(
        self,
        raw_records: list[dict[str, Any]],
        default_observed_at: datetime,
    ) -> list[CanonicalListing]:
        """Transforma registros crudos al contrato canónico L1 validado por Pydantic."""

    def run(
        self,
        snapshot_store: L0SnapshotStore | None = None,
        observed_at: datetime | None = None,
    ) -> IngestionResult:
        """Ejecuta el ciclo completo: descarga -> L0 inmutable -> normalización L1 -> calidad."""
        obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
        store = snapshot_store or L0SnapshotStore()

        raw_records = self.fetch_raw()
        metadata = store.write_jsonl_snapshot(
            source_name=self.source_name,
            source_type="listings",
            records=raw_records,
            observed_at=obs_dt,
        )
        canonical = self.normalize(raw_records, default_observed_at=obs_dt)
        quality_report = run_l1_quality_checks(canonical)
        return IngestionResult(
            metadata=metadata,
            listings=canonical,
            quality_report=quality_report,
        )
