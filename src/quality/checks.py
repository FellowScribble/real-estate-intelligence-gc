"""Reglas del Data Quality Engine: privacidad RGPD, rangos y detección de outliers."""

import re
from dataclasses import dataclass, field
from typing import Any

from src.quality.schemas import CanonicalListing, OperationType

# Claves que jamás deben entrar en L0 ni L1 por cumplimiento RGPD
FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "phone",
        "telephone",
        "mobile",
        "telefono",
        "movil",
        "email",
        "correo",
        "owner_name",
        "agent_name",
        "contact_name",
        "nombre_contacto",
        "nombre_propietario",
        "dni",
        "nif",
        "nie",
        "personal_photo",
    }
)

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_ES_PHONE_RE = re.compile(
    r"(?<![a-zA-Z0-9])(?:\+34[\s-]?)?(?:6\d{2}|7[1-9]\d|828|928)[\s.-]?\d{3}[\s.-]?\d{3}(?![a-zA-Z0-9])"
)


def strip_pii_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Elimina claves prohibidas con datos personales antes de persistir en L0/L1."""
    cleaned: dict[str, Any] = {}
    for key, value in record.items():
        if key.strip().lower() in FORBIDDEN_PII_KEYS:
            continue
        if isinstance(value, dict):
            cleaned[key] = strip_pii_fields(value)
        else:
            cleaned[key] = value
    return cleaned


def detect_pii_in_payload(record: dict[str, Any]) -> list[str]:
    """Escanea recursivamente un diccionario buscando fugas de teléfonos, emails o claves RGPD."""
    findings: list[str] = []
    for key, value in record.items():
        if key.strip().lower() in FORBIDDEN_PII_KEYS:
            findings.append(f"Clave PII prohibida: '{key}'")
            continue
        if isinstance(value, dict):
            findings.extend(detect_pii_in_payload(value))
        elif isinstance(value, str):
            if _EMAIL_RE.search(value):
                findings.append(f"Posible email detectado en '{key}'")
            if _ES_PHONE_RE.search(value):
                findings.append(f"Posible teléfono español detectado en '{key}'")
    return findings


@dataclass
class QualityReport:
    """Resumen auditable de calidad sobre un lote de anuncios normalizados."""

    total_rows: int
    valid_rows: int
    rejected_rows: int
    flagged_outlier_uids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    pii_violations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """El lote pasa el control si no tiene errores críticos ni fugas RGPD."""
        return not self.errors and not self.pii_violations


def run_l1_quality_checks(listings: list[CanonicalListing]) -> QualityReport:
    """Ejecuta validaciones de negocio, rangos plausibles y outliers sin borrado silencioso."""
    report = QualityReport(total_rows=len(listings), valid_rows=0, rejected_rows=0)
    if not listings:
        report.warnings.append("El lote L1 está vacío.")
        return report

    for item in listings:
        raw_dict = item.model_dump(mode="json")
        pii_hits = detect_pii_in_payload(raw_dict)
        if pii_hits:
            report.pii_violations.extend(f"{item.listing_uid}: {hit}" for hit in pii_hits)
            report.rejected_rows += 1
            continue

        # Rangos plausibles (reglas de postgis-data-layers)
        if item.operation == OperationType.SALE and item.price_eur <= 15_000:
            report.errors.append(
                f"{item.listing_uid}: precio de venta implausible ({item.price_eur} €)."
            )
            report.rejected_rows += 1
            continue

        if not (15.0 <= item.surface_m2 <= 2_000.0):
            report.errors.append(
                f"{item.listing_uid}: superficie implausible ({item.surface_m2} m²)."
            )
            report.rejected_rows += 1
            continue

        # Marcado de outliers de €/m² SIN eliminarlos silenciosamente
        ppm2 = item.price_per_m2
        if item.operation == OperationType.SALE and (ppm2 < 400 or ppm2 > 12_000):
            report.flagged_outlier_uids.append(item.listing_uid)
            report.warnings.append(
                f"{item.listing_uid}: outlier marcado en venta ({ppm2:.0f} €/m²)."
            )
        elif item.operation == OperationType.RENT and (ppm2 < 3 or ppm2 > 60):
            report.flagged_outlier_uids.append(item.listing_uid)
            report.warnings.append(
                f"{item.listing_uid}: outlier marcado en alquiler ({ppm2:.1f} €/m²)."
            )

        report.valid_rows += 1

    return report
