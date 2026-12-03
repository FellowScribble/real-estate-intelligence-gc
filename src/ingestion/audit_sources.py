"""Auditor ético de fuentes web inmobiliarias en Gran Canaria.

Comprueba de forma respetuosa (sin extraer anuncios ni saltarse protecciones):
1. El archivo `/robots.txt` del dominio usando `EthicalWebConnector`.
2. Si existe muro anti-bot / Cloudflare / CAPTCHA (en cuyo caso descarta al instante).
3. Si el sitio expone `sitemap.xml` o datos estructurados `JSON-LD` (`schema.org`).
4. Los enlaces a `Aviso Legal / Condiciones de Uso` para revisión humana obligatoria
   antes de activar cualquier conector con `tos_approved=True`.
"""

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from src.config import PROJECT_ROOT, Settings, get_settings
from src.ingestion.listings.ethical_web import _ANTIBOT_MARKERS, EthicalWebConnector
from src.quality.schemas import CanonicalListing


@dataclass(frozen=True)
class CandidateSource:
    """Web candidata de Gran Canaria para auditar (nunca grandes portales bloqueados)."""

    name: str
    base_url: str
    sample_path: str
    region_focus: str


DEFAULT_GC_CANDIDATES: tuple[CandidateSource, ...] = (
    CandidateSource(
        name="Cárdenas Inmobiliaria",
        base_url="https://www.cardenas-grancanaria.com",
        sample_path="/es/propiedades/",
        region_focus="Sur de Gran Canaria (Mogán / Arguineguín / Maspalomas)",
    ),
    CandidateSource(
        name="Azulaya Inmobiliaria",
        base_url="https://azulaya.com",
        sample_path="/propiedades/",
        region_focus="Las Palmas de Gran Canaria",
    ),
    CandidateSource(
        name="Vilches Gestiones",
        base_url="https://www.vilchesgestion.com",
        sample_path="/",
        region_focus="Gran Canaria (Capital y provincia)",
    ),
    CandidateSource(
        name="SpainHouses",
        base_url="https://www.spainhouses.net",
        sample_path="/es/venta-viviendas-las-palmas.html",
        region_focus="Portal secundario (Gran Canaria / Las Palmas)",
    ),
    CandidateSource(
        name="Kyero",
        base_url="https://www.kyero.com",
        sample_path="/es/las-palmas-province-property-for-sale-0l55561",
        region_focus="Portal internacional con oferta en Gran Canaria",
    ),
    CandidateSource(
        name="Indomio",
        base_url="https://www.indomio.es",
        sample_path="/venta-casas/gran-canaria/",
        region_focus="Portal secundario España / Gran Canaria",
    ),
)

_LEGAL_KEYWORDS = (
    "aviso-legal",
    "aviso_legal",
    "avisolegal",
    "legal",
    "condiciones",
    "terminos",
    "terms",
    "uso",
)


class _MetadataLinkParser(HTMLParser):
    """Extractor ligero de enlaces legales y detección de bloques JSON-LD en HTML."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.legal_links: list[str] = []
        self.has_json_ld = False
        self._current_href: str | None = None
        self._current_text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "script" and "ld+json" in attr_map.get("type", "").lower():
            self.has_json_ld = True
        elif tag.lower() == "a":
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "mailto:", "tel:", "javascript:")):
                self._current_href = href
                self._current_text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._current_text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._current_href is not None:
            href = self._current_href
            anchor_text = " ".join(self._current_text_parts).strip().lower()
            combined = f"{href.lower()} {anchor_text}"
            if any(kw in combined for kw in _LEGAL_KEYWORDS):
                full_url = urljoin(f"{self.base_url}/", href)
                if full_url not in self.legal_links:
                    self.legal_links.append(full_url)
            self._current_href = None
            self._current_text_parts = []


class _AuditProbeConnector(EthicalWebConnector):
    """Subclase de solo lectura de `EthicalWebConnector` para auditar robots.txt."""

    source_name = "ethical_source_auditor"

    def fetch_raw(self) -> list[dict[str, Any]]:
        return []

    def normalize(
        self,
        raw_records: list[dict[str, Any]],
        default_observed_at: datetime,
    ) -> list[CanonicalListing]:
        return []


@dataclass
class SourceAuditResult:
    """Resultado estructurado de la auditoría técnica/ética de un sitio candidato."""

    name: str
    base_url: str
    region_focus: str
    robots_status: int | None
    robots_allows_path: bool
    crawl_delay_s: float | None
    sitemaps: list[str] = field(default_factory=list)
    homepage_status: int | None = None
    has_antibot: bool = False
    has_json_ld: bool = False
    legal_links: list[str] = field(default_factory=list)
    verdict: str = "ERROR_RED"
    notes: str = ""


def _extract_sitemaps_from_robots(robots_text: str) -> list[str]:
    """Extrae directivas `Sitemap:` declaradas dentro de `/robots.txt`."""
    return re.findall(r"(?im)^\s*Sitemap:\s*(\S+)", robots_text)


def audit_single_source(
    candidate: CandidateSource,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> SourceAuditResult:
    """Audita `/robots.txt` y metadatos públicos de una web candidata sin scrapear anuncios."""
    cfg = settings or get_settings()
    own_client = client is None
    http_client = client or httpx.Client(follow_redirects=True, timeout=15.0)
    headers = {"User-Agent": cfg.scraper_user_agent}

    parsed = urlparse(candidate.base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    sample_url = urljoin(f"{candidate.base_url.rstrip('/')}/", candidate.sample_path.lstrip("/"))

    try:
        # 1) Consultar `/robots.txt` y delegar la validación al `EthicalWebConnector`
        robots_resp = http_client.get(robots_url, headers=headers)
        robots_status = robots_resp.status_code
        robots_text = robots_resp.text if robots_status == 200 else ""
        sitemaps = _extract_sitemaps_from_robots(robots_text)

        probe = _AuditProbeConnector(
            base_url=candidate.base_url,
            tos_approved=False,
            settings=cfg,
            client=http_client,
        )
        # Reutilizamos el parser estándar de robots.txt de `EthicalWebConnector`
        from urllib.robotparser import RobotFileParser

        rp = RobotFileParser()
        rp.set_url(robots_url)
        if robots_status == 200:
            rp.parse(robots_text.splitlines())
        elif robots_status in (401, 403):
            rp.parse(["User-agent: *", "Disallow: /"])
        else:
            rp.parse([])
        probe._robots_parser = rp

        allows_path = probe.is_url_allowed(sample_url, http_client)
        crawl_delay_raw = rp.crawl_delay(cfg.scraper_user_agent)
        crawl_delay = float(crawl_delay_raw) if crawl_delay_raw is not None else None

        if not allows_path:
            return SourceAuditResult(
                name=candidate.name,
                base_url=candidate.base_url,
                region_focus=candidate.region_focus,
                robots_status=robots_status,
                robots_allows_path=False,
                crawl_delay_s=crawl_delay,
                sitemaps=sitemaps,
                verdict="DESCARTAR_ROBOTS",
                notes="robots.txt prohíbe rastrear la ruta de anuncios o bloquea el acceso.",
            )

        # 2) Si robots.txt lo permite, inspeccionar únicamente la página principal
        home_resp = http_client.get(candidate.base_url, headers=headers)
        home_status = home_resp.status_code
        body_lower = home_resp.text.lower()
        has_antibot = home_status in (403, 429) or any(
            marker in body_lower for marker in _ANTIBOT_MARKERS
        )

        if has_antibot:
            return SourceAuditResult(
                name=candidate.name,
                base_url=candidate.base_url,
                region_focus=candidate.region_focus,
                robots_status=robots_status,
                robots_allows_path=True,
                crawl_delay_s=crawl_delay,
                sitemaps=sitemaps,
                homepage_status=home_status,
                has_antibot=True,
                verdict="DESCARTAR_ANTIBOT",
                notes=f"Detectado bloqueo anti-bot/CAPTCHA o HTTP {home_status}. Descartado.",
            )

        if home_status != 200:
            return SourceAuditResult(
                name=candidate.name,
                base_url=candidate.base_url,
                region_focus=candidate.region_focus,
                robots_status=robots_status,
                robots_allows_path=True,
                crawl_delay_s=crawl_delay,
                sitemaps=sitemaps,
                homepage_status=home_status,
                verdict="ERROR_RED",
                notes=f"La portada devolvió HTTP {home_status}.",
            )

        parser = _MetadataLinkParser(candidate.base_url.rstrip("/"))
        parser.feed(home_resp.text)

        return SourceAuditResult(
            name=candidate.name,
            base_url=candidate.base_url,
            region_focus=candidate.region_focus,
            robots_status=robots_status,
            robots_allows_path=True,
            crawl_delay_s=crawl_delay,
            sitemaps=sitemaps[:3],
            homepage_status=home_status,
            has_antibot=False,
            has_json_ld=parser.has_json_ld,
            legal_links=parser.legal_links[:4],
            verdict="REVISAR_AVISO_LEGAL",
            notes=(
                "Pasa el filtro técnico (robots.txt OK y sin anti-bot). "
                "Revisa el Aviso Legal antes de aprobar `tos_approved=True`."
            ),
        )
    except httpx.HTTPError as exc:
        return SourceAuditResult(
            name=candidate.name,
            base_url=candidate.base_url,
            region_focus=candidate.region_focus,
            robots_status=None,
            robots_allows_path=False,
            crawl_delay_s=None,
            verdict="ERROR_RED",
            notes=f"No se pudo conectar de forma limpia: {exc.__class__.__name__}",
        )
    finally:
        if own_client:
            http_client.close()


def audit_candidates(
    candidates: tuple[CandidateSource, ...] = DEFAULT_GC_CANDIDATES,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> list[SourceAuditResult]:
    """Audita secuencialmente todas las webs candidatas devolviendo sus resultados."""
    return [
        audit_single_source(candidate, settings=settings, client=client) for candidate in candidates
    ]


def format_audit_markdown(results: list[SourceAuditResult]) -> str:
    """Formatea los resultados de auditoría en una tabla Markdown legible."""
    lines = [
        "| Web | Zona | robots.txt | Anti-bot | JSON-LD | Veredicto | Aviso Legal |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        robots_cell = "OK" if r.robots_allows_path else f"NO ({r.robots_status})"
        antibot_cell = "SÍ" if r.has_antibot else "No"
        jsonld_cell = "Sí" if r.has_json_ld else "No"
        legal_cell = r.legal_links[0] if r.legal_links else "Buscar manualmente"
        lines.append(
            f"| {r.name} | {r.region_focus} | {robots_cell} | {antibot_cell} | "
            f"{jsonld_cell} | **{r.verdict}** | {legal_cell} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI: `python -m src.ingestion.audit_sources`."""
    parser = argparse.ArgumentParser(
        description="Audita robots.txt y metadatos legales de webs inmobiliarias de Gran Canaria."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "interim" / "source_audit_report.json",
        help="Ruta donde guardar el reporte JSON (por defecto en data/interim/, gitignored).",
    )
    args = parser.parse_args()

    results = audit_candidates()
    print(format_audit_markdown(results))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "audited_at": datetime.now(UTC).isoformat(),
        "results": [asdict(r) for r in results],
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReporte guardado en: {args.output}")


if __name__ == "__main__":
    main()
