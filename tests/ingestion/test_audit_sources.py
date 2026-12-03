"""Tests offline del auditor ético de fuentes inmobiliarias de Gran Canaria."""

import httpx

from src.ingestion.audit_sources import (
    DEFAULT_GC_CANDIDATES,
    CandidateSource,
    audit_single_source,
    format_audit_markdown,
)


def test_default_candidates_exclude_major_blocked_portals() -> None:
    forbidden = ("idealista", "fotocasa", "pisos.com", "yaencontre", "tucasa", "pricelabs")
    for candidate in DEFAULT_GC_CANDIDATES:
        url_lower = candidate.base_url.lower()
        assert not any(bad in url_lower for bad in forbidden)


def test_audit_passes_clean_site_and_extracts_legal_and_json_ld() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200,
                text=(
                    "User-agent: *\n"
                    "Allow: /\n"
                    "Crawl-delay: 5\n"
                    "Sitemap: https://inmo-gc.example/sitemap.xml\n"
                ),
            )
        return httpx.Response(
            200,
            text=(
                '<html><head><script type="application/ld+json">{"@type":"WebSite"}</script></head>'
                '<body><a href="/aviso-legal">Aviso Legal</a></body></html>'
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    candidate = CandidateSource(
        name="Inmo GC Ejemplo",
        base_url="https://inmo-gc.example",
        sample_path="/propiedades/",
        region_focus="Las Palmas",
    )

    result = audit_single_source(candidate, client=client)
    assert result.verdict == "REVISAR_AVISO_LEGAL"
    assert result.robots_allows_path is True
    assert result.crawl_delay_s == 5.0
    assert result.has_json_ld is True
    assert result.sitemaps == ["https://inmo-gc.example/sitemap.xml"]
    assert result.legal_links == ["https://inmo-gc.example/aviso-legal"]

    table = format_audit_markdown([result])
    assert "REVISAR_AVISO_LEGAL" in table
    assert "https://inmo-gc.example/aviso-legal" in table


def test_audit_discards_robots_disallowed_site() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /propiedades/\n")
        return httpx.Response(200, text="<html>No debería llegar aquí</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    candidate = CandidateSource(
        name="Portal Cerrado",
        base_url="https://cerrado.example",
        sample_path="/propiedades/",
        region_focus="Gran Canaria",
    )

    result = audit_single_source(candidate, client=client)
    assert result.verdict == "DESCARTAR_ROBOTS"
    assert result.robots_allows_path is False


def test_audit_discards_antibot_captcha_site() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(403, text="<html>Cloudflare - Verify you are human</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    candidate = CandidateSource(
        name="Portal Antibot",
        base_url="https://antibot.example",
        sample_path="/casas/",
        region_focus="Gran Canaria",
    )

    result = audit_single_source(candidate, client=client)
    assert result.verdict == "DESCARTAR_ANTIBOT"
    assert result.has_antibot is True
