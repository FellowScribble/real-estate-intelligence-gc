"""Base estrictamente ética para conectores web con verificación real de `robots.txt`."""

import time
from collections.abc import Callable
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from src.config import Settings, get_settings
from src.ingestion.base import BaseListingsConnector

_ANTIBOT_MARKERS = ("captcha", "cloudflare", "datadome", "verify you are human")


class RobotsDisallowedError(PermissionError):
    """Error lanzado cuando `robots.txt` o los Términos de Uso prohíben el acceso."""


class EthicalWebConnector(BaseListingsConnector):
    """Cliente HTTP respetuoso con `robots.txt`, pausas >= 3s y cero bypass anti-bot."""

    def __init__(
        self,
        base_url: str,
        tos_approved: bool = False,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.tos_approved = tos_approved
        self.settings = settings or get_settings()
        self._client = client
        self._sleep_fn = sleep_fn
        self._last_request_ts: float = 0.0
        self._robots_parser: RobotFileParser | None = None

    def _load_robots_txt(self, client: httpx.Client) -> RobotFileParser:
        """Descarga y parsea `/robots.txt` del dominio objetivo."""
        parsed = urlparse(self.base_url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)

        resp = client.get(
            robots_url,
            headers={"User-Agent": self.settings.scraper_user_agent},
            timeout=15.0,
        )
        if resp.status_code == 200:
            parser.parse(resp.text.splitlines())
        elif resp.status_code in (401, 403):
            # Si no se puede leer robots.txt por bloqueo, asumimos prohibición por seguridad
            parser.parse(["User-agent: *", "Disallow: /"])
        else:
            parser.parse([])
        self._robots_parser = parser
        return parser

    def is_url_allowed(self, target_url: str, client: httpx.Client) -> bool:
        """Comprueba si `robots.txt` autoriza a nuestro User-Agent a leer `target_url`."""
        parser = self._robots_parser or self._load_robots_txt(client)
        return parser.can_fetch(self.settings.scraper_user_agent, target_url)

    def polite_get(self, path_or_url: str, max_retries: int = 2) -> str:
        """Descarga una página pública cumpliendo ToS, robots.txt, rate limit y sin bypass."""
        if not self.tos_approved:
            raise RobotsDisallowedError(
                f"Acceso bloqueado a '{self.base_url}': primero debes auditar sus Términos de Uso "
                "y confirmar `tos_approved=True` explícitamente."
            )

        target_url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else urljoin(f"{self.base_url}/", path_or_url.lstrip("/"))
        )

        own_client = self._client is None
        client = self._client or httpx.Client()
        try:
            if not self.is_url_allowed(target_url, client):
                raise RobotsDisallowedError(
                    f"robots.txt prohíbe acceder a '{target_url}' para "
                    f"'{self.settings.scraper_user_agent}'."
                )

            # Rate limiting conservador (mínimo 3.5 s entre peticiones)
            elapsed = time.monotonic() - self._last_request_ts
            min_delay = self.settings.scraper_min_delay_seconds
            if self._last_request_ts > 0 and elapsed < min_delay:
                self._sleep_fn(min_delay - elapsed)

            for attempt in range(max_retries + 1):
                resp = client.get(
                    target_url,
                    headers={"User-Agent": self.settings.scraper_user_agent},
                    timeout=20.0,
                )
                self._last_request_ts = time.monotonic()

                if resp.status_code == 200:
                    body_lower = resp.text.lower()
                    if any(marker in body_lower for marker in _ANTIBOT_MARKERS):
                        raise RobotsDisallowedError(
                            f"Detectado muro anti-bot/CAPTCHA en '{target_url}'. Abortando."
                        )
                    return resp.text

                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    backoff = min_delay * (2**attempt)
                    self._sleep_fn(backoff)
                    continue

                resp.raise_for_status()

            raise RuntimeError(f"No se pudo completar la descarga respetuosa de '{target_url}'.")
        finally:
            if own_client:
                client.close()
