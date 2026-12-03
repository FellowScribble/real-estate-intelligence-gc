"""Conector oficial OAuth2 para Idealista API 3.5 (Gran Canaria, uso educativo)."""

import base64
from datetime import datetime
from typing import Any

import httpx

from src.config import Settings, get_settings
from src.ingestion.base import BaseListingsConnector
from src.quality.schemas import (
    CanonicalListing,
    OperationType,
    PropertyCondition,
    PropertyType,
    build_listing_uid,
)
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

IDEALISTA_OAUTH_URL = "https://api.idealista.com/oauth/token"
IDEALISTA_SEARCH_URL = "https://api.idealista.com/3.5/es/search"

_PROPERTY_TYPE_MAP: dict[str, PropertyType] = {
    "flat": PropertyType.FLAT,
    "penthouse": PropertyType.PENTHOUSE,
    "duplex": PropertyType.DUPLEX,
    "chalet": PropertyType.CHALET,
    "countryHouse": PropertyType.HOUSE,
    "studio": PropertyType.STUDIO,
}

_CONDITION_MAP: dict[str, PropertyCondition] = {
    "newdevelopment": PropertyCondition.NEW,
    "good": PropertyCondition.GOOD,
    "renew": PropertyCondition.NEEDS_RENOVATION,
}

_NAME_TO_INE: dict[str, str] = {m.name.lower(): m.ine_code for m in MUNICIPALITIES_BY_INE.values()}


class IdealistaAPIConnector(BaseListingsConnector):
    """Consume la API oficial de Idealista respetando cuota mensual y credenciales en `.env`."""

    source_name = "idealista_api"

    def __init__(
        self,
        settings: Settings | None = None,
        operation: OperationType = OperationType.SALE,
        center: str = "28.1235,-15.4363",  # Las Palmas de Gran Canaria
        distance_m: int = 15_000,
        max_items: int = 50,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.operation = operation
        self.center = center
        self.distance_m = distance_m
        self.max_items = min(max_items, 50)
        self._client = client

    def _get_oauth_token(self, client: httpx.Client) -> str:
        """Obtiene token Bearer mediante OAuth2 `client_credentials`."""
        api_key = self.settings.idealista_api_key.strip()
        api_secret = self.settings.idealista_api_secret.strip()
        if not api_key or not api_secret:
            raise ValueError(
                "Faltan IDEALISTA_API_KEY / IDEALISTA_API_SECRET en `.env`. "
                "Usa `SampleConnector` para desarrollo offline."
            )

        encoded = base64.b64encode(f"{api_key}:{api_secret}".encode()).decode("ascii")
        resp = client.post(
            IDEALISTA_OAUTH_URL,
            headers={
                "Authorization": f"Basic {encoded}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"grant_type": "client_credentials", "scope": "read"},
            timeout=20.0,
        )
        resp.raise_for_status()
        return str(resp.json()["access_token"])

    def fetch_raw(self) -> list[dict[str, Any]]:
        """Solicita una página controlada de anuncios de Gran Canaria a la API oficial."""
        own_client = self._client is None
        client = self._client or httpx.Client()
        try:
            token = self._get_oauth_token(client)
            resp = client.post(
                IDEALISTA_SEARCH_URL,
                headers={"Authorization": f"Bearer {token}"},
                data={
                    "country": "es",
                    "operation": self.operation.value,
                    "propertyType": "homes",
                    "center": self.center,
                    "distance": str(self.distance_m),
                    "maxItems": str(self.max_items),
                    "numPage": "1",
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            body = resp.json()
            elements = body.get("elementList", [])
            return [dict(item) for item in elements]
        finally:
            if own_client:
                client.close()

    def normalize(
        self,
        raw_records: list[dict[str, Any]],
        default_observed_at: datetime,
    ) -> list[CanonicalListing]:
        """Normaliza la respuesta oficial de Idealista al esquema canónico L1."""
        normalized: list[CanonicalListing] = []
        for item in raw_records:
            municipality_name = str(item.get("municipality", "")).strip().lower()
            ine_code = _NAME_TO_INE.get(municipality_name)
            if ine_code is None:
                continue

            raw_id = str(item["propertyCode"])
            prop_type = _PROPERTY_TYPE_MAP.get(str(item.get("propertyType")), PropertyType.OTHER)
            condition = _CONDITION_MAP.get(str(item.get("status", "")).lower())

            floor_raw = item.get("floor")
            floor_int: int | None = None
            if isinstance(floor_raw, int):
                floor_int = floor_raw
            elif isinstance(floor_raw, str) and floor_raw.lstrip("-").isdigit():
                floor_int = int(floor_raw)

            normalized.append(
                CanonicalListing(
                    listing_uid=build_listing_uid(self.source_name, raw_id),
                    source_name=self.source_name,
                    source_listing_id=raw_id,
                    observed_at=default_observed_at,
                    operation=OperationType(str(item.get("operation", self.operation.value))),
                    property_type=prop_type,
                    price_eur=float(item["price"]),
                    surface_m2=float(item["size"]),
                    rooms=item.get("rooms"),
                    bathrooms=item.get("bathrooms"),
                    floor=floor_int,
                    has_elevator=item.get("hasLift"),
                    condition=condition,
                    municipality_ine=ine_code,
                    postal_code=item.get("postalCode"),
                    neighborhood=item.get("neighborhood") or item.get("district"),
                    latitude=float(item["latitude"]),
                    longitude=float(item["longitude"]),
                    has_terrace=item.get("hasTerrace"),
                    has_garage=item.get("parkingSpace", {}).get("hasParkingSpace")
                    if isinstance(item.get("parkingSpace"), dict)
                    else None,
                    has_pool=item.get("hasSwimmingPool"),
                )
            )
        return normalized
