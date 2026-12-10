"""Tests offline del geocodificador de direcciones de Gran Canaria (Nominatim)."""

import httpx

from src.ingestion.geocoding import geocode_gran_canaria_address


def test_geocode_resolves_gran_canaria_street_cp_and_ine() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "lat": "28.13751",
                    "lon": "-15.43282",
                    "display_name": "Calle Isla de Cuba, 35, Las Palmas de Gran Canaria, España",
                    "address": {
                        "city": "Las Palmas de Gran Canaria",
                        "postcode": "35007",
                    },
                }
            ],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = geocode_gran_canaria_address("Calle Isla de Cuba 35", client=client)
    assert res is not None
    assert res.municipality_ine == "35016"
    assert res.postal_code == "35007"
    assert abs(res.latitude - 28.13751) < 1e-4
    assert res.source == "nominatim"


def test_geocode_rejects_out_of_island_coordinates() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "lat": "28.9630",  # Arrecife, Lanzarote (fuera de Gran Canaria)
                    "lon": "-13.5477",
                    "display_name": "Arrecife, Lanzarote, Las Palmas",
                    "address": {"city": "Arrecife", "postcode": "35500"},
                }
            ],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = geocode_gran_canaria_address("Arrecife, Lanzarote", client=client)
    assert res is None


def test_geocode_handles_network_error_gracefully() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin red", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert geocode_gran_canaria_address("Triana, Las Palmas", client=client) is None
