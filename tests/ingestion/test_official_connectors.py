"""Tests offline de los conectores oficiales de Gran Canaria (ISTAC VV y Catastro INSPIRE)."""

from pathlib import Path

from src.ingestion.base import L0SnapshotStore
from src.ingestion.official.catastro import CatastroINSPIREConnector
from src.ingestion.official.istac_vv import ISTACViviendasVacacionalesConnector

SAMPLE_VV_CSV = """signatura;municipio;plazas;modalidad;latitud;longitud;nombre_titular
VV-35-1-0001234;Las Palmas de Gran Canaria;4;Vivienda Vacacional;28.1395;-15.4350;Persona Privada
VV-35-1-0005678;San Bartolomé de Tirajana;6;Vivienda Vacacional;27.7565;-15.5730;Otra Persona
VV-38-4-0009999;Adeje;4;Vivienda Vacacional;28.1220;-16.7260;Tenerife Ignorar
VV-35-1-BADCOORD;Telde;2;Vivienda Vacacional;40.4160;-3.7030;Fuera De Bbox
"""

SAMPLE_CATASTRO_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>35016 - LAS PALMAS DE GRAN CANARIA (Buildings)</title>
    <link href="https://www.catastro.hacienda.gob.es/INSPIRE/buildings/35/35016-LAS_PALMAS/A.ES.SDGC.BU.35016.zip"/>
  </entry>
</feed>
"""

SAMPLE_CATASTRO_GML = """<?xml version="1.0" encoding="UTF-8"?>
<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2"
                       xmlns:bu-ext2d="http://inspire.jrc.ec.europa.eu/schemas/bu-ext2d/2.0">
  <gml:featureMember>
    <bu-ext2d:Building>
      <bu-ext2d:inspireId>
        <bu-ext2d:localId>1234567DS5113S</bu-ext2d:localId>
      </bu-ext2d:inspireId>
      <bu-ext2d:dateOfConstruction>
        <bu-ext2d:beginning>1984-01-01T00:00:00</bu-ext2d:beginning>
      </bu-ext2d:dateOfConstruction>
      <bu-ext2d:currentUse>1_residential</bu-ext2d:currentUse>
      <bu-ext2d:numberOfDwellings>12</bu-ext2d:numberOfDwellings>
      <bu-ext2d:officialArea>
        <bu-ext2d:value>1420.5</bu-ext2d:value>
      </bu-ext2d:officialArea>
      <gml:Point>
        <gml:pos>28.1391 -15.4355</gml:pos>
      </gml:Point>
    </bu-ext2d:Building>
  </gml:featureMember>
</gml:FeatureCollection>
"""


def test_istac_vv_connector_filters_gran_canaria_and_strips_pii(tmp_path: Path) -> None:
    connector = ISTACViviendasVacacionalesConnector()
    store = L0SnapshotStore(base_dir=tmp_path)

    df = connector.run_from_csv_text(SAMPLE_VV_CSV, snapshot_store=store)
    assert df.height == 2
    assert set(df["municipality_ine"].to_list()) == {"35016", "35019"}
    assert "nombre_titular" not in df.columns


def test_istac_vv_connector_parses_real_canarias_ckan_header() -> None:
    real_like_csv = (
        "establecimiento_id;establecimiento_nombre_comercial;establecimiento_modalidad;"
        "establecimiento_tipologia;direccion_isla_nombre;direccion_municipio_nombre;"
        "plazas;longitud;latitud\n"
        "VV-35-1-0001;Apartamento Sol;Extrahotelera;Vivienda Vacacional;Gran Canaria;"
        "Las Palmas De Gran Canaria;4;-15.4352;28.1398\n"
        "VV-35-1-0002;Casa Cumbre;Extrahotelera;Vivienda Vacacional;Gran Canaria;"
        "Valsequillo;6;-15.4981;27.9894\n"
        "A-38-4-0001;Casa Tinali;Extrahotelera;Vivienda Vacacional;Tenerife;"
        "San Miguel De Abona;10;-16.6360;28.0442\n"
    )
    records = ISTACViviendasVacacionalesConnector().parse_gran_canaria_csv(real_like_csv)
    assert len(records) == 2
    assert {r.municipality_ine for r in records} == {"35016", "35032"}
    assert {r.vv_code for r in records} == {"VV-35-1-0001", "VV-35-1-0002"}


def test_catastro_inspire_connector_finds_35016_and_parses_gml(tmp_path: Path) -> None:
    connector = CatastroINSPIREConnector()
    zip_url = connector.find_municipality_zip_url("35016", province_atom_xml=SAMPLE_CATASTRO_ATOM)
    assert zip_url.endswith("A.ES.SDGC.BU.35016.zip")

    store = L0SnapshotStore(base_dir=tmp_path)
    df = connector.run_from_gml_text(
        SAMPLE_CATASTRO_GML, municipality_ine="35016", snapshot_store=store
    )
    assert df.height == 1
    row = df.to_dicts()[0]
    assert row["cadastral_ref"] == "1234567DS5113S"
    assert row["year_built"] == 1984
    assert row["dwelling_count"] == 12
    assert row["built_area_m2"] == 1420.5
