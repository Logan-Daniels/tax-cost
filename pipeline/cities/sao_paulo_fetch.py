"""São Paulo's fiscal lots from GeoSampa's open WFS (geoportal:lote_cidadao, 1,677,981 lots not cancelled), paged and
saved one page at a time so a dropped connection costs one page. The IPTU file (the TPCL cadastre) sits behind
GeoSampa's CAPTCHA and comes from Logan's browser into data/raw/sao-paulo/.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.sao_paulo_fetch
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
import time
import urllib.parse
import urllib.request

import geopandas as gpd

from ..common import RAW

D = RAW / "sao-paulo" / "lots"
WFS = "http://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"
FIELDS = "cd_setor_fiscal,cd_quadra_fiscal,cd_lote,cd_condominio,cd_digito_sql,cd_tipo_uso_imovel,qt_area_terreno,qt_area_construida,tx_situ_lote,ge_poligono"
PAGE, TOTAL = 20_000, 1_677_981


def page(start: int) -> gpd.GeoDataFrame:
    q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": "geoportal:lote_cidadao", "outputFormat": "application/json",
         "propertyName": FIELDS, "CQL_FILTER": "tx_situ_lote<>'CANCELADO'", "sortBy": "cd_identificador", "count": PAGE, "startIndex": start,
         "srsName": "EPSG:31983"}
    for attempt in range(12):  # the server resets long transfers now and then
        try:
            with urllib.request.urlopen(WFS + "?" + urllib.parse.urlencode(q), timeout=600) as r:
                return gpd.read_file(io.BytesIO(r.read()))
        except Exception as e:  # noqa: BLE001
            print(f"  page {start}: {e}; retrying", flush=True)
            time.sleep(min(30 * (attempt + 1), 180))
    raise RuntimeError(f"page {start} failed")


def layer(name: str, out: Path, where: str | None = None, page_size: int = 20_000) -> None:
    """Any other GeoSampa layer, paged the same way: the streets (CET's road classification, the whole network; segmento_logradouro
    holds only 10,200 segments) and the districts (distrito_municipal)."""
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    while True:
        f = out / f"page_{start:07d}.parquet"
        if not f.exists():
            q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": f"geoportal:{name}", "outputFormat": "application/json",
                 "count": page_size, "startIndex": start, "srsName": "EPSG:31983"}
            if where:
                q["CQL_FILTER"] = where
            g = None
            for attempt in range(12):
                try:
                    with urllib.request.urlopen(WFS + "?" + urllib.parse.urlencode(q), timeout=600) as r:
                        g = gpd.read_file(io.BytesIO(r.read()))
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  {name} {start}: {e}; retrying", flush=True)
                    time.sleep(min(30 * (attempt + 1), 180))
            if g is None:
                raise RuntimeError(f"{name} page {start} failed")
            if g.empty:
                break
            g.to_parquet(f)
            print(f"  {name}: {start + len(g):,}", flush=True)
            if len(g) < page_size:
                break
        start += page_size


def main() -> None:
    D.mkdir(parents=True, exist_ok=True)
    for start in range(0, TOTAL + PAGE, PAGE):
        f = D / f"page_{start:07d}.parquet"
        if f.exists():
            continue
        g = page(start)
        if g.empty:
            break
        g.to_parquet(f)
        print(f"  {start + len(g):,} of {TOTAL:,} lots", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "condos":
        # condominium lots (lot 0000) have no status, and 'status <> CANCELADO' drops nulls: fetched on their own (39,820)
        layer("lote_cidadao", RAW / "sao-paulo" / "lots_condo", where="cd_lote='0000'")
    elif len(sys.argv) > 1 and sys.argv[1] == "layers":
        layer("classificacao_viaria_cet", RAW / "sao-paulo" / "streets")  # CET's classified network: 210,754 segments, about 19,000 km
        layer("distrito_municipal", RAW / "sao-paulo" / "districts")
    else:
        main()
