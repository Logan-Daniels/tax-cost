# Who pays for the city?

Each hectare's property tax set against its share of what City services cost, for cities and metro regions across Canada, the United States, the United Kingdom, Estonia and Denmark, in the style of Urban3's cost-of-service maps. The study and its interactive dashboard are at **https://logan-daniels.com/projects/tax-cost/**.

This repository is the data pipeline behind it: for each place it reads the assessment roll or tax file, the parcel map, the budget and the streets, spreads the City's operating budget over the lots by the same rules everywhere, scales the costs to the tax, and shares each lot's tax minus its cost over squares of one hectare.

## What's here

- `pipeline/cities/`: one builder per city or region (the Quebec cities share `quebec.py` and the English city regions `england.py`), each documenting its sources in its docstring.
- `pipeline/common.py`: what every builder shares: spreading costs along streets and over land, the hectare grid, merging land drawn more than once.
- `pipeline/sync_site.py`: writes the site's data (compact grids from `pipeline/compact.py`, the summaries), then runs `pipeline/audit.py`, the data-quality audit.
- `pipeline/robustness.py`: rebuilds every North American city under three other rules for placing costs, to test the findings.
- `pipeline/gaps.py`, `pipeline/density_bands.py`, `pipeline/site_facts.py`: blank areas, density bands and the figures about the pipeline itself.
- `tools/smoke_site.py`: opens every place on the live dashboard in headless Chrome and checks it (`SMOKE_ONLY=slug,slug` for a few).
- `tools/lot_audit.py` and `tools/lot_audit_report.py`: rebuild every place into a scratch folder with every lot's tax, cost and value checked (negative, missing or outsized), and report.
- `data/web/*/summary.json`: each place's computed summary. Raw downloads and full-size grids are not kept here.
- `PROGRESS.md` (the project log, newest first) and `DECISIONS.md` (every judgement call, with its reason).

## Running it

Python 3.12 with pandas, GeoPandas, Shapely, pyogrio, NumPy and requests. From the repository root, `python -m pipeline.cities.<builder>` builds a place (it downloads and caches its sources under `data/raw/`), and `python -m pipeline.sync_site` writes the site's data, which the site repository (private) imports. Some US sources ask for free API keys, read from `~/.config/road-danger/keys.env`; none are stored here.

## Data and licences

No raw data is stored in this repository. The figures in `data/` and in the site's files are derived from open data published by the governments named for each place on the study's page (under "Notes by place") and in each builder's docstring, under their own terms. These include:

- Canada: Statistics Canada (Statistics Canada Open Licence), the Quebec government's Ministère des Affaires municipales et de l'Habitation and Ministère des Ressources naturelles et des Forêts (administrative boundaries) (Creative Commons Attribution 4.0, via Données Québec) and the cities' open government licences.
- United States: the Census Bureau (public domain) and county and city open data portals.
- United Kingdom: the Office for National Statistics and the Valuation Office Agency (Open Government Licence v3.0).
- Estonia: the Land and Spatial Development Board's cadastre (Maa- ja Ruumiamet, under its open data licence) and Tallinn's budget documents (Riigi Teataja).
- Denmark: the Datafordeler registers (the cadastre, the public property valuations and the building register, free public data with attribution) and Statistics Denmark.
- Streets: OpenStreetMap (© OpenStreetMap contributors, Open Database Licence) where a place's own street file isn't used.

## Licence

The code is under the MIT licence (see `LICENSE`). Derived data remain under their sources' licences, with attribution as above.
