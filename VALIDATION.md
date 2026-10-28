# Validation against Urban3's published results

The pipeline's revenue step gives each lot its tax (value times rate) and divides by land area; Urban3's revenue
models ("value per acre") do the same. These checks reproduce Urban3's published figures from today's public data.

## 1. Asheville: the Walmart and the old Penney's building (Urban3's founding comparison)

Urban3's published figures (2009-2012 values; e.g. Minicozzi's NashvilleNext presentation, Planetizen 2012): the Super
Walmart, 34.0 acres, $20,000,000 tax value, $590,000 per acre, $6,500 property tax per acre ($3,300 to the City); the old
J.C. Penney building, 0.19 acres, $11,000,000 tax value, $58,900,000 per acre, $634,000 property tax per acre ($330,000 to
the City). Downtown/Walmart: 100 times by value, 97.5 times by tax.

Today, from Buncombe County's open parcel layer (gis.buncombecounty.org/arcgis/rest/services/opendata/MapServer/1, tax
year 2026 values), with the FY2027 rates as adopted for 2026 values (County 43.20 cents, City 37.69 cents per $100;
both were later raised to tax the older values for the same revenue, after Senate Bill 889):

| Property | Tax value | Acres | Value per acre | Total tax per acre | City tax per acre |
|---|---|---|---|---|---|
| Old Penny's building (31 condominium units) | $14.79M | 0.19 | $77.84M | $629,665 | $293,387 |
| Walmart parcel, 125 Bleachery Blvd | $16.74M | 21.03 | $0.80M | $6,439 | $3,000 |
| Walmart with 149 Bleachery beside it | $23.05M | 29.83 | $0.77M | $6,251 | $2,912 |

Downtown/Walmart: 97.8 times (100.7 times counting 149 Bleachery, a commercial parcel beside the store; the
store's 34 acres in Urban3's day may have included land since split off). The old Penney's building is the "OLD PENNY'S
BUILDING CONDO" (base PIN 9649304764, 43 Haywood Street and 84 Walnut Street): exactly Urban3's 0.19 acres. Values have
risen and rates fallen since, but the totals land almost exactly on Urban3's: about $630,000 and $6,400 per acre in
total tax against their $634,000 and $6,500, and the ratio is the same, about 98 to 1.

## 2. Eugene: the Mapping Value booklet (Phase I, tax year 2016)

Urban3's revenue model for Eugene (Mapping Value in Eugene, Oregon, May 2017; attached to the Planning Commission's
14 May 2019 agenda) maps taxable value per acre for every tax lot (six classes up to $22,736,898 per acre) and on a
one-acre grid (up to $6,947,828 per acre), and compares a $170,000 house, a $215,000 coffee kiosk, a $2,775,000 four-storey
downtown office building and an $11,495,000 big-box store on 12.19 acres. It can't be reproduced from open data: the
City's tax lot layer (EugTaxlots, 72,302 lots) carries outlines only, and Lane County's values are in its subscription
database (RLID).

## 3. South Bend: testing the cost-of-service conclusions

Urban3's South Bend cost model (Board of Works contracts, 2018 and 2019) covers the street network, stormwater and
sewers; ours spreads the City's tax-supported operating budget, so the figures differ by design. Their conclusion,
that low-density single-family housing rarely pays for itself and dense infill does, can be tested. South Bend's parcel
layer (gis.southbendin.gov LandRecords/Parcels MapServer/0, `data/raw/south-bend/parcels.parquet`) has 47,272 parcels with
land and improvement values, exemptions, class codes, tax districts and each parcel's net tax payable in 2026 ($140.3M
across all units, after Indiana's circuit-breaker caps). Next: the City's share of each district's certified rate, and
the City's 2026 budget by department.

### South Bend results (built with `pipeline/cities/south_bend.py`)

City tax $76.2M (each parcel's net 2026 tax times the City's share of its district rate); costs the 2026 certified
budgets of the City's levied funds (General Fund over taxed lots with buildings; parks, park bond and cumulative capital
over all lots; the state-funded street and pension funds left out). Houses as a group pay 1.19 times their costs, but
by lot size: under 0.10 acre 3.78 (2,583 houses), 0.10-0.15 1.35 (15,269), 0.15-0.25 1.25 (11,185), 0.25-0.5 1.00
(4,254), 0.5-1 0.69 (678), over 1 acre 0.25 (214). Housing squares: under 10 homes per hectare 1.09, 10-20 1.27,
20-30 2.39, over 30 4.10. Urban3's conclusion holds: low-density single-family housing doesn't pay its way and compact
housing does; South Bend's houses come out ahead as a group only because its older stock is mostly on small city lots.
