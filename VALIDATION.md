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
