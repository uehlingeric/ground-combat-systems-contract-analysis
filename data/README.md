# Data

The analysis requires Department of Defense contract award data with columns for:
- Fiscal year
- Contract award amounts
- Vendor/contractor name
- Program or system name
- Geographic information (state, city)
- Contracting office
- Product/service code (PSC)
- Modification indicators

Public DoD contract data is available from:
- **FedBizOpps** (https://www.fbo.gov/) — historical contract awards
- **USAspending.gov** (https://www.usaspending.gov/) — comprehensive federal spending database
- **FPDS-NG** (Federal Procurement Data System) — detailed contract records

The analysis uses the three primary ground combat systems: Abrams tank, Bradley fighting vehicle, and Stryker combat vehicle across FY2016–2020.

Exact data files are not included in the repository due to size constraints. To reproduce the analysis, download contract data from the sources above filtered for the relevant programs and fiscal years, then place in `data/raw/`.
