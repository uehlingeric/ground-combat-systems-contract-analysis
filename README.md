# Ground Combat Systems Contract Analysis

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Status](https://img.shields.io/badge/Status-v1.0.0-brightgreen)

![Vendor Concentration Risk](docs/assets/vendor-concentration.png)

## Overview

Analysis of Department of Defense contract spending on three ground combat systems (Abrams tank, Bradley fighting vehicle, Stryker combat vehicle) across FY2016–2020. The project identifies vendor concentration, geographic distribution patterns, program lifecycle characteristics, and acquisition risks to inform defense procurement strategy.

## Key Findings

| Platform | Top-3 Vendor Share | Programs |
|---|---|---|
| Abrams | 50.4% | Main Battle Tank |
| Bradley | 78.0% | Infantry Fighting Vehicle |
| Stryker | 72.6% | Wheeled Combat Vehicle |

**Conclusions:**
- Bradley and Stryker programs show high vendor concentration (>70%) among top three contractors, indicating single-source dependency risk.
- Abrams platform exhibits lower concentration, suggesting more competitive vendor base or larger pool of approved suppliers.
- Late-lifecycle programs (all three systems in sustainment/modernization phase) show distinct contracting patterns from new-start acquisitions, with >96% of awards as contract modifications.
- Geographic spending clusters in contractor headquarters locations; geographic risk varies by platform.

## Methodology

The analysis follows a three-phase workflow:

1. **Data Preparation**: Load DoD contract data, standardize vendor names (fuzzy matching), classify contracts by program, handle missing values.
2. **Exploratory Analysis**: Spending by fiscal year and vendor, vendor concentration metrics, geographic distribution, contracting office patterns.
3. **Advanced Analysis**: Product/service code (PSC) breakdown, program lifecycle staging, vendor dependence and budget consistency risk quantification.

Results are reported at program and fiscal-year granularity. The dataset contains ~3,000–5,000 contract records per program per fiscal year.

## Project Structure

```
.
├── README.md                      # Overview and quickstart
├── CHANGELOG.md                   # Version history
├── Makefile                       # Task automation
├── pyproject.toml                 # Dependencies (uv-managed)
├── uv.lock                        # Locked versions
├── src/gcsca/                     # Analysis utilities module
│   ├── __init__.py
│   └── utils.py                   # Data processing and visualization functions
├── notebooks/                     # Analysis notebooks
│   └── 01-analysis.ipynb          # Full three-phase workflow
├── scripts/                       # Standalone scripts
│   └── generate_hero_chart.py     # Vendor concentration visualization
├── data/                          # Contract data (gitignored)
│   ├── README.md                  # Data sourcing guide
│   └── cleaned_ground_vehicles.csv # (not committed)
├── docs/
│   └── assets/                    # Charts, diagrams
│       └── vendor-concentration.png
└── .gitignore
```

## Quickstart

```bash
git clone https://github.com/uehlingeric/ground-combat-systems-contract-analysis.git
cd ground-combat-systems-contract-analysis
make setup
```

To reproduce the analysis, obtain contract data via FedBizOpps or USAspending.gov (see `data/README.md`), place the CSV at `data/cleaned_ground_vehicles.csv`, then:

```bash
uv run jupyter notebook notebooks/01-analysis.ipynb
```

## Usage

**Generate hero visualization:**
```bash
uv run scripts/generate_hero_chart.py
```

**Lint source code:**
```bash
make lint
```

## Data

DoD contract data is not committed due to size and licensing. Public sources include:

- **USAspending.gov** — comprehensive federal procurement database with filter/export
- **FedBizOpps** — historical contract opportunities and awards
- **FPDS-NG** — Federal Procurement Data System with detailed contract records

To use: download contract records for the three platforms (Abrams, Bradley, Stryker), standardize columns to match `cleaned_ground_vehicles.csv` schema, and place in `data/`.

See `data/README.md` for required columns and sourcing guidance.

## Requirements

- Python ≥3.9
- Dependencies listed in `pyproject.toml` (managed by uv)

## Limitations

- Analysis covers only FY2016–2020 (pre-2016 and post-2020 data not included).
- Vendor name standardization via fuzzy matching; some vendor name variants may be grouped incorrectly.
- "Unknown" program classification includes contracts with missing or ambiguous program identifiers.
- Risk analysis is descriptive, not prescriptive; recommendations require additional policy and operational context.

## License

MIT © Eric Uehling. Built as a portfolio project; not accepting contributions.
