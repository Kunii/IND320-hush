# IND320: Data to Decision

This repository contains the coursework, executed analysis notebooks, offline data pipelines, and the Streamlit dashboard for course **IND320** at NMBU.

| Environment | URL |
|---|---|
| Production | https://ind320-hush.streamlit.app |
| Pre-release | https://ind320-hush-dev.streamlit.app |

## Project parts

| Part | Topic | Notebook | Assignment text |
|---|---|---|---|
| CA1 | Data sources and initial Streamlit application | `notebooks/CA1/Proj-P1.ipynb` | `docs/CA1/task.md` |
| CA2 | Cassandra, MongoDB and ENTSO-E flows | `notebooks/CA2/Proj-P2.ipynb` | `docs/CA2/task.md` |
| CA3 | Data quality: STL, spectrogram, SPC and LOF | `notebooks/CA3/Proj-P3.ipynb` | `docs/CA3/task.md` |
| CA4 | Exchange rates, forecasting, map and theming | `notebooks/CA4/Proj-P4.ipynb` | `docs/CA4/task.md` |

## Repository Structure

```txt
├── data/
│   ├── Y_eicCodes.csv             # ENTSO-E bidding-zone EIC codes
│   ├── precomputed/               # Committed offline snapshots
│   └── shapefiles/atlas_nve/      # Source NVE Atlas shapefiles for the GeoJSON generation
│
├── docs/                          # Assignment documents and technical notes. eg. docs/CA3/crs.md
├── handin/                        # Runtime findings recorder used by the CA4 notebook
├── notebooks/                     # CA1-CA4 notebooks
├── scripts/                       # Utility and helper scripts. eg. GeoJSON builder
│
├── src/
│   ├── streamlit/pages/           # Streamlit dashboard pages
│   └── utils/                     # Shared utility scripts. eg. data loaders, analysis, compression *(unused)*
│
├── tests/                         # Pytest suite
├── .streamlit/config.toml         # Streamlit configuration
├── pyproject.toml                 # Project metadata and dependency declarations
├── uv.lock                        # Pinned dependency lockfile
├── streamlit_app.py               # Streamlit entry point
└── README.md
```

## Data Architecture

Committed snapshots under `data/precomputed/` enable full offline execution on a fresh clone. Runtime cache directories (`data/cache/`, `data/output/`) remain untracked.

| Dataset | Upstream Source | Scope | Runtime | Snapshot Builder |
|---|---|---|---|---|
| Reservoir filling | NVE Magasinstatistikk | Weekly, 1995-2026 | Precomputed snapshot + live demo | `scripts/build_magasin_snapshot` |
| Spatial boundaries | NVE Atlas (`Budomráder`, `NVE_Region`) | Electricity bidding zones and precipitation regions | Converted GeoJSON | `scripts/build_geojson` |
| ERA5 weather | Open-Meteo Archive API and Copernicus CDS | Hourly area means for 5 price areas and 3 precipitation groups | Precomputed snapshot + live demo | `CA3/precompute_weather` / `scripts/build_no3_weather` / `utils/era5_cache` |
| Exchange rates | Norges Bank (`EXR` dataflow) | NOK per EUR/USD from 2015 | Committed slice + live demo | `utils/norges_bank` |

### API Quotas and Source Parity

- **CDS parity mode:** CDS caches round grid coordinates prior to spatial averaging, matching Open-Meteo temperatures within 0.017 K with identical precipitation totals.
- **CDS credentials:** The Copernicus CDS license is personal, so the repository distributes no API key. The weather page exposes an *Advanced: bring your own CDS key* panel to fetch one month of data with a visitor-supplied key.
- **Open-Meteo rate limits:** Open-Meteo enforces weighted limits of 600 requests/min, 5 000 requests/h, and 10 000 requests/d (documented in `notebooks/CA3/Proj-P3.ipynb`). Precomputing weather series eliminates per-session API calls and prevents quota exhaustion.

## Coordinate Reference Systems

The pipeline enforces three coordinate reference systems at fixed processing boundaries, with measured projection-induced sampling bias documented in [`docs/CA3/crs.md`](docs/CA3/crs.md).

| CRS | Processing Boundary | Usage |
|---|---|---|
| `EPSG:25833` | Ingestion | Native projection of NVE Atlas source shapefiles |
| `EPSG:4326` | Interchange and visualization | Generated GeoJSON layers, Open-Meteo queries, and map figures |
| `EPSG:3035` | Spatial aggregation | Equal-area grid sampling during ERA5 precomputation |

## Forecasting Model

`src/utils/forecast.py` generates weekly NO3 reservoir-filling forecasts from NVE Magasinstatistikk with optional weather and exchange-rate covariates. The module supports two estimators with a configurable horizon: a lag regression model and a River SNARIMAX model. Based on 26-week backtest MAE from the parameter sweep in `notebooks/CA4/Proj-P4.ipynb`, the default configuration uses 156 weeks of reservoir history and zero external covariates.

## Local Setup and Execution

`pyproject.toml` declares all dependencies and `uv.lock` pins exact versions (the repository omits `requirements.txt`).

```bash
uv sync                                 # Install pinned dependencies
uv run pytest                           # Run offline test suite
uv run streamlit run streamlit_app.py   # Launch Streamlit application
```

Regenerate paired CA3 or CA4 notebooks from their Jupytext `.py` sources:

```bash
uv run jupytext --to ipynb notebooks/CA4/Proj-P4.py
```

`src/utils/env.py` loads external service credentials (such as MongoDB and ENTSO-E) from `.secrets/secrets.toml` locally or from Streamlit Secrets in deployment. The repository excludes all credential files from version control.

## Screencast

<details>
<summary>Watch Project Video</summary>

<video src="https://github.com/Kunii/IND320-hush/raw/refs/heads/work-p4/docs/docs/CA4/Proj-P4.mp4" controls></video>

[Direct MP4 link](https://github.com/Kunii/IND320-hush/raw/refs/heads/work-p4/docs/docs/CA4/Proj-P4.mp4)

</details>