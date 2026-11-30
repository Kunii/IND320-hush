# IND320 — Data to decision

Course work for **IND320** at NMBU.
The repository contains work from four assignments and their analysis notebooks + the data plumbing behind them.

[Streamlit App](https://ind320-hush.streamlit.app/) · [Streamlit pre-release](https://ind320-hush-dev.streamlit.app)

## Project parts

| Part | Topic | Notebook | Assignment text |
|---|---|---|---|
| CA1 | Data sources and a first Streamlit app | `notebooks/CA1/Proj-P1.ipynb` | `docs/CA1/task.md` |
| CA2 | Cassandra, MongoDB and ENTSO-E flows | `notebooks/CA2/Proj-P2.ipynb` | `docs/CA2/task.md` |
| CA3 | Data quality: STL, spectrogram, SPC and LOF | `notebooks/CA3/Proj-P3.ipynb` | `docs/CA3/task.md` |
| CA4 | Exchange rates, forecasting, map and theming | `notebooks/CA4/Proj-P4.ipynb` | `docs/CA4/task.md` |

Every notebook is committed executed, next to a self-contained HTML export of
the same run.

## Repository layout

```txt
├── data/
│   ├── Y_eicCodes.csv             # ENTSO-E bidding-zone codes
│   ├── precomputed/
│   │   ├── geojson/               # map geometry: price areas, precipitation groups
│   │   ├── magasin/               # full reservoir history, 1995–2026
│   │   ├── norges_bank/           # EUR/USD exchange rates from 2015
│   │   └── weather/               # hourly ERA5 area means, two sources
│   └── shapefiles/atlas_nve/      # NVE Atlas layers the GeoJSON is built from
│
├── docs/                          # Relevant documents for the project
│
├── notebooks/                     # Project notebook hand-ins
│
├── scripts/                       # rebuild the committed data snapshots
│   ├── build_geojson.py           #   NVE shapefiles -> data/precomputed/geojson
│   ├── build_magasin_snapshot.py  #   NVE API -> the reservoir snapshot
│   └── build_no3_weather.py       #   2016–2026 NO3 weather backfill
│
├── src/
│   ├── streamlit/pages/           # home, reservoir table/plot/analysis,
│   │                              # weather quality, map, correlation, flows,
│   │                              # exchange rates, forecast
│   └── utils/                     # data access, analysis helpers, Plotly theme
│
├── tests/                         # pytest suite, no network
├── .streamlit/config.toml         # app theme
├── pyproject.toml, uv.lock        # dependencies, pinned
├── streamlit_app.py               # app entry point
└── README.md
```

## Data

Everything the app and the notebooks need at run time is committed under
`data/precomputed/`, so a fresh clone runs offline. Generated caches
(`data/cache/`, `data/output/`) are not tracked.

- **Reservoir filling (NVE Magasinstatistikk).** A 1995–2026 snapshot,
  regenerated with `scripts/build_magasin_snapshot.py`. The app reads it before
  the live API, so the figures do not move under a running demo.
- **NVE Atlas.** The electricity (`Budomráder`) and precipitation (`NVE_Region`)
  layers are committed as shapefiles; `scripts/build_geojson.py` converts them
  into the GeoJSON the map page draws. The app itself ships no geometry code
  beyond reading those files.
- **ERA5 weather.** Hourly area means for the five price areas and three
  precipitation groups, from both the open-meteo archive API (`models=era5`) and
  the Copernicus Climate Data Store. The CDS caches are built in *parity mode*
  (every grid point rounded before averaging), so the two sources agree to
  0.017 K and precipitation is identical; the **Data source** control on the
  weather page switches between them.
- **Exchange rates (Norges Bank).** The `EXR` dataflow — NOK per unit of a base
  currency — as a committed EUR/USD slice from 2015, with a live refresh path for
  the rest.

The CDS licence is personal, so no key is shipped. The weather page's
*Advanced: bring your own CDS key* panel fetches one month with the visitor's own
key. The open-meteo quota (600 requests/minute, 5 000/hour, 10 000/day, weighted)
is documented in the CA3 notebook, which is why the caches are precomputed
rather than fetched per visit.

## Coordinate reference systems

Three systems, each at a fixed boundary: **EPSG:25833** for NVE's source data,
**EPSG:4326** for GeoJSON, open-meteo and figures, and **EPSG:3035** for the
equal-area sampling in the ERA5 precompute. `docs/CA3/crs.md` records where each
one is used and what the measured sampling bias is when it is got wrong.

## Forecast

`src/utils/forecast.py` builds a weekly reservoir-filling forecast from
Magasinstatistikk, with optional weather and exchange-rate covariates. Two
models are available — a lag regression and a River SNARIMAX — over a
parameterised horizon; the sweep that chose the default is in the CA4 notebook.
The default (156 weeks of reservoir history, no covariates) is the one with the
best 26-week backtest.

## Running locally

```bash
uv sync                                        # install the locked dependencies
env -u PYTHONPATH .venv/bin/python -m pytest   # tests, no network
.venv/bin/streamlit run streamlit_app.py       # the app
```

Notebooks are generated from their `.py` source with jupytext:

```bash
uv run jupytext --to ipynb notebooks/CA4/Proj-P4.py
```

Credentials (eg. MongoDB and ENTSO-E) are read through `src/utils/env.py`: from
`.secrets/secrets.toml` locally, or from the app's secrets settings when
deployed. They are never committed.

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. There is
no `requirements.txt`.

## Screencast

<details>
<summary>Watch Project Video</summary>

<video src="https://github.com/Kunii/IND320-hush/raw/refs/heads/work-p4/docs/docs/CA4/Proj-P4.mp4" controls></video>

[If nothing loads](https://github.com/Kunii/IND320-hush/raw/refs/heads/work-p4/docs/docs/CA4/Proj-P4.mp4)

</details>
