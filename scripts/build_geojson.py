"""Build the two GeoJSON files the map page ships.

The app cannot read ``data/cache`` — that directory is gitignored generated data,
so a fresh clone and the deployed app have no geometry. The tracked shapefiles in
``data/shapefiles/atlas_nve`` are the source; this script converts them once and
writes the result to ``data/precomputed/geojson``, which is committed.

Run from the repository root:

    env -u PYTHONPATH .venv/bin/python scripts/build_geojson.py

The output is EPSG:4326 (what Plotly's MapLibre traces expect) and keeps only the
attributes the page uses, so the committed files stay around 3.7 MB rather than
carrying NVE's internal bookkeeping columns.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

REPO_ROOT = Path(__file__).resolve().parents[1]
SHAPEFILES = REPO_ROOT / "data" / "shapefiles" / "atlas_nve"
OUTPUT_DIR = REPO_ROOT / "data" / "precomputed" / "geojson"

# Source layer → (committed file name, attributes the app reads).
LAYERS = {
    "Budområder/Budområder.shp": ("electricity_areas.geojson", ["budomr"]),
    "NVE_Region/NVE_Region.shp": ("precipitation_areas.geojson", ["REGION", "REGIONNAVN"]),
}


def main() -> int:
    """Convert each layer to EPSG:4326 GeoJSON and report the size written."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for relative, (name, attributes) in LAYERS.items():
        source = SHAPEFILES / relative
        frame = gpd.read_file(source)
        missing = [column for column in attributes if column not in frame.columns]
        if missing:
            raise SystemExit(f"{source.name} is missing {missing}")

        converted = frame.loc[:, [*attributes, "geometry"]].to_crs("EPSG:4326")
        if converted.crs.to_epsg() != 4326:
            raise SystemExit(f"{source.name} did not reproject to EPSG:4326")

        destination = OUTPUT_DIR / name
        converted.to_file(destination, driver="GeoJSON")
        size_mb = destination.stat().st_size / 1e6
        print(f"{name:<30} {len(converted):>2} features  {size_mb:6.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
