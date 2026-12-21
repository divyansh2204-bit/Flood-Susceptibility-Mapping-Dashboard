# Flood Susceptibility Mapping Dashboard

Interactive maps and charts of flood susceptibility along the Narmada near Jabalpur, India, checked against the
August 2024 flood seen by Sentinel-1 radar. It compares a GIS-AHP weighted overlay with logistic regression, random
forest and XGBoost models tested by spatial block cross-validation.

**This is a historical susceptibility analysis, not a forecast.** Scores are relative and uncalibrated.

## Pages

| Page | Shows |
|---|---|
| Overview | The question, the study area and the main results |
| Interactive map | Flood extent, susceptibility and factor layers; click a cell for its values |
| Model comparison | Spatial cross-validation, ROC and success-rate curves, spatial against random validation |
| What drives flooding | SHAP shares and AHP weights, the cropland caveat, the wetness-index correction |
| Exposure | Built-up land and cropland by zone, and statistics around three ghats |
| Method, data and limitations | How it was done, credits and limits |

## Run it

Needs Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Tests: `.venv/bin/pip install pytest`, then `.venv/bin/python -m pytest`.

On Streamlit Community Cloud, choose branch `main`, main file `app.py` and Python 3.12.

## How it is organised

- `app.py` sets up navigation; the pages are in `views/`.
- `mapview.py` builds the map, `charts.py` the charts, and `loaders.py` reads the files.
- `assets/` holds the exported layers (PNG with a JSON sidecar), vectors, per-cell values and result tables. Every result
  the app shows is read or computed from these files.
- `scripts/export_layers.py` rebuilds `assets/` from the original analysis folder, which is not public. It needs rasterio,
  geopandas, scikit-learn and pillow, which the app does not.

## Main limitations

- Only the northern, radar-covered part of the study area is analysed.
- Some flooded cropland may be standing water in paddy fields.
- The analysis covers one flood event, with labels from radar rather than field survey.

## Data credits

Contains modified Copernicus Sentinel data (Sentinel-1, Sentinel-2). ESA WorldCover 2021 (CC BY 4.0). River lines
© OpenStreetMap contributors (ODbL). SRTM (NASA/USGS). CHIRPS (Climate Hazards Center, UC Santa Barbara). JRC Global
Surface Water. Base maps © OpenStreetMap contributors.
