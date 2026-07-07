# Panjapur Solar Irradiance Analysis

**Saranathan College of Engineering, Trichy, Tamil Nadu, India**
(10.7562°N, 78.6512°E)

Solar irradiance feasibility study using NASA POWER satellite data (2005–2026)
and PVGIS ERA5 typical meteorological year data. Analyzes seasonal patterns,
forecasts GHI, models PV yield, and identifies optimal panel tilt for the
campus location.

## Quick Start

```bash
python -m venv venv && source venv/bin/activate
pip install pandas requests matplotlib seaborn scikit-learn prophet statsmodels
python run_all.py
```

## Results at a Glance

| Metric | Value |
|--------|-------|
| Mean daily GHI | 5.49 kWh/m²/day |
| Best month | April — 6.47 kWh/m²/day |
| Best season | Pre-monsoon (Mar–May) — 6.27 kWh/m²/day |
| Lowest season | NE Monsoon (Oct–Dec) — 4.47 kWh/m²/day |
| Optimal tilt | 15° → 11,146 kWh/year (30 m², 20% η) |
| Forecast R² | 0.808 (RandomForest) |

## Pipeline

| Stage | Script | Purpose |
|-------|--------|---------|
| 1 | `01_fetch_data.py` | NASA POWER + PVGIS API → CSV |
| 2 | `02_process.py` | Clean, aggregate, derive features |
| 3 | `03_visualize.py` | 6 analysis charts (matplotlib/seaborn) |
| 4 | `04_models.py` | Prophet forecast + RF regression + PV yield |

See `report.md` for the full written analysis.
