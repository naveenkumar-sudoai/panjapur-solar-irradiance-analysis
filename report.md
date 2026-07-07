# Solar Irradiance Analysis — Panjapur (Saranathan College of Engineering)

**Location:** Panjapur, Trichy, Tamil Nadu, India  
**Coordinates:** 10.7562°N, 78.6512°E  
**Data period:** 2005-01-01 to 2026-07-02 (NASA POWER daily) + PVGIS ERA5 TMY hourly  
**Date of analysis:** July 2026

---

## 1. Executive Summary

This study analyzes solar irradiance potential at the Saranathan College campus
in Panjapur, near Trichy, Tamil Nadu. Daily Global Horizontal Irradiance (GHI)
data from NASA POWER (7,852 daily records, 2005–2026) and hourly typical
meteorological year data from PVGIS ERA5 (140,256 hourly records) were processed
to identify seasonal patterns, optimal panel tilt angles, and forecasted output.

### Key Findings

| Metric | Value |
|--------|-------|
| Mean daily GHI | 5.49 kWh/m²/day |
| Mean clearness index | 0.84 |
| Top month (GHI) | April — 6.47 kWh/m²/day |
| Lowest season | NE Monsoon (Oct–Dec) — 4.47 kWh/m²/day |
| Best season | Pre-monsoon (Mar–May) — 6.27 kWh/m²/day |
| Peak solar hour | 11:00–12:00 IST (908 W/m² in April) |
| Optimal tilt angle | 15° (11,146 kWh/year for 30 m², 20% efficiency) |
| Forecast model R² | 0.808 (RandomForest) |
| Forecast MAE | 0.38 kWh/m²/day |

---

## 2. Data Sources

| Source | Resolution | Parameters | Records |
|--------|-----------|------------|---------|
| NASA POWER | Daily | GHI, clearsky GHI, DNI, diffuse, T2M, RH2M, cloud amount | 7,852 |
| PVGIS ERA5 | Hourly (TMY) | GHI, temperature | 140,256 |

Note: PVGIS SARAH3 is unavailable for India; ERA5 (global reanalysis) was used
instead. ERA5 does not provide separate beam/diffuse components for all
locations, so the hourly analysis uses GHI only.

---

## 3. Seasonal Irradiance Patterns (Tamil Nadu Context)

Tamil Nadu experiences four meteorological seasons. Measured values from the data:

| Season | Months | Mean GHI (kWh/m²/day) | Mean Temp (°C) |
|--------|--------|-----------------------|-----------------|
| Winter | Jan–Feb | 5.45 | 24.6 |
| Pre-monsoon | Mar–May | **6.27** | 30.2 |
| SW Monsoon | Jun–Sep | 5.65 | 28.8 |
| NE Monsoon | Oct–Dec | **4.47** | 25.2 |

### 3.1 Pre-monsoon (March–May) — ☀ Highest Irradiance
- Clear skies dominate before the onset of the southwest monsoon
- April peaks at 6.47 kWh/m²/day, March at 6.38 kWh/m²/day
- High clearness index, low cloud cover
- **Best period for solar generation** — 14% above annual mean

### 3.2 SW Monsoon (June–September) — ⛅ Moderate
- Tamil Nadu lies in the rain shadow of the Western Ghats, so irradiance
  remains surprisingly good (5.65 kWh/m²/day)
- Afternoon cumulus buildup can reduce direct beam, but diffuse component
  partially compensates
- July–August are the cloudiest months in this season

### 3.3 NE Monsoon (October–December) — 🌧 Lowest Irradiance
- The retreating monsoon brings heavy rainfall to Tamil Nadu's east coast
- GHI drops to 4.47 kWh/m²/day — **19% below annual mean**
- November is typically the wettest month
- Battery sizing should account for 20–30% lower output in this period

### 3.4 Winter (January–February) — ☀ Good
- Clear, dry conditions return after the NE monsoon
- GHI recovers to 5.45 kWh/m²/day
- Cooler temperatures (mean 24.6°C) slightly improve panel efficiency vs summer

### Best Hours of Day for Panel Output
From the PVGIS hourly heatmap (`plots/03_hour_month_heatmap.png`):
- **Peak window:** 10:00–14:00 IST year-round
- **April at 11:00 IST** is the single highest hour: 908 W/m²
- Morning hours (8:00–10:00) are stronger in pre-monsoon; afternoons
  (14:00–16:00) hold up better during SW monsoon due to diffuse radiation

---

## 4. Plots Reference

| # | Plot | File |
|---|------|------|
| 1 | Monthly average GHI bar chart with ±1σ error bars | `plots/01_monthly_ghi.png` |
| 2 | Daily GHI time series (2005–2026) with 30-day rolling mean | `plots/02_daily_ghi_timeseries.png` |
| 3 | Hour×Month irradiance heatmap (PVGIS TMY) | `plots/03_hour_month_heatmap.png` |
| 4 | Peak Sun Hours per month bar chart | `plots/04_peak_sun_hours.png` |
| 5 | Seasonal box plots of daily GHI | `plots/05_seasonal_boxplots.png` |
| 6 | Clearness index distribution by season | `plots/06_clearness_index.png` |
| 7 | Prophet GHI forecast — next 365 days with 95% CI | `plots/07_prophet_forecast.png` |
| 8 | RandomForest feature importance | `plots/08_feature_importance.png` |
| 9 | Predicted vs Actual GHI (hexbin) | `plots/09_predicted_vs_actual.png` |
| 10 | Annual PV yield by tilt angle (0°–25°) | `plots/10_pv_yield_by_tilt.png` |
| 11 | Monthly PV yield profile at optimal tilt | `plots/11_monthly_yield_profile.png` |

---

## 5. Model Results

### 5.1 Time-Series Forecast (Prophet)
- Fitted on 7,852 daily GHI observations (2005–2026)
- Yearly seasonality modeled; 365-day forecast output
- Captures the strong annual monsoon-driven cycle
- Forecast CSV: `models/forecast_365days.csv`
- Trained model: `models/prophet_model.pkl`

### 5.2 Regression Model (RandomForest)
**Performance:**
- **R² = 0.808** — model explains 81% of daily GHI variance
- **MAE = 0.38 kWh/m²/day** — average prediction error under 0.4 kWh/m²
- **RMSE = 0.52 kWh/m²/day**

**Feature Importance:**
| Feature | Importance |
|---------|-----------|
| Relative Humidity (RH) | 0.444 |
| Cloud Amount | 0.378 |
| Temperature | 0.090 |
| Day of Year | 0.089 |

Relative humidity and cloud amount together account for 82% of predictive power —
physically consistent, as both directly indicate atmospheric attenuation.
Temperature and day-of-year (seasonal position) are secondary.

### 5.3 PV Yield Estimation
**System configuration** (configurable in `04_models.py`):
- Panel area: 30 m² | Efficiency: 20% | System losses: 14%

**Annual yield by tilt angle:**
| Tilt | Annual Yield (kWh) | Daily Avg (kWh) |
|------|---------------------|------------------|
| 0° | 10,342 | 28.3 |
| 10° | 11,138 | 30.5 |
| **15°** ⭐ | **11,146** | **30.5** |
| 20° | 11,094 | 30.4 |
| 25° | 10,984 | 30.1 |

**Recommended tilt: 15°** — yields ~8% more annually than flat-mount (0°).
Gains from tilting are modest at this equatorial latitude (10.75°N). Tilting
beyond 15° starts to reduce output as the panel faces away from the high
zenith sun.

---

## 6. Recommendations

1. **Panel orientation:** South-facing at **15° tilt** for fixed-mount systems;
   flat-mount (0°) is acceptable with only ~8% penalty
2. **Sizing buffer:** Add 20–30% capacity margin for NE monsoon months
   (Oct–Dec) when output drops to ~4.5 kWh/m²/day
3. **Cleaning schedule:** Late February (before peak irradiance season) and
   late December (after NE monsoon dust/rain)
4. **Monitoring:** Track clearness index — sustained drops below seasonal norms
   indicate soiling or equipment faults
5. **Battery sizing:** Design storage for 1–2 days of autonomy in pre-monsoon
   (highest yield), 2–3 days in NE monsoon (lowest yield + rain)

---

## 7. Limitations

- NASA POWER is satellite-derived (CERES/FLASHFlux) with ~10–15% uncertainty
  vs ground-based pyranometers
- PVGIS ERA5 TMY is a "typical" year from reanalysis, not measured irradiance
- PV yield model uses simplified isotropic diffuse sky; for detailed system
  design, use PVsyst or NREL SAM with full TMY weather files
- Prophet forecast does not account for long-term climate change trends
- No ground-truth measurements available for this specific site

---

## 8. File Inventory

```
panjapur_solar_study/
├── venv/                          # Python virtual environment
├── data/
│   ├── nasa_power_raw.json        # Raw NASA POWER API response
│   ├── nasa_power_daily.csv       # Cleaned daily data (7852 rows)
│   ├── pvgis_tmy_raw.json         # Raw PVGIS ERA5 API response
│   ├── pvgis_hourly.csv           # Cleaned hourly TMY (140256 rows)
│   ├── daily_processed.csv        # Processed daily with derived columns
│   ├── monthly_aggregates.csv     # Monthly climatology
│   ├── seasonal_aggregates.csv    # Seasonal means
│   └── hourly_profile.csv         # Hour-of-day × month profile
├── plots/                         # 11 generated PNG charts
├── models/
│   ├── prophet_model.pkl          # Trained Prophet forecaster
│   ├── forecast_365days.csv       # 365-day GHI forecast
│   ├── rf_regression.pkl          # Trained RandomForest model
│   └── pv_yield_by_tilt.csv       # Yield comparison by tilt angle
├── notebooks/                     # For exploratory work (empty)
├── 01_fetch_data.py               # Data collection script
├── 02_process.py                  # Processing & aggregation script
├── 03_visualize.py                # Visualization script
├── 04_models.py                   # ML models & PV yield estimator
├── run_all.py                     # Pipeline orchestrator
└── report.md                      # This report
```

---

*Generated by `run_all.py` pipeline. Run order: 01_fetch_data.py →
02_process.py → 03_visualize.py → 04_models.py*
