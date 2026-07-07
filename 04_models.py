#!/usr/bin/env python3
"""
04_models.py — ML models and PV yield estimation.

1. Time-series forecast: Prophet (fallback SARIMA) on daily GHI,
   forecast next 365 days, plot forecast with confidence interval.
2. Regression: RandomForest predicting daily GHI from day-of-year,
   temperature, humidity, cloud amount — feature importance, R², MAE.
3. PV yield estimator: configurable panel area/efficiency/tilt;
   tests 3–4 tilt angles and reports best annual yield.

Outputs to /models: trained models, forecast CSV, yield CSV, plots.
"""

import os
import sys
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ───────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"

DAILY_CSV = DATA_DIR / "daily_processed.csv"
HOURLY_PROFILE_CSV = DATA_DIR / "hourly_profile.csv"

# ── PV System Configuration (configurable) ────────────────────────────────────
PANEL_AREA_M2 = 30.0         # total panel area in m²
PANEL_EFFICIENCY = 0.20      # 20% module efficiency
SYSTEM_LOSSES = 0.14         # 14% system losses (wiring, inverter, soiling, etc.)
TILT_ANGLES = [0, 10, 15, 20, 25]  # tilt angles to test (°)
LATITUDE = 10.7562           # Panjapur latitude

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight"})
sns.set_style("whitegrid")


def ensure_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ── 1. TIME-SERIES FORECAST ──────────────────────────────────────────────────

def forecast_prophet(df):
    """Forecast daily GHI using Facebook Prophet."""
    from prophet import Prophet

    # Prophet needs columns: ds (date), y (value)
    pdf = df[["date", "ghi_kwh_m2_day"]].copy()
    pdf.columns = ["ds", "y"]
    pdf = pdf.dropna(subset=["y"])

    print(f"  Training Prophet on {len(pdf)} daily observations ...")
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
    )
    model.fit(pdf)

    # Save model
    with open(MODELS_DIR / "prophet_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Forecast next 365 days
    future = model.make_future_dataframe(periods=365)
    forecast = model.predict(future)

    # Save forecast CSV
    forecast_out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(365).copy()
    forecast_out.columns = ["date", "ghi_forecast", "ghi_lower", "ghi_upper"]
    forecast_out.to_csv(MODELS_DIR / "forecast_365days.csv", index=False)
    print(f"  → Forecast CSV: {MODELS_DIR / 'forecast_365days.csv'}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(pdf["ds"], pdf["y"], alpha=0.25, color="steelblue", linewidth=0.3,
            label="Observed daily GHI")
    ax.plot(forecast["ds"], forecast["yhat"], color="darkorange", linewidth=1.2,
            label="Prophet forecast")
    ax.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"],
                    color="darkorange", alpha=0.15, label="95% CI")
    ax.axvline(x=pdf["ds"].max(), color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Date")
    ax.set_ylabel("GHI (kWh/m²/day)")
    ax.set_title("Panjapur — Daily GHI Forecast (Prophet)\nNext 365 Days with 95% Confidence Interval")
    ax.legend(fontsize=8)

    fig.tight_layout()
    path = PLOTS_DIR / "07_prophet_forecast.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → Plot: {path}")

    return forecast


def forecast_sarima(df):
    """Fallback: SARIMA forecast if Prophet unavailable."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    print("  Using SARIMA fallback (Prophet not available) ...")
    series = df.set_index("date")["ghi_kwh_m2_day"].dropna()
    # Use last 4 years for speed; monthly resample for stability
    monthly = series.resample("ME").mean().dropna()

    model = SARIMAX(monthly, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)

    # Forecast 12 months
    fcast = fit.get_forecast(steps=12)
    fcast_mean = fcast.predicted_mean
    fcast_ci = fcast.conf_int()

    # Save
    fcast_df = pd.DataFrame({
        "month": fcast_mean.index,
        "ghi_forecast": fcast_mean.values,
        "ghi_lower": fcast_ci.iloc[:, 0].values,
        "ghi_upper": fcast_ci.iloc[:, 1].values,
    })
    fcast_df.to_csv(MODELS_DIR / "forecast_sarima_12months.csv", index=False)
    print(f"  → Forecast CSV: {MODELS_DIR / 'forecast_sarima_12months.csv'}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(monthly.index, monthly.values, color="steelblue", linewidth=1.2,
            label="Monthly mean GHI")
    ax.plot(fcast_mean.index, fcast_mean.values, color="darkorange", linewidth=1.2,
            marker="o", label="SARIMA forecast")
    ax.fill_between(fcast_mean.index, fcast_ci.iloc[:, 0], fcast_ci.iloc[:, 1],
                    color="darkorange", alpha=0.15, label="95% CI")
    ax.set_xlabel("Date")
    ax.set_ylabel("GHI (kWh/m²/day)")
    ax.set_title("Panjapur — Monthly GHI Forecast (SARIMA)\nNext 12 Months")
    ax.legend(fontsize=8)

    fig.tight_layout()
    path = PLOTS_DIR / "07_sarima_forecast.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → Plot: {path}")


def run_forecast(df):
    """Run time-series forecast — try Prophet, fall back to SARIMA."""
    print("\n[1/3] Time-series forecast ...")
    try:
        forecast_prophet(df)
    except ImportError:
        print("  Prophet not installed. Install with: pip install prophet")
        print("  Falling back to SARIMA (statsmodels) ...")
        try:
            forecast_sarima(df)
        except Exception as e:
            print(f"  ⚠ SARIMA also failed: {e}")
    except Exception as e:
        print(f"  ⚠ Prophet error: {e}")
        try:
            forecast_sarima(df)
        except Exception as e2:
            print(f"  ⚠ SARIMA fallback also failed: {e2}")


# ── 2. REGRESSION MODEL ─────────────────────────────────────────────────────

def run_regression(df):
    """RandomForest regression: predict GHI from day-of-year, temp, RH, cloud."""
    print("\n[2/3] Regression model (RandomForest) ...")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    # Features
    feature_cols = ["doy", "temp_c", "rh_pct", "cloud_amt_pct"]
    df_model = df[["ghi_kwh_m2_day"] + feature_cols].dropna()

    X = df_model[feature_cols]
    y = df_model["ghi_kwh_m2_day"]

    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"  R² = {r2:.4f}")
    print(f"  MAE = {mae:.4f} kWh/m²/day")
    print(f"  RMSE = {rmse:.4f} kWh/m²/day")

    # Feature importance
    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("  Feature importance:")
    for _, row in importance.iterrows():
        print(f"    {row['feature']:20s}: {row['importance']:.4f}")

    # Save model
    with open(MODELS_DIR / "rf_regression.pkl", "wb") as f:
        pickle.dump(rf, f)

    # Plot: feature importance
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(importance["feature"], importance["importance"],
                   color="steelblue", edgecolor="white")
    ax.set_xlabel("Importance")
    ax.set_title("Panjapur — GHI Prediction Feature Importance (RandomForest)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "08_feature_importance.png")
    plt.close(fig)

    # Plot: predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.hexbin(y_test, y_pred, gridsize=40, cmap="YlOrRd", mincnt=1)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "k--", linewidth=0.8)
    ax.set_xlabel("Actual GHI (kWh/m²/day)")
    ax.set_ylabel("Predicted GHI (kWh/m²/day)")
    ax.set_title(f"Panjapur — RandomForest GHI Prediction\nR²={r2:.3f}, MAE={mae:.3f}")
    cbar = plt.colorbar(ax.collections[0], ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "09_predicted_vs_actual.png")
    plt.close(fig)

    print(f"  → Plots: 08_feature_importance.png, 09_predicted_vs_actual.png")
    return rf, {"r2": r2, "mae": mae, "rmse": rmse}


# ── 3. PV YIELD ESTIMATOR ────────────────────────────────────────────────────

def estimate_poa_irradiance(ghi, dni, diffuse, tilt, lat=LATITUDE, doy=180):
    """
    Estimate Plane-of-Array (POA) irradiance for a given tilt.
    Uses a simple isotropic diffuse model.

    For latitude ~10.75°N, assuming south-facing (azimuth=0 in northern hemisphere).
    """
    # Solar declination (approximate for the doy)
    decl = 23.45 * np.sin(np.deg2rad((360 / 365) * (doy - 81)))

    # For a horizontal panel (tilt=0), POA ≈ GHI
    if tilt == 0:
        return ghi

    # Simplified POA: GHI adjusted by tilt factor
    # cos(incidence) ≈ cos(tilt - (lat-decl)) at solar noon
    noon_zenith = np.abs(lat - decl)
    tilt_factor = np.cos(np.deg2rad(tilt - noon_zenith))
    tilt_factor = max(tilt_factor, 0.1)

    # Beam on tilted surface ≈ DNI * cos(incidence), diffuse ≈ GHI_diff * (1+cos(tilt))/2
    beam_on_tilt = dni * tilt_factor
    diffuse_on_tilt = diffuse * (1 + np.cos(np.deg2rad(tilt))) / 2

    # Ground-reflected (albedo ~0.2)
    ground_reflected = ghi * 0.2 * (1 - np.cos(np.deg2rad(tilt))) / 2

    poa = beam_on_tilt + diffuse_on_tilt + ground_reflected
    return max(poa, 0)


def compute_daily_yield(df, tilt, panel_area=PANEL_AREA_M2, efficiency=PANEL_EFFICIENCY,
                         losses=SYSTEM_LOSSES):
    """Compute estimated daily kWh yield for a given tilt angle."""
    dni_col = "dni_kwh_m2_day" in df.columns
    diff_col = "diffuse_kwh_m2_day" in df.columns

    yields = []
    for _, row in df.iterrows():
        ghi = row["ghi_kwh_m2_day"]
        # Fall back to estimated split if DNI/diffuse missing or NaN
        dni_val = row["dni_kwh_m2_day"] if dni_col and not pd.isna(row["dni_kwh_m2_day"]) else ghi * 0.7
        diff_val = row["diffuse_kwh_m2_day"] if diff_col and not pd.isna(row["diffuse_kwh_m2_day"]) else ghi * 0.3

        poa = estimate_poa_irradiance(
            ghi=ghi, dni=dni_val, diffuse=diff_val,
            tilt=tilt, doy=row["doy"],
        )
        daily_kwh = poa * panel_area * efficiency * (1 - losses)
        yields.append(daily_kwh)
    return np.array(yields)


def run_pv_yield(df):
    """Estimate PV yield for multiple tilt angles and find the best."""
    print("\n[3/3] PV yield estimation ...")
    print(f"  Panel area: {PANEL_AREA_M2} m²")
    print(f"  Panel efficiency: {PANEL_EFFICIENCY * 100:.0f}%")
    print(f"  System losses: {SYSTEM_LOSSES * 100:.0f}%")

    results = []
    for tilt in TILT_ANGLES:
        daily_yields = compute_daily_yield(df, tilt)
        annual_kwh = daily_yields.sum() / (df["date"].nunique() / 365.25)  # scale to annual
        monthly = df.copy()
        monthly["yield_kwh"] = daily_yields
        monthly_agg = monthly.groupby("month")["yield_kwh"].mean()

        results.append({
            "tilt_deg": tilt,
            "annual_kwh_per_m2": annual_kwh / PANEL_AREA_M2,
            "annual_kwh_total": annual_kwh,
            "mean_daily_kwh": daily_yields.mean(),
            "monthly_kwh": monthly_agg.values,
        })
        print(f"  Tilt {tilt:3d}°: {annual_kwh:,.0f} kWh/year  ({annual_kwh/365:,.1f} kWh/day avg)")

    # Best tilt
    best = max(results, key=lambda r: r["annual_kwh_total"])
    print(f"\n  ★ Best tilt: {best['tilt_deg']}° → {best['annual_kwh_total']:,.0f} kWh/year")

    # Save yield CSV
    yield_df = pd.DataFrame({
        "tilt_deg": [r["tilt_deg"] for r in results],
        "annual_kwh_total": [r["annual_kwh_total"] for r in results],
        "annual_kwh_per_m2": [r["annual_kwh_per_m2"] for r in results],
        "mean_daily_kwh": [r["mean_daily_kwh"] for r in results],
    })
    yield_df.to_csv(MODELS_DIR / "pv_yield_by_tilt.csv", index=False)
    print(f"  → Saved: {MODELS_DIR / 'pv_yield_by_tilt.csv'}")

    # Plot: annual yield by tilt
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["steelblue" if r["tilt_deg"] != best["tilt_deg"] else "darkorange"
              for r in results]
    bars = ax.bar([str(r["tilt_deg"]) + "°" for r in results],
                  [r["annual_kwh_total"] for r in results],
                  color=colors, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Tilt Angle")
    ax.set_ylabel("Annual Yield (kWh)")
    ax.set_title(f"Panjapur — Estimated Annual PV Yield by Tilt Angle\n"
                 f"Area={PANEL_AREA_M2} m², η={PANEL_EFFICIENCY*100:.0f}%, "
                 f"Losses={SYSTEM_LOSSES*100:.0f}%")

    for bar, r in zip(bars, results):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{r['annual_kwh_total']:,.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    fig.tight_layout()
    path = PLOTS_DIR / "10_pv_yield_by_tilt.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → Plot: {path}")

    # Plot: monthly yield profile for best tilt
    fig, ax = plt.subplots(figsize=(10, 5))
    best_monthly = best["monthly_kwh"]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.bar(range(1, 13), best_monthly, color="darkorange", edgecolor="white")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.set_ylabel("Mean Daily Yield (kWh)")
    ax.set_title(f"Panjapur — Monthly PV Yield Profile (Tilt = {best['tilt_deg']}°)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "11_monthly_yield_profile.png")
    plt.close(fig)
    print(f"  → Plot: {PLOTS_DIR / '11_monthly_yield_profile.png'}")

    return results, best


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("04_models.py — ML Models & PV Yield")
    print("=" * 60)
    ensure_dir()

    if not DAILY_CSV.exists():
        raise FileNotFoundError(f"Missing {DAILY_CSV}. Run 02_process.py first.")

    df = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    print(f"Loaded {len(df)} daily records")

    # 1. Forecast
    run_forecast(df)

    # 2. Regression
    run_regression(df)

    # 3. PV Yield
    run_pv_yield(df)

    print(f"\n✅ Models complete. Outputs in {MODELS_DIR}/ and {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
