#!/usr/bin/env python3
"""
02_process.py — Process and clean the fetched irradiance data.

Computes:
  - Monthly averages of GHI, DNI, diffuse, temperature, humidity, cloud
  - Seasonal aggregates (Tamil Nadu seasons)
  - Clearness index (GHI / clearsky GHI)
  - Peak sun hours per day
  - Day length (approximate for lat 10.75°N)
  - Hourly average profiles from PVGIS TMY data

Outputs processed CSVs to /data.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent / "data"
NASA_CSV = DATA_DIR / "nasa_power_daily.csv"
PVGIS_CSV = DATA_DIR / "pvgis_hourly.csv"

# Outputs
MONTHLY_CSV = DATA_DIR / "monthly_aggregates.csv"
SEASONAL_CSV = DATA_DIR / "seasonal_aggregates.csv"
HOURLY_PROFILE_CSV = DATA_DIR / "hourly_profile.csv"
DAILY_PROCESSED_CSV = DATA_DIR / "daily_processed.csv"

# Tamil Nadu seasons (meteorological)
# Pre-monsoon (summer): Mar–May
# SW Monsoon: Jun–Sep
# NE Monsoon: Oct–Dec
# Winter: Jan–Feb
SEASON_MAP = {
    1: "Winter", 2: "Winter",
    3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
    6: "SW Monsoon", 7: "SW Monsoon", 8: "SW Monsoon", 9: "SW Monsoon",
    10: "NE Monsoon", 11: "NE Monsoon", 12: "NE Monsoon",
}
SEASON_ORDER = ["Winter", "Pre-monsoon", "SW Monsoon", "NE Monsoon"]


def approximate_day_length(doy, lat=10.7562):
    """Approx day length in hours for a given day-of-year and latitude."""
    # Solar declination
    decl = 23.45 * np.sin(np.deg2rad((360 / 365) * (doy - 81)))
    # Hour angle at sunrise/sunset
    lat_rad = np.deg2rad(lat)
    ha = np.arccos(-np.tan(lat_rad) * np.tan(np.deg2rad(decl)))
    return (2 * np.rad2deg(ha)) / 15  # hours


def process_daily(df):
    """Add derived columns to daily dataframe."""
    print("\n[Processing] Daily data ...")

    # Parse date
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Drop rows with missing GHI
    df = df.dropna(subset=["ghi_kwh_m2_day"])

    # Derived columns
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    df["season"] = df["month"].map(SEASON_MAP)

    # Clearness index: GHI / clearsky GHI (clip to [0, 1])
    df["clearness_index"] = df["ghi_kwh_m2_day"] / df["clearsky_ghi_kwh_m2_day"]
    df["clearness_index"] = df["clearness_index"].clip(0, 1)

    # Peak sun hours: GHI (kWh/m²/day) ÷ 1 kW/m² = hours of equivalent full sun
    df["peak_sun_hours"] = df["ghi_kwh_m2_day"]  # since 1 kWh/m²/day = 1 PSH

    # Day length (hours)
    df["day_length_hrs"] = df["doy"].apply(approximate_day_length)

    # Any daily GHI spike above 8 kWh/m² is suspect for this latitude — flag
    n_suspect = (df["ghi_kwh_m2_day"] > 8).sum()
    if n_suspect:
        print(f"  ⚠ Flagged {n_suspect} days with GHI > 8 kWh/m² (possible sensor error)")

    print(f"  Daily rows after cleaning: {len(df)}")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Mean GHI: {df['ghi_kwh_m2_day'].mean():.3f} kWh/m²/day")
    print(f"  Mean clearness index: {df['clearness_index'].mean():.3f}")

    df.to_csv(DAILY_PROCESSED_CSV, index=False)
    print(f"  → Saved: {DAILY_PROCESSED_CSV}")
    return df


def compute_monthly(df):
    """Compute monthly aggregates."""
    print("\n[Processing] Monthly aggregates ...")
    monthly = df.groupby(["year", "month"]).agg(
        ghi_mean=("ghi_kwh_m2_day", "mean"),
        ghi_std=("ghi_kwh_m2_day", "std"),
        ghi_total=("ghi_kwh_m2_day", "sum"),
        dni_mean=("dni_kwh_m2_day", "mean"),
        diffuse_mean=("diffuse_kwh_m2_day", "mean"),
        temp_mean=("temp_c", "mean"),
        rh_mean=("rh_pct", "mean"),
        cloud_mean=("cloud_amt_pct", "mean"),
        clearness_index_mean=("clearness_index", "mean"),
        peak_sun_hours_mean=("peak_sun_hours", "mean"),
        day_count=("date", "count"),
    ).reset_index()

    # Also overall monthly climatology (across all years)
    monthly_clim = monthly.groupby("month").agg(
        ghi_mean=("ghi_mean", "mean"),
        ghi_std=("ghi_mean", "std"),
        temp_mean=("temp_mean", "mean"),
        cloud_mean=("cloud_mean", "mean"),
        clearness_index_mean=("clearness_index_mean", "mean"),
        peak_sun_hours_mean=("peak_sun_hours_mean", "mean"),
    ).reset_index()
    monthly_clim["season"] = monthly_clim["month"].map(SEASON_MAP)

    monthly.to_csv(MONTHLY_CSV, index=False)
    print(f"  → Saved: {MONTHLY_CSV}")
    print(f"  Top-3 months by GHI:\n{monthly_clim.nlargest(3, 'ghi_mean')[['month','ghi_mean']].to_string(index=False)}")
    return monthly, monthly_clim


def compute_seasonal(df):
    """Compute seasonal aggregates."""
    print("\n[Processing] Seasonal aggregates ...")
    seasonal = df.groupby("season").agg(
        ghi_mean=("ghi_kwh_m2_day", "mean"),
        ghi_std=("ghi_kwh_m2_day", "std"),
        dni_mean=("dni_kwh_m2_day", "mean"),
        diffuse_mean=("diffuse_kwh_m2_day", "mean"),
        temp_mean=("temp_c", "mean"),
        rh_mean=("rh_pct", "mean"),
        cloud_mean=("cloud_amt_pct", "mean"),
        clearness_index_mean=("clearness_index", "mean"),
        peak_sun_hours_mean=("peak_sun_hours", "mean"),
    ).reset_index()

    # Order seasons
    seasonal["season"] = pd.Categorical(seasonal["season"], categories=SEASON_ORDER, ordered=True)
    seasonal = seasonal.sort_values("season")

    seasonal.to_csv(SEASONAL_CSV, index=False)
    print(f"  → Saved: {SEASONAL_CSV}")
    for _, row in seasonal.iterrows():
        print(f"    {row['season']:15s}: GHI={row['ghi_mean']:.2f}, temp={row['temp_mean']:.1f}°C")
    return seasonal


def process_pvgis_hourly():
    """Process PVGIS hourly TMY data into hourly profiles."""
    print("\n[Processing] PVGIS hourly data ...")
    if not PVGIS_CSV.exists():
        print(f"  ⚠ PVGIS CSV not found at {PVGIS_CSV}, skipping.")
        return None

    df = pd.read_csv(PVGIS_CSV, parse_dates=["datetime"])
    # PVGIS times are UTC; convert to IST (UTC+5:30) for local-time analysis
    df["datetime_ist"] = df["datetime"] + pd.Timedelta(hours=5, minutes=30)
    df["hour"] = df["datetime_ist"].dt.hour
    df["month"] = df["datetime_ist"].dt.month

    # Hourly average irradiance by hour-of-day and month
    avail_cols = ["ghi_w_m2", "temp_c"]
    if "beam_w_m2" in df.columns:
        avail_cols.append("beam_w_m2")
    if "diffuse_w_m2" in df.columns:
        avail_cols.append("diffuse_w_m2")

    hourly_profile = df.groupby(["month", "hour"])[avail_cols].mean().reset_index()
    hourly_profile = hourly_profile.rename(columns={
        "ghi_w_m2": "ghi_mean",
        "temp_c": "temp_mean",
        "beam_w_m2": "beam_mean",
        "diffuse_w_m2": "diffuse_mean",
    })

    hourly_profile.to_csv(HOURLY_PROFILE_CSV, index=False)
    print(f"  → Saved: {HOURLY_PROFILE_CSV}  ({len(hourly_profile)} rows)")

    # Peak hour per month
    peak_hours = hourly_profile.loc[
        hourly_profile.groupby("month")["ghi_mean"].idxmax()
    ][["month", "hour", "ghi_mean"]]
    print("  Peak irradiance hour per month:")
    for _, r in peak_hours.iterrows():
        print(f"    Month {int(r['month']):2d}: hour {int(r['hour']):02d}:00 — {r['ghi_mean']:.0f} W/m²")

    return hourly_profile


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("02_process.py — Processing irradiance data")
    print("=" * 60)

    # Load NASA daily data
    if not NASA_CSV.exists():
        raise FileNotFoundError(f"NASA CSV not found: {NASA_CSV}. Run 01_fetch_data.py first.")
    df = pd.read_csv(NASA_CSV)

    # Step 1: Clean & derive daily
    df = process_daily(df)

    # Step 2: Monthly aggregates
    monthly, monthly_clim = compute_monthly(df)

    # Step 3: Seasonal aggregates
    seasonal = compute_seasonal(df)

    # Step 4: PVGIS hourly profiles
    hourly = process_pvgis_hourly()

    print("\n✅ Processing complete.")


if __name__ == "__main__":
    main()
