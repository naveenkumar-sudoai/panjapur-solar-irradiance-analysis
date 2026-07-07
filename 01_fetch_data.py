#!/usr/bin/env python3
"""
01_fetch_data.py — Fetch solar irradiance data for Panjapur (Saranathan College area).

Sources:
  1. NASA POWER API — daily data from 2005-01-01 to present
     Parameters: GHI, clearsky GHI, DNI, diffuse, T2M, RH2M, CLOUD_AMT
  2. PVGIS SeriesCalc API — hourly typical meteorological year (TMY) data

Caches responses in /data so re-runs skip the download.
"""

import json
import time
import os
from datetime import datetime, date
from pathlib import Path

import requests
import pandas as pd

# ── Configuration ────────────────────────────────────────────────────────────
LAT = 10.7562
LON = 78.6512
START_DATE = "2005-01-01"
END_DATE = date.today().strftime("%Y-%m-%d")  # up to today

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_NASA_JSON = DATA_DIR / "nasa_power_raw.json"
CLEAN_NASA_CSV = DATA_DIR / "nasa_power_daily.csv"
RAW_PVGIS_JSON = DATA_DIR / "pvgis_tmy_raw.json"
CLEAN_PVGIS_CSV = DATA_DIR / "pvgis_hourly.csv"

NASA_BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PVGIS_BASE_URL = "https://re.jrc.ec.europa.eu/api/seriescalc"

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds

# ── Helpers ──────────────────────────────────────────────────────────────────

def fetch_with_retry(url, params, description, raw_path, max_retries=MAX_RETRIES):
    """Fetch from URL with retry logic; cache to raw_path, return JSON."""
    if raw_path.exists():
        print(f"  [CACHE HIT] {description} — loading {raw_path.name}")
        with open(raw_path) as f:
            return json.load(f)

    for attempt in range(1, max_retries + 1):
        print(f"  [FETCH] {description} — attempt {attempt}/{max_retries} ...")
        try:
            resp = requests.get(url, params=params, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            # Save raw
            with open(raw_path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  [OK] {description} — saved to {raw_path.name}")
            return data
        except Exception as e:
            print(f"  [ERR] attempt {attempt} failed: {e}")
            if attempt < max_retries:
                print(f"        retrying in {RETRY_DELAY}s ...")
                time.sleep(RETRY_DELAY)
    raise RuntimeError(f"Failed to fetch {description} after {max_retries} attempts.")


# ── 1. NASA POWER daily ─────────────────────────────────────────────────────

def fetch_nasa_power():
    """Fetch daily data from NASA POWER."""
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,"
                       "ALLSKY_SFC_SW_DIFF,T2M,RH2M,CLOUD_AMT",
        "community": "RE",
        "longitude": LON,
        "latitude": LAT,
        "start": START_DATE.replace("-", ""),
        "end": END_DATE.replace("-", ""),
        "format": "JSON",
    }
    data = fetch_with_retry(NASA_BASE_URL, params, "NASA POWER daily", RAW_NASA_JSON)

    # Extract the parameter data
    props = data.get("properties", {}).get("parameter", {})
    if not props:
        raise ValueError("NASA POWER response missing 'properties.parameter'")

    # Build DataFrame: one row per date
    records = []
    param_names = list(props.keys())
    # All parameters share the same date keys
    date_keys = sorted(props[param_names[0]].keys())
    for dk in date_keys:
        row = {"date": datetime.strptime(dk, "%Y%m%d").date()}
        for pname in param_names:
            val = props[pname].get(dk, -999)
            row[pname] = val if val != -999 else None
        records.append(row)

    df = pd.DataFrame(records)
    df = df.rename(columns={
        "ALLSKY_SFC_SW_DWN": "ghi_kwh_m2_day",
        "CLRSKY_SFC_SW_DWN": "clearsky_ghi_kwh_m2_day",
        "ALLSKY_SFC_SW_DNI": "dni_kwh_m2_day",
        "ALLSKY_SFC_SW_DIFF": "diffuse_kwh_m2_day",
        "T2M": "temp_c",
        "RH2M": "rh_pct",
        "CLOUD_AMT": "cloud_amt_pct",
    })
    df.to_csv(CLEAN_NASA_CSV, index=False)
    print(f"  → NASA daily CSV saved: {CLEAN_NASA_CSV}  ({len(df)} rows)")
    return df


# ── 2. PVGIS hourly TMY ──────────────────────────────────────────────────────

def fetch_pvgis_hourly():
    """Fetch hourly typical meteorological year data from PVGIS."""
    params = {
        "lat": LAT,
        "lon": LON,
        "outputformat": "json",
        "startyear": 2005,
        "endyear": 2020,
        "pvcalculation": 0,  # no PV calc, just irradiance
        "raddatabase": "PVGIS-ERA5",  # global coverage (SARAH is Europe/Africa only)
    }
    data = fetch_with_retry(PVGIS_BASE_URL, params, "PVGIS hourly TMY", RAW_PVGIS_JSON)

    hourly_records = data.get("outputs", {}).get("hourly", [])
    if not hourly_records:
        raise ValueError("PVGIS response missing 'outputs.hourly'")

    df = pd.DataFrame(hourly_records)
    # Map fields: time is "YYYYMMDD:HHMM" format
    df["datetime"] = pd.to_datetime(df["time"].astype(str).str[:8] + " " +
                                     df["time"].astype(str).str[9:11] + ":00",
                                     format="%Y%m%d %H:%M", errors="coerce")
    # Rename known PVGIS fields
    rename_map = {}
    if "G(i)" in df.columns:
        rename_map["G(i)"] = "ghi_w_m2"
    if "Gb(i)" in df.columns:
        rename_map["Gb(i)"] = "beam_w_m2"
    if "Gd(i)" in df.columns:
        rename_map["Gd(i)"] = "diffuse_w_m2"
    if "T2m" in df.columns:
        rename_map["T2m"] = "temp_c"
    df = df.rename(columns=rename_map)
    # Keep useful columns that exist
    preferred_cols = ["datetime", "ghi_w_m2", "beam_w_m2", "diffuse_w_m2", "temp_c"]
    cols = [c for c in preferred_cols if c in df.columns]
    df = df[cols]
    df.to_csv(CLEAN_PVGIS_CSV, index=False)
    print(f"  → PVGIS hourly CSV saved: {CLEAN_PVGIS_CSV}  ({len(df)} rows)")
    return df


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("01_fetch_data.py — Fetching solar data for Panjapur")
    print(f"  Location: lat={LAT}, lon={LON}")
    print(f"  Date range: {START_DATE} → {END_DATE}")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)

    print("\n[1/2] NASA POWER daily data")
    df_nasa = fetch_nasa_power()
    print(f"      Columns: {list(df_nasa.columns)}")

    print("\n[2/2] PVGIS hourly TMY data")
    df_pvgis = fetch_pvgis_hourly()
    print(f"      Columns: {list(df_pvgis.columns)}")

    print("\n✅ Data collection complete.")


if __name__ == "__main__":
    main()
