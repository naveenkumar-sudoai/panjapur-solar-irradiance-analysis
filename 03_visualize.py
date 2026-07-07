#!/usr/bin/env python3
"""
03_visualize.py — Generate all analysis charts for the Panjapur solar study.

Plots (saved to /plots as PNG, 150 dpi):
  1. Monthly average GHI bar chart with error bars
  2. Daily GHI time series (multi-year) with 30-day rolling mean
  3. Hour×Month heatmap of irradiance (PVGIS hourly TMY)
  4. Peak Sun Hours per month bar chart
  5. Seasonal box plots (pre-monsoon, SW monsoon, NE monsoon, winter)
  6. Clearness index distribution histogram, split by season
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ── Style setup ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
sns.set_style("whitegrid")

DATA_DIR = Path(__file__).resolve().parent / "data"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"

DAILY_CSV = DATA_DIR / "daily_processed.csv"
MONTHLY_CSV = DATA_DIR / "monthly_aggregates.csv"
SEASONAL_CSV = DATA_DIR / "seasonal_aggregates.csv"
HOURLY_PROFILE_CSV = DATA_DIR / "hourly_profile.csv"

SEASON_ORDER = ["Winter", "Pre-monsoon", "SW Monsoon", "NE Monsoon"]
SEASON_PALETTE = {"Winter": "#2196F3", "Pre-monsoon": "#FF9800",
                  "SW Monsoon": "#4CAF50", "NE Monsoon": "#9C27B0"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Month → season mapping
MONTH_SEASON = {1: "Winter", 2: "Winter",
                3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
                6: "SW Monsoon", 7: "SW Monsoon", 8: "SW Monsoon", 9: "SW Monsoon",
                10: "NE Monsoon", 11: "NE Monsoon", 12: "NE Monsoon"}


def ensure_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ── Plot 1: Monthly average GHI bar chart ────────────────────────────────────

def plot1_monthly_ghi():
    """Bar chart of monthly mean GHI with error bars (std across years)."""
    print("[1/6] Monthly average GHI bar chart ...")
    df = pd.read_csv(MONTHLY_CSV)

    # Climatology: mean and std per month across all years
    clim = df.groupby("month").agg(
        ghi=("ghi_mean", "mean"),
        std=("ghi_mean", "std"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [SEASON_PALETTE[MONTH_SEASON[m]] for m in clim["month"]]
    bars = ax.bar(clim["month"], clim["ghi"], yerr=clim["std"],
                  color=colors, edgecolor="white", linewidth=0.6,
                  capsize=4, error_kw={"linewidth": 1.2})

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_ylabel("Mean Daily GHI (kWh/m²/day)")
    ax.set_title("Panjapur (10.76°N, 78.65°E) — Monthly Average GHI\nwith ±1σ Error Bars")
    ax.set_ylim(0, clim["ghi"].max() * 1.25)

    # Annotate bars with value
    for bar, val in zip(bars, clim["ghi"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, label=s) for s, c in SEASON_PALETTE.items()]
    ax.legend(handles=legend_patches, title="Season", fontsize=8, loc="upper right")

    fig.tight_layout()
    path = PLOTS_DIR / "01_monthly_ghi.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Plot 2: Daily GHI time series ────────────────────────────────────────────

def plot2_daily_timeseries():
    """Multi-year daily GHI with 30-day rolling mean."""
    print("[2/6] Daily GHI time series ...")
    df = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    df = df.sort_values("date")
    df["ghi_30d_roll"] = df["ghi_kwh_m2_day"].rolling(30, center=True).mean()

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(df["date"], df["ghi_kwh_m2_day"], alpha=0.18, color="steelblue",
            linewidth=0.3, label="Daily GHI")
    ax.plot(df["date"], df["ghi_30d_roll"], color="darkorange", linewidth=1.4,
            label="30-day rolling mean")
    ax.set_xlabel("Year")
    ax.set_ylabel("GHI (kWh/m²/day)")
    ax.set_title("Panjapur — Daily Global Horizontal Irradiance (2005–Present)\nwith 30-Day Rolling Mean")
    ax.legend(fontsize=9)
    ax.set_ylim(0, df["ghi_kwh_m2_day"].quantile(0.99) * 1.05)

    fig.tight_layout()
    path = PLOTS_DIR / "02_daily_ghi_timeseries.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Plot 3: Hour × Month heatmap ─────────────────────────────────────────────

def plot3_hour_month_heatmap():
    """Heatmap: hour-of-day vs month-of-year of mean GHI from PVGIS TMY."""
    print("[3/6] Hour×Month irradiance heatmap ...")
    df = pd.read_csv(HOURLY_PROFILE_CSV)

    # Pivot: rows=hour, cols=month
    pivot = df.pivot_table(index="hour", columns="month", values="ghi_mean", aggfunc="mean")
    # Ensure all hours 0–23
    pivot = pivot.reindex(index=range(0, 24), fill_value=0)
    if pivot.empty:
        print("  ⚠ No PVGIS hourly data, skipping heatmap.")
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    hm = sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                     linewidths=0.5, linecolor="#eeeeee",
                     cbar_kws={"label": "Mean GHI (W/m²)", "shrink": 0.82},
                     ax=ax, annot_kws={"fontsize": 7})
    ax.set_xticklabels(MONTH_NAMES, rotation=0)
    ax.set_yticklabels([f"{h:02d}:00" for h in range(24)], rotation=0)
    ax.set_xlabel("Month")
    ax.set_ylabel("Hour of Day")
    ax.set_title("Panjapur — Hourly Irradiance Heatmap (PVGIS TMY)\nGHI (W/m²) by Hour-of-Day and Month")

    fig.tight_layout()
    path = PLOTS_DIR / "03_hour_month_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Plot 4: Peak Sun Hours per month ─────────────────────────────────────────

def plot4_peak_sun_hours():
    """Bar chart of peak sun hours per month."""
    print("[4/6] Peak Sun Hours per month ...")
    df = pd.read_csv(MONTHLY_CSV)

    clim = df.groupby("month").agg(
        psh=("peak_sun_hours_mean", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [SEASON_PALETTE[MONTH_SEASON[m]] for m in clim["month"]]
    bars = ax.bar(clim["month"], clim["psh"], color=colors,
                  edgecolor="white", linewidth=0.6)

    # Reference: 5.5 PSH is typical threshold for viable solar
    ax.axhline(y=5.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.text(12.5, 5.5, "5.5 PSH threshold", fontsize=8, va="bottom", ha="right", alpha=0.6)

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_ylabel("Peak Sun Hours (h/day)")
    ax.set_title("Panjapur — Monthly Average Peak Sun Hours")
    ax.set_ylim(0, clim["psh"].max() * 1.2)

    for bar, val in zip(bars, clim["psh"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, label=s) for s, c in SEASON_PALETTE.items()]
    ax.legend(handles=legend_patches, title="Season", fontsize=8, loc="upper right")

    fig.tight_layout()
    path = PLOTS_DIR / "04_peak_sun_hours.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Plot 5: Seasonal box plots ───────────────────────────────────────────────

def plot5_seasonal_boxplots():
    """Box plots of daily GHI split by Tamil Nadu season."""
    print("[5/6] Seasonal box plots ...")
    df = pd.read_csv(DAILY_CSV)

    df["season"] = pd.Categorical(df["season"], categories=SEASON_ORDER, ordered=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    box_data = [df[df["season"] == s]["ghi_kwh_m2_day"].dropna() for s in SEASON_ORDER]
    bp = ax.boxplot(box_data, tick_labels=SEASON_ORDER, patch_artist=True,
                    widths=0.5, showfliers=True, flierprops={"alpha": 0.3, "marker": "o", "markersize": 4, "linestyle": "none"})

    for patch, season in zip(bp["boxes"], SEASON_ORDER):
        patch.set_facecolor(SEASON_PALETTE[season])
        patch.set_alpha(0.7)

    # Add mean marker
    means = [np.mean(d) for d in box_data]
    ax.scatter(range(1, 5), means, marker="D", color="black", s=40, zorder=5,
               label="Mean")

    ax.set_ylabel("Daily GHI (kWh/m²/day)")
    ax.set_title("Panjapur — Daily GHI Distribution by Season\n(Tamil Nadu Meteorological Seasons)")
    ax.legend(fontsize=9)

    # Annotate means
    for i, (m, season) in enumerate(zip(means, SEASON_ORDER), 1):
        ax.annotate(f"{m:.2f}", (i, m), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    path = PLOTS_DIR / "05_seasonal_boxplots.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Plot 6: Clearness index histogram ────────────────────────────────────────

def plot6_clearness_index():
    """Histogram of clearness index, split by season."""
    print("[6/6] Clearness index histogram ...")
    df = pd.read_csv(DAILY_CSV)
    df["season"] = pd.Categorical(df["season"], categories=SEASON_ORDER, ordered=True)
    df = df.dropna(subset=["clearness_index"])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for season in SEASON_ORDER:
        subset = df[df["season"] == season]["clearness_index"]
        ax.hist(subset, bins=40, alpha=0.45, label=season,
                color=SEASON_PALETTE[season], edgecolor="white", linewidth=0.3)

    ax.set_xlabel("Clearness Index (GHI / Clearsky GHI)")
    ax.set_ylabel("Frequency (days)")
    ax.set_title("Panjapur — Clearness Index Distribution by Season")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)

    fig.tight_layout()
    path = PLOTS_DIR / "06_clearness_index.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("03_visualize.py — Generating plots")
    print("=" * 60)
    ensure_dir()

    # Check input files exist
    for f in [DAILY_CSV, MONTHLY_CSV]:
        if not f.exists():
            raise FileNotFoundError(f"Missing {f}. Run 02_process.py first.")

    plot1_monthly_ghi()
    plot2_daily_timeseries()
    plot3_hour_month_heatmap()
    plot4_peak_sun_hours()
    plot5_seasonal_boxplots()
    plot6_clearness_index()

    print(f"\n✅ All 6 plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
