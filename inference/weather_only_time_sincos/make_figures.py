"""
Two descriptive figures for the Inference section, built from the
development data (Data/exploration_data.csv):

  1. Mean outcome_activity_not_stationary by hour of day, with
     standard-error bars -- visualizes the daily activity rhythm behind
     the significant time_of_day_cos coefficient.
  2. Mean outcome_activity_not_stationary by precipitation bin, with
     standard-error bars -- visualizes why precipitation was NOT a
     significant predictor (flat relationship, mostly driven by the
     rarity of rain in this dataset).

Run:
    python3 inference/weather_only_time_sincos/make_figures.py

Outputs (written to inference/weather_only_time_sincos/outputs/figures/):
  - time_of_day_activity.png
  - precipitation_activity.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import CubicSpline, PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "Data"
FIG_DIR = Path(__file__).resolve().parent / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#3366CC"
INK = "#333333"
MUTED = "#8A8A8A"
GRID = "#E5E5E5"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})


def _styled_axes(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)


def time_of_day_figure(df, bin_hours=3):
    # Average into wider windows (default 3-hour bins, bin centers at
    # 1, 4, 7, ... 22) instead of smoothing through all 24 noisy
    # hourly means -- the curve itself is now driven by these coarser
    # averages, so it no longer dips/spikes for single-hour noise.
    df = df.copy()
    df["hour_bin"] = (df["time_of_day_hour"] // bin_hours) * bin_hours + bin_hours / 2

    grouped = df.groupby("hour_bin")["outcome_activity_not_stationary"]
    means = grouped.mean().sort_index()
    sems = grouped.sem().sort_index()
    centers = means.index.values.astype(float)

    # Periodic smoothing: close the loop by repeating the first bin's
    # value one full period later, so the curve wraps smoothly from
    # hour 23 back around to hour 0.
    period = 24.0
    x_closed = np.append(centers, centers[0] + period)
    y_closed = np.append(means.values, means.values[0])
    se_closed = np.append(sems.values, sems.values[0])

    spline_mean = CubicSpline(x_closed, y_closed, bc_type="periodic")
    spline_se = CubicSpline(x_closed, se_closed, bc_type="periodic")

    x_smooth = np.linspace(0, 23, 300)
    y_smooth = spline_mean(x_smooth)
    se_smooth = spline_se(x_smooth)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_smooth, y_smooth, color=BLUE, linewidth=2, zorder=3)
    ax.fill_between(
        x_smooth, y_smooth - se_smooth, y_smooth + se_smooth,
        color=BLUE, alpha=0.18, linewidth=0, zorder=2,
    )
    ax.scatter(centers, means.values, color=BLUE, s=22, zorder=4)

    ax.set_xlabel("Hour of day (0 = midnight, 12 = noon)")
    ax.set_ylabel("Mean proportion non-stationary")
    ax.set_title("Non-stationary proportion by hour of day")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 23)
    ax.set_ylim(0.5, 1.03)
    _styled_axes(ax)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "time_of_day_activity.png", dpi=200)
    plt.close(fig)


def precipitation_figure(df):
    grouped = df.groupby("weather_precipitation_mm_prior_hour")[
        "outcome_activity_not_stationary"
    ]
    means = grouped.mean()
    sems = grouped.sem().fillna(0)
    counts = grouped.size()
    x = means.index.values.astype(float)

    # Shape-preserving (non-oscillating) interpolation -- appropriate for
    # sparse, unevenly spaced points like these precipitation levels.
    spline_mean = PchipInterpolator(x, means.values)
    spline_se = PchipInterpolator(x, sems.values)

    x_smooth = np.linspace(x.min(), x.max(), 300)
    y_smooth = spline_mean(x_smooth)
    se_smooth = spline_se(x_smooth)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_smooth, y_smooth, color=BLUE, linewidth=2, zorder=3)
    ax.fill_between(
        x_smooth, y_smooth - se_smooth, y_smooth + se_smooth,
        color=BLUE, alpha=0.18, linewidth=0, zorder=2,
    )
    ax.scatter(x, means.values, color=BLUE, s=18, zorder=4)

    for xi, yi, n in zip(x, means.values, counts.values):
        ax.annotate(
            f"n={n}", (xi, yi), textcoords="offset points", xytext=(0, -14),
            ha="center", fontsize=8, color=MUTED,
        )

    ax.set_xlabel("Precipitation in prior hour (mm)")
    ax.set_ylabel("Mean proportion non-stationary")
    ax.set_title("Non-stationary proportion by precipitation level")
    ax.set_ylim(0.5, 1.03)
    _styled_axes(ax)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "precipitation_activity.png", dpi=200)
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_DIR / "exploration_data.csv")
    time_of_day_figure(df)
    precipitation_figure(df)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
