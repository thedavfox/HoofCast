"""
Part (c) bootstrap figures: histograms of the 5,000 bootstrap coefficient
estimates for time_of_day_cos and weather_precipitation_mm_prior_hour,
with vertical lines marking the standard-regression 95% CI and the
bootstrap 95% CI, so the two can be compared visually.

Run:
    python3 inference/weather_only_time_sincos/make_bootstrap_figures.py

Outputs (written to inference/weather_only_time_sincos/outputs/figures/):
  - bootstrap_time_of_day_cos.png
  - bootstrap_precipitation.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from common import load_data, build_design_matrix, OUT_DIR

FIG_DIR = Path(__file__).resolve().parent / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "outcome_activity_not_stationary"
N_BOOT = 5000
SEED = 226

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


def run_bootstrap():
    train, _ = load_data()
    X = build_design_matrix(train)
    y = train[TARGET].astype(float).values
    n = len(y)

    point_model = sm.OLS(y, X).fit()
    standard_ci = point_model.conf_int()
    standard_ci.columns = ["ci_lower", "ci_upper"]

    rng = np.random.default_rng(SEED)
    boot_coefs = np.full((N_BOOT, X.shape[1]), np.nan)

    for b in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X.iloc[idx], y[idx]
        try:
            fit = sm.OLS(yb, Xb).fit()
            boot_coefs[b, :] = fit.params.values
        except Exception:
            continue

    boot_df = pd.DataFrame(boot_coefs, columns=X.columns)
    return point_model, standard_ci, boot_df


def histogram_figure(point_model, standard_ci, boot_df, var, filename, title, xlabel):
    point_est = point_model.params[var]
    std_lo, std_hi = standard_ci.loc[var, "ci_lower"], standard_ci.loc[var, "ci_upper"]
    boot_vals = boot_df[var].dropna().values
    boot_lo, boot_hi = np.percentile(boot_vals, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(boot_vals, bins=60, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.3, zorder=2)

    ax.axvline(std_lo, color=INK, linestyle="--", linewidth=1.5, zorder=3)
    ax.axvline(std_hi, color=INK, linestyle="--", linewidth=1.5, zorder=3,
               label="Standard 95% CI")
    ax.axvline(boot_lo, color=BLUE, linestyle="-", linewidth=1.5, zorder=3)
    ax.axvline(boot_hi, color=BLUE, linestyle="-", linewidth=1.5, zorder=3,
               label="Bootstrap 95% CI")
    ax.axvline(point_est, color=MUTED, linestyle=":", linewidth=1.5, zorder=3,
               label="Point estimate")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count across 5,000 resamples")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=200)
    plt.close(fig)

    print(f"{var}: point={point_est:.5f}  standard_ci=({std_lo:.5f}, {std_hi:.5f})  "
          f"bootstrap_ci=({boot_lo:.5f}, {boot_hi:.5f})")


def main():
    point_model, standard_ci, boot_df = run_bootstrap()

    histogram_figure(
        point_model, standard_ci, boot_df,
        var="time_of_day_cos",
        filename="bootstrap_time_of_day_cos.png",
        title="Bootstrap distribution: cosine of time of day",
        xlabel="Coefficient value",
    )
    histogram_figure(
        point_model, standard_ci, boot_df,
        var="weather_precipitation_mm_prior_hour",
        filename="bootstrap_precipitation.png",
        title="Bootstrap distribution: precipitation in prior hour",
        xlabel="Coefficient value",
    )
    print(f"\nWrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
