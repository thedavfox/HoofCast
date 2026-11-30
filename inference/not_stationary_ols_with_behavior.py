"""
OLS regression predicting outcome_activity_not_stationary -- the proportion
of the 100-second outcome window the horse was NOT stationary.

Trains on Data/exploration_data.csv (the development/exploration split);
Data/holdout_data.csv is the held-out test set, used here only to confirm
the covariates are available in the same form (not used for fitting).

Covariates: environmental/temporal covariates (time of day, weather,
recording month) plus pre-period horse-behavior covariates (posture,
visibility, transition, pawing) from the first 100 video seconds of each
observation.

Feature engineering:
  - time_of_day_hour and weather_wind_direction_10m_degrees are circular,
    so each is encoded as sin/cos.
  - weather_temperature_c is interacted with time of day and day/night,
    and included squared, to allow nonlinear/seasonal temperature effects.
  - weather_cloud_cover_pct is interacted with precipitation, and
    weather_wind_speed_10m_kmh is interacted with temperature.
  - recording_month is a dummy variable (one category dropped as baseline).
  - Each mutually-exclusive behavior proportion group (posture, visibility,
    transition) drops one category as the reference level to avoid perfect
    collinearity, since each group sums to 1 for every observation.
    pre_posture_transitioning, pre_rubbing, pre_repetitive_movement, and
    pre_biting_object are excluded entirely: they are all-zero in both
    exploration_data.csv and holdout_data.csv (never observed), which makes
    the design matrix rank-deficient if included.

Run:
    python3 inference/not_stationary_ols_with_behavior.py

Outputs (written to inference/outputs/):
  - not_stationary_ols_with_behavior_summary.txt   (full statsmodels summary)
  - not_stationary_ols_with_behavior_coefficients.csv (coef/se/t/p/CI table)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

TARGET = "outcome_activity_not_stationary"

RAW_WEATHER_COLS = [
    "weather_temperature_c",
    "weather_relative_humidity_pct",
    "weather_precipitation_mm_prior_hour",
    "weather_cloud_cover_pct",
    "weather_shortwave_radiation_w_m2_prior_hour",
    "weather_wind_speed_10m_kmh",
    "weather_wind_gusts_10m_kmh",
    "weather_is_day",
]

ENV_FEATURES = [
    "time_of_day_sin",
    "time_of_day_cos",
    "wind_direction_sin",
    "wind_direction_cos",
] + RAW_WEATHER_COLS + [
    "time_of_day_sin_x_temp",
    "time_of_day_cos_x_temp",
    "is_day_x_temp",
    "temp_squared",
    "cloud_x_precip",
    "wind_speed_x_temp",
]

# Pre-period horse-behavior covariates (first 100 video seconds).
# pre_posture_transitioning, pre_rubbing, pre_repetitive_movement, and
# pre_biting_object are excluded: all-zero in both CSVs.
BEHAVIOR_FEATURES = [
    "pre_posture_standing",
    "pre_posture_lying_sternal",
    "pre_posture_lying_lateral",
    "pre_visibility_full",
    "pre_visibility_partial",
    "pre_transition_stand_to_lie",
    "pre_transition_lie_to_stand",
    "pre_transition_none",
    "pre_pawing",
]

ALL_FEATURES = ENV_FEATURES + BEHAVIOR_FEATURES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_of_day_sin"] = np.sin(2 * np.pi * df["time_of_day_hour"] / 24)
    df["time_of_day_cos"] = np.cos(2 * np.pi * df["time_of_day_hour"] / 24)
    df["wind_direction_sin"] = np.sin(
        2 * np.pi * df["weather_wind_direction_10m_degrees"] / 360
    )
    df["wind_direction_cos"] = np.cos(
        2 * np.pi * df["weather_wind_direction_10m_degrees"] / 360
    )
    df["time_of_day_sin_x_temp"] = df["time_of_day_sin"] * df["weather_temperature_c"]
    df["time_of_day_cos_x_temp"] = df["time_of_day_cos"] * df["weather_temperature_c"]
    df["is_day_x_temp"] = df["weather_is_day"] * df["weather_temperature_c"]
    df["temp_squared"] = df["weather_temperature_c"] ** 2
    df["cloud_x_precip"] = (
        df["weather_cloud_cover_pct"] * df["weather_precipitation_mm_prior_hour"]
    )
    df["wind_speed_x_temp"] = df["weather_wind_speed_10m_kmh"] * df["weather_temperature_c"]
    return df


def build_design_matrix(df: pd.DataFrame, month_categories: list) -> pd.DataFrame:
    X = df[ALL_FEATURES].astype(float).copy()

    month_dummies = pd.get_dummies(df["recording_month"], prefix="month")
    for cat in month_categories:
        col = f"month_{cat}"
        if col not in month_dummies.columns:
            month_dummies[col] = 0
    month_dummies = month_dummies[[f"month_{cat}" for cat in month_categories]]
    month_dummies = month_dummies.drop(columns=month_dummies.columns[0])  # drop one as baseline

    X = pd.concat([X, month_dummies], axis=1).astype(float)
    X = sm.add_constant(X, has_constant="add")
    return X


def main():
    train = add_features(pd.read_csv(DATA_DIR / "exploration_data.csv"))
    holdout = add_features(pd.read_csv(DATA_DIR / "holdout_data.csv"))  # not used for fitting

    month_categories = sorted(
        set(train["recording_month"].unique()) | set(holdout["recording_month"].unique())
    )

    X_train = build_design_matrix(train, month_categories)
    y_train = train[TARGET].astype(float).values

    model = sm.OLS(y_train, X_train).fit()

    summary_text = model.summary().as_text()
    (OUT_DIR / "not_stationary_ols_with_behavior_summary.txt").write_text(summary_text)

    coef_df = pd.DataFrame(
        {
            "coef": model.params,
            "std_err": model.bse,
            "t": model.tvalues,
            "p_value": model.pvalues,
            "ci_lower": model.conf_int()[0],
            "ci_upper": model.conf_int()[1],
        }
    )
    coef_df.to_csv(OUT_DIR / "not_stationary_ols_with_behavior_coefficients.csv")

    print(summary_text)
    print(f"\nWrote summary and coefficient table to {OUT_DIR}")


if __name__ == "__main__":
    main()
