"""
Shared feature engineering for the weather-only + time-of-day-sincos
inference models.

Covariates are weather fields (EXCLUDING weather_is_day) plus time of
day encoded as sin/cos -- no recording_month, no pre-period
horse-behavior variables, and no engineered interaction terms.
weather_wind_direction_10m_degrees and time_of_day_hour are both
circular, so each is encoded as sin/cos.

This is a variant of inference/weather_only/ (which uses weather_is_day
plus, in its current version, morning/afternoon/evening/night time
buckets). Results here are saved separately in this folder's own
outputs/ directory and do not overwrite that folder's results.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

RAW_WEATHER_COLS = [
    "weather_temperature_c",
    "weather_relative_humidity_pct",
    "weather_precipitation_mm_prior_hour",
    "weather_cloud_cover_pct",
    "weather_shortwave_radiation_w_m2_prior_hour",
    "weather_wind_speed_10m_kmh",
    "weather_wind_gusts_10m_kmh",
]

WEATHER_FEATURES = RAW_WEATHER_COLS + [
    "wind_direction_sin",
    "wind_direction_cos",
    "time_of_day_sin",
    "time_of_day_cos",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["wind_direction_sin"] = np.sin(
        2 * np.pi * df["weather_wind_direction_10m_degrees"] / 360
    )
    df["wind_direction_cos"] = np.cos(
        2 * np.pi * df["weather_wind_direction_10m_degrees"] / 360
    )
    df["time_of_day_sin"] = np.sin(2 * np.pi * df["time_of_day_hour"] / 24)
    df["time_of_day_cos"] = np.cos(2 * np.pi * df["time_of_day_hour"] / 24)
    return df


def build_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[WEATHER_FEATURES].astype(float).copy()
    X = sm.add_constant(X, has_constant="add")
    return X


def load_data():
    train = add_features(pd.read_csv(DATA_DIR / "exploration_data.csv"))
    holdout = add_features(pd.read_csv(DATA_DIR / "holdout_data.csv"))
    return train, holdout


def make_coef_table(model):
    return pd.DataFrame(
        {
            "coef": model.params,
            "std_err": model.bse,
            "z_or_t": model.tvalues,
            "p_value": model.pvalues,
            "ci_lower": model.conf_int()[0],
            "ci_upper": model.conf_int()[1],
        }
    )
