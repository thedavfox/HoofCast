"""
Part (b): Refit the Part (a) weather-only linear regression for
outcome_activity_not_stationary on the HELD-OUT test data
(Data/holdout_data.csv), for comparison against the development fit.

Run:
    python3 inference/weather_only_time_sincos/not_stationary_continuous_holdout.py

Outputs (written to inference/weather_only_time_sincos/outputs/):
  - not_stationary_continuous_holdout_summary.txt
  - not_stationary_continuous_holdout_coefficients.csv
"""

import statsmodels.api as sm

from common import load_data, build_design_matrix, make_coef_table, OUT_DIR

TARGET = "outcome_activity_not_stationary"


def main():
    _, holdout = load_data()
    X_holdout = build_design_matrix(holdout)
    y_holdout = holdout[TARGET].astype(float).values

    model = sm.OLS(y_holdout, X_holdout).fit()

    summary_text = model.summary().as_text()
    (OUT_DIR / "not_stationary_continuous_holdout_summary.txt").write_text(summary_text)
    make_coef_table(model).to_csv(
        OUT_DIR / "not_stationary_continuous_holdout_coefficients.csv"
    )

    print(summary_text)
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
