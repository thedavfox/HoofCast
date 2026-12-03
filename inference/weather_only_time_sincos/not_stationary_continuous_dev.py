"""
Part (a): Linear regression predicting outcome_activity_not_stationary
(continuous, in [0,1]) using ONLY weather covariates. Fit on the
development data (Data/exploration_data.csv).

See common.py for the covariate list and feature engineering.

Run:
    python3 inference/weather_only_time_sincos/not_stationary_continuous_dev.py

Outputs (written to inference/weather_only_time_sincos/outputs/):
  - not_stationary_continuous_dev_summary.txt
  - not_stationary_continuous_dev_coefficients.csv
"""

import statsmodels.api as sm

from common import load_data, build_design_matrix, make_coef_table, OUT_DIR

TARGET = "outcome_activity_not_stationary"


def main():
    train, _ = load_data()
    X_train = build_design_matrix(train)
    y_train = train[TARGET].astype(float).values

    model = sm.OLS(y_train, X_train).fit()

    summary_text = model.summary().as_text()
    (OUT_DIR / "not_stationary_continuous_dev_summary.txt").write_text(summary_text)
    make_coef_table(model).to_csv(OUT_DIR / "not_stationary_continuous_dev_coefficients.csv")

    print(summary_text)
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
