"""Fit simple, ridge, square-root response and feature-transformed regressions."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from review_current_results import ROOT, score

ALPHAS = (0.1, 1., 10., 100., 1000.)
TRANSFORM_COLS = ["PM2.5", "PM10", "CO", "NO2", "O3", "PM25_lag1", "PM25_lag2",
                  "PM25_lag3", "PM25_roll24", "RAIN", "WSPM", "PRES"]


def expand(x):
    """Return x plus squared and log1p columns, like [1, x, x^2, log(1+x)] in ScalaTion."""
    cols = [c for c in TRANSFORM_COLS if c in x.columns]
    sq = (x[cols] ** 2).add_suffix("_sq")
    lg = np.log1p(x[cols]).add_suffix("_log")
    return pd.concat([x, sq, lg], axis=1)


def predict_expanded_ols(train, targets, test):
    # Center to fit the intercept. Fix the relative singular-value cutoff used
    # for the published scores because dense LinearRegression defaults vary.
    center = train.to_numpy().mean(axis=0)
    means = targets.to_numpy().mean(axis=0)
    coefficients = np.linalg.lstsq(train.to_numpy() - center, targets.to_numpy() - means,
                                   rcond=1e-6)[0]
    return (test.to_numpy() - center) @ coefficients + means


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def main():
    processed = ROOT / "processed"
    rows = []
    for dataset, loc in [("global", "City"), ("beijing", "station")]:
        x, y, xt, yt = [pd.read_csv(processed / f"{label}_{dataset}_{period}.csv")
                        for period in ("train", "test") for label in ("X", "Y")]
        train, test = [pd.read_csv(processed / f"{dataset}_{split}_info.csv", parse_dates=["Date"])
                       for split in ("train", "test")]
        # With an intercept, one wind direction serves as the OLS reference.
        predictors = x.columns.drop("wd_E", errors="ignore")
        xe, xte = expand(x[predictors]), expand(xt[predictors])
        for name, group in train.groupby(loc):
            dates = group.Date.sort_values()
            val_start = dates.iloc[-round(.15 * len(dates))]
            fit_idx = dates.index[dates + pd.Timedelta(hours=24) < val_start]
            val_idx = dates.index[dates >= val_start]
            tr = dates.index
            te = test.index[test[loc] == name]
            assert dates.max() + pd.Timedelta(hours=24) < test.loc[te, "Date"].min()
            targets = [f"PM25_{h}hr_ahead" for h in (1, 6, 24)]
            expanded_predictions = predict_expanded_ols(xe.loc[tr], y.loc[tr, targets], xte.loc[te])
            for i, (horizon, target) in enumerate(zip((1, 6, 24), targets)):
                response = y[target]
                def val_error(alpha):
                    m = ridge(alpha).fit(x.loc[fit_idx], response.loc[fit_idx])
                    return np.mean((response.loc[val_idx] - m.predict(x.loc[val_idx])) ** 2)
                alpha = min(ALPHAS, key=val_error)
                
                regularized = ridge(alpha).fit(x.loc[tr], response.loc[tr])
                simple = LinearRegression().fit(x.loc[tr, ["PM2.5"]], response.loc[tr])
                root_y = np.sqrt(response.loc[tr])
                transformed = LinearRegression().fit(x.loc[tr, predictors], root_y)
                variance = np.mean((root_y - transformed.predict(x.loc[tr, predictors])) ** 2)
                root_hat = np.maximum(0, transformed.predict(xt.loc[te, predictors]))
                forecasts = {
                    "Transformed regression": expanded_predictions[:, i],
                    "Simple regression": simple.predict(xt.loc[te, ["PM2.5"]]),
                    "Ridge": regularized.predict(xt.loc[te]),
                    "Square-root regression": root_hat ** 2 + variance,
                }
                for model, pred in forecasts.items():
                    rows.append(dict(dataset=dataset, location=name, horizon=horizon, model=model,
                                     n_test=len(te), alpha=alpha if model=="Ridge" else np.nan,
                                     **score(yt.loc[te,target], pred)))
    out = ROOT / "results/regressions"
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "by_location.csv", index=False)
    print(results.groupby(["dataset","horizon","model"]).rmse.mean().round(3))


if __name__ == "__main__":
    main()
