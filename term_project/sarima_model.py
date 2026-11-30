"""Evaluate ARIMA or SARIMA on the project's existing hourly test targets."""

import argparse

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.kalman_filter import MEMORY_CONSERVE, MEMORY_NO_FILTERED_MEAN
from statsmodels.tsa.statespace.sarimax import SARIMAX

from review_current_results import ROOT, score

HORIZONS = (1, 6, 24)
SPEC = dict(order=(1, 0, 1), seasonal_order=(0, 1, 0, 24), trend="n")


def hourly_levels(global_data, dataset, name):
    if dataset == "beijing":
        frame = pd.read_csv(ROOT / "datasets" / f"{name}.csv")
        frame["Date"] = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    else:
        frame = global_data.loc[global_data["City"] == name]
    series = frame.set_index("Date")["PM2.5"].sort_index().asfreq("h")
    return series.where(series >= 0)


def rolling_forecasts(levels, train_end, origins, spec=SPEC):
    # Estimate parameters on regular or seasonal differences within training.
    train_model = SARIMAX(levels.loc[:train_end], simple_differencing=True, **spec)
    fit = train_model.fit(disp=False, maxiter=150)
    if not fit.mle_retvals["converged"]:
        raise RuntimeError(f"Optimizer did not converge for {spec}")

    # Filter in levels so missing hours remain on the clock. Column t of
    # filtered_state uses only readings through t, including the current reading.
    model = SARIMAX(levels.loc[:origins.max()], **spec)
    model.update(fit.params)
    memory = MEMORY_CONSERVE & ~MEMORY_NO_FILTERED_MEAN
    filtered = model.ssm.filter(conserve_memory=memory)
    positions = levels.index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("Forecast origin is outside the hourly series")
    states = filtered.filtered_state[:, positions]
    transition = model.ssm["transition"]
    design = model.ssm["design"]
    predictions = {}
    for h in HORIZONS:
        # No drift or external regressors: E[y(t+h)|t] = Z T^h a(t|t).
        weights = design @ np.linalg.matrix_power(transition, h)
        predictions[h] = (weights @ states).ravel()
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["arima", "sarima"], default="sarima")
    model = parser.parse_args().model
    spec = SPEC if model == "sarima" else dict(order=(1, 1, 1), trend="n")
    processed = ROOT / "processed"
    global_data = pd.read_csv(ROOT / "datasets/Global_Air_Quality.csv", parse_dates=["Date"])
    rows = []
    for dataset, location in [("global", "City"), ("beijing", "station")]:
        train = pd.read_csv(processed / f"{dataset}_train_info.csv", parse_dates=["Date"])
        test = pd.read_csv(processed / f"{dataset}_test_info.csv", parse_dates=["Date"])
        targets = pd.read_csv(processed / f"Y_{dataset}_test.csv")
        if len(test) != len(targets) or test.duplicated([location, "Date"]).any():
            raise ValueError(f"Invalid test metadata for {dataset}")
        for name, group in test.groupby(location):
            origins = pd.DatetimeIndex(group.Date)
            train_end = train.loc[train[location] == name, "Date"].max()
            if pd.isna(train_end) or train_end + pd.Timedelta(hours=24) >= origins.min():
                raise ValueError(f"Invalid training boundary for {name}")
            levels = hourly_levels(global_data, dataset, name)
            predictions = rolling_forecasts(levels, train_end, origins, spec)
            for h in HORIZONS:
                observed = targets.loc[group.index, f"PM25_{h}hr_ahead"]
                np.testing.assert_allclose(levels.loc[origins + pd.Timedelta(hours=h)], observed)
                rows.append(dict(dataset=dataset, location=name, horizon=h, n_test=len(group),
                                 **score(observed, predictions[h])))
    by_location = pd.DataFrame(rows)
    summary = by_location.groupby(["dataset", "horizon"])[["r2", "rmse", "mae"]].mean()
    out = ROOT / "results" / model
    out.mkdir(parents=True, exist_ok=True)
    by_location.to_csv(out / "by_location.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(summary.round(3))


if __name__ == "__main__":
    main()
