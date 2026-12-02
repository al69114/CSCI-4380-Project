"""Independently reproduce regression scores and plot observed and predicted concentrations."""
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import lstsq

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 6, 24)
METRICS = ["r2", "rmse", "mae"]


def design(frame):
    return np.column_stack((np.ones(len(frame)), frame.to_numpy(dtype=float)))


def check_scores(actual, predicted, expected):
    errors = actual - predicted
    mse = np.mean(errors ** 2, axis=0)
    metrics = np.column_stack((1 - mse / np.var(actual, axis=0), np.sqrt(mse),
                               np.mean(np.abs(errors), axis=0)))
    np.testing.assert_allclose(metrics, expected.loc[list(HORIZONS), METRICS], rtol=1e-8, atol=1e-8)


def main():
    results = ROOT / "results"
    pooled = pd.read_csv(results / "mlr/pooled_scores.csv")
    pooled["horizon"] = pooled.Horizon.str.removesuffix("hr").astype(int)
    pooled = pooled.rename(columns={"R2":"r2", "RMSE":"rmse", "MAE":"mae"}).set_index(["Dataset","Features","horizon"]).sort_index()
    per_site = pd.read_csv(results / "mlr/by_location.csv").set_index(["dataset","model","location","horizon"]).sort_index()
    regressions = pd.read_csv(results / "regressions/by_location.csv").set_index(
        ["model","dataset","location","horizon"]).sort_index()
    plain_scores = pd.read_csv(results / "integration/current_baselines.csv").query(
        'model == "Linear Regression"').set_index(["dataset","location","horizon"]).sort_index()
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.4), layout="constrained")
    for ax, (ds, location, example) in zip(axes, [("global","City","London"),("beijing","station","Dongsi")]):
        folder = ROOT / "processed"
        x, y, xt, yt = [pd.read_csv(folder / f"{var}_{ds}_{split}.csv")
                        for split in ("train","test") for var in ("X","Y")]
        targets = [f"PM25_{h}hr_ahead" for h in HORIZONS]
        y, yt = y[targets].to_numpy(), yt[targets].to_numpy()
        train, test = [pd.read_csv(folder / f"{ds}_{split}_info.csv", parse_dates=["Date"]) for split in ("train","test")]
        # For a single predictor, the regression F score orders variables by squared Pearson r.
        chosen = set()
        for j in (0,1):
            chosen.update(x.corrwith(pd.Series(y[:,j])).abs().nlargest(6).index)
        selected = [col for col in x if col in chosen]
        full = x.columns.drop("wd_E", errors="ignore")  # full-rank reference coding, same fitted model
        for label, cols in [("All", full), ("Selected", selected)]:
            coeff = np.linalg.lstsq(design(x[cols]), y, rcond=None)[0]
            predictions = design(xt[cols]) @ coeff
            check_scores(yt, predictions, pooled.loc[(ds.title(),label)])
            model = f"Pooled MLR ({label.lower()})"
            for site, group in test.groupby(location):
                ix = group.index
                check_scores(yt[ix], predictions[ix], per_site.loc[(ds,model,site)])
            if label == "Selected":
                print(ds, "one-hour coefficients",dict(zip(["intercept",*cols],[f"{v:.4f}" for v in coeff[:,0]])))
        for site, group in test.groupby(location):
            tr, te = train[location] == site, group.index
            X = design(x.loc[tr,full])
            X_test = design(xt.loc[te,full])
            plain_pred = X_test @ np.linalg.lstsq(X, y[tr], rcond=None)[0]
            check_scores(yt[te], plain_pred, plain_scores.loc[(ds,site)])
            root_y = np.sqrt(y[tr])
            coeff = np.linalg.lstsq(X, root_y, rcond=None)[0]
            correction = np.mean((root_y - X @ coeff) ** 2, axis=0)
            root_pred = np.maximum(X_test @ coeff, 0) ** 2 + correction
            check_scores(yt[te], root_pred, regressions.loc[("Square-root regression",ds,site)])
            # Build the documented design independently of the forecasting script.
            expanded_cols = ["PM2.5","PM10","CO","NO2","O3","PM25_lag1","PM25_lag2","PM25_lag3","PM25_roll24"]
            if ds == "beijing":
                expanded_cols += ["RAIN","WSPM","PRES"]
            expanded = []
            for frame in (x.loc[tr,full], xt.loc[te,full]):
                selected_values = frame[expanded_cols].to_numpy()
                expanded.append(np.column_stack((frame, selected_values**2, np.log1p(selected_values))))
            train_matrix, test_matrix = expanded
            center, response_mean = train_matrix.mean(axis=0), y[tr].mean(axis=0)
            weights = lstsq(train_matrix - center, y[tr] - response_mean, cond=1e-6)[0]
            expanded_pred = (test_matrix - center) @ weights + response_mean
            check_scores(yt[te], expanded_pred, regressions.loc[("Transformed regression",ds,site)])
            if site == example:
                print(site, "1 h square-root correction",correction[0])
                target_time = group.Date + pd.Timedelta(hours=1)
                history = pd.DataFrame({"Observed":yt[te,0], "Plain multiple OLS":plain_pred[:,0],
                                        "Square-root OLS":root_pred[:,0], "Feature-transformed OLS":expanded_pred[:,0]},
                                       index=target_time)
                history = history.sort_index().asfreq("h")
                history = history.loc[history.index < history.index.min() + pd.Timedelta(days=7)]
                hours = (history.index-history.index[0]).total_seconds()/3600
                for col, color, style in [("Observed","#272727","-"),("Plain multiple OLS","#267e93","--"),
                                          ("Square-root OLS","#ad522e",":"),("Feature-transformed OLS","#71498e","-.")]:
                    ax.plot(hours,history[col],label=col,color=color,ls=style,lw=1.35)
                ax.set(title=f"{site} · first test week ({history.index[0]:%b %Y})",ylabel="PM2.5 (µg/m³)",xlim=(0,167))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="outside upper center", fontsize=8)
    axes[1].set_xlabel("Hours since the first forecast target")
    figure = ROOT / "report/exhibits/regression_forecasts.pdf"
    fig.savefig(figure)
    copyfile(figure, ROOT / "report/overleaf/images" / figure.name)
    plt.close(fig)


if __name__ == "__main__":
    main()
