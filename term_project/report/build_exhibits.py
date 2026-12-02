"""Rebuild the report figures, LaTeX tables and six-way test summary from saved results."""
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
OUT = REPORT / "exhibits"
RESULTS = ROOT / "results"
MODELS = ["Mean", "Persistence", "Simple regression", "Linear Regression", "Ridge",
          "Pooled MLR (all)", "Pooled MLR (selected)", "Square-root regression", "Transformed regression","ARIMA", "SARIMA", "Random Forest", "Neural Network"]
LABELS = ["Training mean", "Persistence", "Simple OLS", "Multiple OLS", "Ridge",
          "Pooled MLR (all)", "Pooled MLR (selected)", "Square-root OLS","Feature-transformed OLS", "ARIMA", "SARIMA", "Random forest", "MLP"]
KEY = ["dataset", "location", "horizon", "model"]
METRICS = ["rmse", "mae", "r2", "mse"]
HOURS = [1, 6, 24]


def scores():
    simple = pd.read_csv(RESULTS / "integration/current_baselines.csv")
    rf = pd.read_csv(ROOT / "baseline_results.csv").query('model == "Random Forest"')
    nn = pd.read_csv(RESULTS / "nn/nn_all_runs.csv").query('model == "Neural Network"')
    frames = [simple, rf, nn, pd.read_csv(RESULTS / "regressions/by_location.csv"),
              pd.read_csv(RESULTS / "mlr/by_location.csv")]
    for model in ("ARIMA", "SARIMA"):
        frames.append(pd.read_csv(RESULTS / model.lower() / "by_location.csv").assign(model=model))
    runs = pd.concat(frames, ignore_index=True)
    runs["mse"] = runs.rmse ** 2
    assert np.isfinite(runs[METRICS]).all().all()
    for (dataset, field) in [("global", "City"), ("beijing", "station")]:
        counts = pd.read_csv(ROOT / f"processed/{dataset}_test_info.csv")[field].value_counts()
        part = runs[runs.dataset == dataset]
        for name in MODELS:
            cells = part[part.model == name]
            expected = pd.MultiIndex.from_product([sorted(counts.index), HOURS], names=["location", "horizon"])
            groups = cells.groupby(["location", "horizon"])
            pd.testing.assert_index_equal(groups.size().index, expected)
            if name in ["Random Forest", "Neural Network"]:
                assert all(sorted(seeds) == list(range(5)) for _, seeds in groups.seed)
            else:
                assert (groups.size() == 1).all()
            size = cells.dropna(subset=["n_test"])
            assert (size.n_test == size.location.map(counts)).all()
    by_site = runs.groupby(KEY)[METRICS].mean().reset_index()
    summary = by_site.groupby(["dataset", "horizon", "model"])[METRICS].mean().reset_index()
    original = pd.read_csv(RESULTS / "integration/current_model_comparison.csv")
    audit = original.merge(summary, on=["dataset", "horizon", "model"], validate="one_to_one")
    assert len(audit) == len(original) == 30
    for metric in ("rmse", "r2", "mae"):
        np.testing.assert_allclose(audit[metric+"_x"], audit[metric+"_y"], rtol=1e-9)
    summary.to_csv(REPORT / "model_comparison.csv", index=False)
    return summary, by_site


def write_rows(filename, rows):
    (OUT / filename).write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


def make_tables(summary, by_site):
    for ds in ("global", "beijing"):
        part = summary[summary.dataset == ds].set_index(["model", "horizon"])
        for metrics in [("rmse", "r2"), ("mae", "mse")]:
            rows = []
            for name, label in zip(MODELS, LABELS):
                row = [label]
                for metric in metrics:
                    for h in HOURS:
                        vals = part.xs(h, level="horizon")[metric]
                        val = vals[name]
                        s = f"{val:.2f}" if metric == "mse" else f"{val:.3f}"
                        if val == (vals.max() if metric=="r2" else vals.min()):
                            s = r"\textbf{" + s + "}"
                        row.append(s)
                rows.append(row)
            write_rows(f"{ds}_{metrics[0]}.tex", rows)
    pooled = pd.read_csv(RESULTS / "mlr/pooled_scores.csv")
    pooled["h"] = pooled.Horizon.str.removesuffix("hr").astype(int)
    pooled = pooled.set_index(["Dataset", "h", "Features"])
    rows = []
    for dataset in ("Global", "Beijing"):
        for h in HOURS:
            row = [dataset, str(h)]
            for feature_set in ("All", "Selected"):
                values = pooled.loc[(dataset, h, feature_set)]
                row.extend(f"{values[metric]:.3f}" for metric in ("RMSE", "R2", "MAE"))
            rows.append(row)
    write_rows("mlr_pooled.tex", rows)
    rows = []
    fits = summary.set_index(["dataset", "horizon", "model"])
    for dataset in ("global", "beijing"):
        for h in HOURS:
            row = [dataset.title(), str(h)]
            for model in ("Linear Regression", "Square-root regression", "Transformed regression"):
                values = fits.loc[(dataset, h, model)]
                row.extend(f"{values[metric]:.3f}" for metric in ("rmse", "r2", "mae"))
            rows.append(row)
    write_rows("transformed_comparison.tex", rows)
    rows = []
    for dataset in ("global", "beijing"):
        for h in HOURS:
            persistence = fits.loc[(dataset, h, "Persistence"), "rmse"]
            row = [dataset.title(), str(h), f"{persistence:.3f}"]
            for model in ("ARIMA", "SARIMA"):
                values = fits.loc[(dataset, h, model)]
                row.extend(f"{values[metric]:.3f}" for metric in ("rmse", "r2", "mae"))
            rows.append(row)
    write_rows("time_series_comparison.tex", rows)
    for model, filename in [("Random Forest", "forest_comparison.tex"), ("Neural Network", "mlp_comparison.tex")]:
        rows = []
        for dataset in ("global", "beijing"):
            for h in HOURS:
                persistence = fits.loc[(dataset, h, "Persistence"), "rmse"]
                fit = fits.loc[(dataset, h, model)]
                rows.append([dataset.title(), str(h), f"{persistence:.3f}", f"{fit.rmse:.3f}",
                             f"{fit.mae:.3f}", f"{fit.r2:.3f}"])
        write_rows(filename, rows)
    geo = []
    label = dict(zip(MODELS, LABELS))
    for (ds, name), group in by_site[by_site.horizon == 24].groupby(["dataset","location"],sort=True):
        q = group.set_index("model")
        best = q.rmse.idxmin()
        geo.append([ds.title(), name, f"{q.at['Persistence','rmse']:.2f}", f"{q.at['Linear Regression','rmse']:.2f}",
                    f"{q.at['Linear Regression','r2']:.3f}",label[best], f"{q.at[best,'rmse']:.2f}"])
    write_rows("locations.tex",geo)


def make_forest_figure(by_site):
    six_hour = by_site[by_site.horizon == 6]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.05), sharex=True, layout="constrained")
    for ax, dataset, title in zip(axes, ("global", "beijing"), ("Global cities", "Beijing stations")):
        rmse = six_hour[six_hour.dataset == dataset].pivot(index="location", columns="model", values="rmse")
        gain = (100 * (1 - rmse["Random Forest"] / rmse["Persistence"])).sort_values()
        ax.barh(gain.index, gain, height=.55, color="#377187")
        ax.set(title=title, xticks=[0, 5, 10, 15, 20])
        ax.tick_params(axis="both", labelsize=8, length=0)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
    fig.supxlabel("Reduction in six-hour test RMSE relative to persistence (%)", fontsize=10)
    fig.savefig(OUT / "forest_six_hour.pdf")
    plt.close(fig)


def make_time_series_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.25), sharex=True)
    styles = [("ARIMA", "o", "#235d78", 0.14), ("SARIMA", "D", "#a1461e", -0.14)]
    for ax, dataset, title in zip(axes, ("global", "beijing"), ("Global cities", "Beijing stations")):
        rmse = summary[summary.dataset == dataset].pivot(index="horizon", columns="model", values="rmse").loc[HOURS]
        ax.axvline(0, color="#555555", lw=1)
        for model, marker, color, offset in styles:
            gain = 100 * (1 - rmse[model] / rmse["Persistence"])
            for row, value in enumerate(gain):
                y = 2 - row + offset
                ax.plot(value, y, marker=marker, ms=5, color=color, label=model if row == 0 else None)
                ax.annotate(f"{value:+.1f}%", (value, y), xytext=(6, 0),
                            textcoords="offset points", va="center", color=color, fontsize=8)
        ax.set(title=title, yticks=[2, 1, 0], yticklabels=["1 h", "6 h", "24 h"],
               ylim=(-0.38, 2.38), xlim=(-40, 17), xticks=[-40, -30, -20, -10, 0, 10])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.supxlabel("Reduction in test RMSE relative to persistence (%)", fontsize=10, y=.03)
    fig.subplots_adjust(left=.07, right=.99, top=.72, bottom=.24, wspace=.23)
    fig.savefig(OUT / "time_series_rmse.pdf")
    plt.close(fig)


def make_figures():
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"axes.titlesize":10})
    fig, axes = plt.subplots(1,2, figsize=(7.5,2.55),layout="constrained")
    cols = ["PM2.5","PM10","CO","NO2","O3","PM25_lag1","PM25_roll24"]
    for ax, ds in zip(axes,("global","beijing")):
        corr = pd.read_csv(ROOT/f"eda/tables/{ds}_forecast_correlations.csv",index_col=0).loc[cols]
        ax.imshow(corr, vmin=-1,vmax=1,cmap="RdBu_r", aspect="auto")
        ax.set(xticks=range(3),xticklabels=["1 h","6 h","24 h"],yticks=range(len(cols)),
               yticklabels=["PM2.5","PM10","CO","NO₂","O₃","1 h lag","24 h mean"],title=ds.title())
        for (i,j),r in np.ndenumerate(corr.to_numpy()):
            ax.text(j,i,f"{r:.2f}",ha="center",va="center",color="white" if abs(r)>.67 else "black",fontsize=8)
    fig.savefig(OUT/"training_correlations.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(7.5,4.0),layout="constrained")
    for col,ds in enumerate(("global","beijing")):
        x = pd.read_csv(ROOT/f"processed/X_{ds}_train.csv",usecols=["PM2.5"])["PM2.5"]
        cutoff = x.quantile(.99)
        ax = axes[0,col]
        ax.hist(x, bins=np.linspace(0,cutoff,36), color="#377187",weights=np.full(len(x),100/len(x)))
        ax.axvline(x.median(),color="#ad4f26",lw=1.6,ls="--")
        ax.set(title=f"{ds.title()} training observations",xlabel="PM2.5 (µg/m³)",ylabel="% of all rows per bin")
        months=pd.read_csv(ROOT/f"eda/tables/{ds}_month_patterns.csv")
        weighted=(months["mean"]*months["count"]).groupby(months.month).sum()/months.groupby("month")["count"].sum()
        ax=axes[1,col]
        ax.plot(weighted.index,weighted,marker="o",ms=4,color="#377187")
        ax.set(xlim=(.7,12.3),xticks=[1,3,6,9,12],xlabel="Calendar month",ylabel="Mean PM2.5 (µg/m³)")
    fig.savefig(OUT/"training_profiles.pdf")
    plt.close(fig)
    p=pd.read_csv(RESULTS/"nn/nn_test_predictions.csv").query("horizon==24")
    fig,axes=plt.subplots(2,2,figsize=(7.5,4.4),layout="constrained")
    for col,(ds,loc) in enumerate([("global","London"),("beijing","Dongsi")]):
        data=p[(p.dataset==ds)&(p.location==loc)]
        y=data.actual.to_numpy()
        pred=data.nn_pred.to_numpy()
        for ax,xx,yy,ylab in [(axes[0,col],y,pred,"Predicted PM2.5"),(axes[1,col],pred,y-pred,"Observed − predicted")]:
            ax.hexbin(xx,yy,gridsize=30,bins="log",mincnt=1,cmap="Blues",linewidths=.15)
            ax.set_ylabel(ylab)
        bounds=[min(y.min(),pred.min()),max(y.max(),pred.max())]
        axes[0,col].plot(bounds,bounds,ls="--",lw=1,color="#ad4f26")
        axes[0,col].set(title=f"{loc} · {len(y):,} forecasts",xlabel="Observed PM2.5")
        axes[1,col].axhline(0,ls="--",lw=1,color="#ad4f26")
        axes[1,col].set_xlabel("Predicted PM2.5")
        high=y>=np.quantile(y,.9)
        print(loc,"top decile mean residual",np.mean((y-pred)[high]),"overall",np.mean(y-pred))
    fig.savefig(OUT/"forecast_diagnostics.pdf")
    plt.close(fig)


def make_conclusion_figure(summary):
    labels = {"Pooled MLR (all)": "Pooled multiple linear regression",
              "Random Forest": "Random forest", "Simple regression": "Simple linear regression",
              "Neural Network": "Neural network", "Ridge": "Ridge regression"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.3), sharex=True, layout="constrained")
    for ax, dataset, title in zip(axes, ("global", "beijing"), ("Global · 6 cities", "Beijing · 12 stations")):
        for row, horizon in enumerate(HOURS):
            scores = summary[(summary.dataset == dataset) & (summary.horizon == horizon)]
            best = scores.loc[scores.rmse.idxmin()]
            baseline = scores.loc[scores.model == "Persistence", "rmse"].iloc[0]
            improvement = 100 * (1 - best.rmse / baseline)
            y = 2 - row
            ax.barh(y, improvement, height=.32, color="#377187")
            ax.text(0, y + .22, labels[best.model], fontsize=8, va="bottom")
            ax.text(improvement + .35, y, f"{improvement:.1f}%", fontsize=9, va="center")
        ax.set(title=title, yticks=[2, 1, 0], yticklabels=["1 h", "6 h", "24 h"],
               xlim=(0, 22), ylim=(-.4, 2.65), xticks=[0, 5, 10, 15, 20])
        ax.tick_params(length=0, labelsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.15)
    fig.supxlabel("Reduction in average test RMSE compared with persistence (%)", fontsize=10)
    fig.savefig(OUT / "conclusion_model_gains.pdf")
    plt.close(fig)


def refresh_overleaf_tables():
    main = REPORT / "overleaf/main.tex"
    source = main.read_text()
    for table in OUT.glob("*.tex"):
        start = f"% BEGIN GENERATED {table.name}\n"
        end = f"% END GENERATED {table.name}\n"
        if source.count(start) != 1 or source.count(end) != 1:
            raise ValueError(f"Expected one marked block for {table.name} in {main}")
        first = source.index(start) + len(start)
        last = source.index(end, first)
        source = source[:first] + table.read_text() + source[last:]
    if source != main.read_text():
        updated = main.with_suffix(".tex.tmp")
        updated.write_text(source)
        updated.replace(main)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    summary, by_site = scores()
    make_tables(summary, by_site)
    make_forest_figure(by_site)
    make_time_series_figure(summary)
    make_conclusion_figure(summary)
    make_figures()
    refresh_overleaf_tables()
    for figure in OUT.glob("*.pdf"):
        copyfile(figure, REPORT / "overleaf/images" / figure.name)
    copyfile(RESULTS / "nn/fig_training_curve_example.png", REPORT / "overleaf/images/fig_training_curve_example.png")
