# Forecasting hourly PM2.5 in six cities and twelve Beijing stations

## Problem statement

An air-quality reading tells us how polluted the air is now. How far ahead can it help us anticipate a change? We use measurements available at a given hour to forecast **PM2.5 at the same location 1, 6 and 24 hours later**. PM2.5 is the mass of fine airborne particles up to about 2.5 micrometers in diameter per cubic meter of air (µg/m³). For example, a forecast made at noon in London predicts concentrations in London at 1 p.m., 6 p.m. and noon the next day.

## Datasets

| Dataset | Coverage | What one raw row records | Raw rows |
| --- | --- | --- | ---: |
| [Global Air Quality, Kaggle](https://www.kaggle.com/datasets/youssefelebiary/global-air-quality-2023-6-cities) | Brasília, Cairo, Dubai, London, New York and Sydney, January–December 2023 | One city’s pollutant readings and air quality index (AQI) for one hour | 52,560 |
| [Beijing Multi-Site Air Quality, UCI](https://doi.org/10.24432/C5RK5G) | 12 stations in Beijing, March 2013–February 2017 | One station’s pollutant readings and associated weather measurements for one hour | 420,768 |

Both datasets record PM2.5, PM10, carbon monoxide, nitrogen dioxide, sulfur dioxide and ozone. Beijing adds temperature, pressure, dew point, rainfall, wind speed and wind direction. We exclude Global’s AQI from the predictors. [Raw CSV files](datasets/)

## What we compare

We ask whether recent PM2.5 history, other pollutants, time of day and local weather improve forecasts, and whether the same method works best an hour ahead and a day ahead. Global provides a comparison across cities, while Beijing shows how performance varies among stations within one region.

At each horizon, models forecast the same held-out observations. We compare them with two baselines at each location. **Persistence** repeats the latest PM2.5 reading. **Training mean** predicts the location’s average training target for that horizon. We calculate forecast error separately for each location, then average equally across the six cities or twelve stations. Lower root mean squared error (RMSE) means the forecasts were closer to the observed concentrations, with larger misses weighted more heavily. [Full test scores](report/model_comparison.csv)

## Final term project report

The [report PDF](report/term_project_report.pdf) compares thirteen forecasting specifications across 18 locations. The [LaTeX source](report/term_project_report.tex), [Overleaf upload folder](report/overleaf), and [full test scores](report/model_comparison.csv) accompany the report. The comparison includes the original five methods, simple OLS, ridge, square-root response regression, feature-transformed regression, ARIMA, SARIMA, and Disha Dhangar’s two [pooled MLR fits](mlr.ipynb). Run the MLR notebook from the term project directory to regenerate its [pooled scores](results/mlr/pooled_scores.csv) and [per-location scores](results/mlr/by_location.csv). The report uses the latter for comparison with the other models.

From the repository root, with the processed exports, original model outputs, NumPy, pandas, scikit-learn, statsmodels and Matplotlib available, run:

~~~bash
python3 term_project/sarima_model.py --model arima
python3 term_project/sarima_model.py --model sarima
python3 term_project/regression_comparison.py
python3 term_project/feature_selection.py
python3 term_project/report/build_exhibits.py
python3 term_project/report/check_regression_fits.py
cd term_project/report
tectonic term_project_report.tex
~~~

The supplied tables and figures allow LaTeX compilation without a modeling environment. For Overleaf, upload [main.tex](report/overleaf/main.tex) and the [images folder](report/overleaf/images) together at the project root. The standalone main file contains all report tables.

## Integrated updates — November 17, 2026

The local branch includes the six upstream commits through `de819d26`. See [INTEGRATION_REVIEW.md](INTEGRATION_REVIEW.md) for changes and verification, and [SLIDE_UPDATES.md](SLIDE_UPDATES.md) for presentation wording.

- Inputs now include PM2.5 lags at 1, 2, and 3 hours, a trailing 24-hour mean, and cyclical hour/month features.
- Global has 14 predictors, 39,102 training rows, and 13,104 test rows. Beijing has 35 predictors, 236,547 training rows, and 79,830 test rows.
- `baseline_model.ipynb` implements mean, persistence, linear regression, and random forest per location/horizon.
- `3lnn_model.ipynb` implements a one-hidden-layer PyTorch MLP with chronological validation, tuning, five seeds, and permutation importance.
- [Current comparison](results/integration/CURRENT_RESULTS.md) combines recalculated simple baselines with checked saved NN results on the current test rows. It includes the current random-forest rerun integrated on November 18.

## Preprocessing

`data_processing.ipynb` contains the existing cleaning and chronological train/test export workflow. Its outputs are in `processed/`. Run that notebook from `term_project/` if regenerating the inputs. The EDA workflow does not change these files.

## Exploratory data analysis

- **Read the completed analysis:** [eda/EDA_REPORT.md](eda/EDA_REPORT.md).
- **Explore in Jupyter:** [eda.ipynb](eda.ipynb); run its cells in order. The notebook uses the same script and displays the generated figures and tables.
- **Presentation figures:** [eda/figures](eda/figures), with seven PNGs per dataset.
- **Numerical evidence:** [eda/tables](eda/tables), including descriptive statistics, location summaries, Pearson/Spearman correlations, within-location-centered correlations, future-target correlations, and time/calendar means with observation counts.

From the repository root:

```bash
python3 -m pip install -r term_project/requirements-eda.txt
python3 term_project/eda_analysis.py
```

The script also works from other working directories when invoked with its absolute path. Jupyter/IPython is additionally required only for the notebook viewer. Installed analysis-library versions are recorded in `eda/environment.json`.

The script reconstructs current measurements, lag/time features, timestamps, and location labels, then compares every input and target against all four training CSVs and both exported training-metadata files before analyzing them. Analytical plots use precisely those training rows, including the current preprocessing's complete-case and history restrictions and 24-hour boundary gap. Test X/Y files are never loaded by the EDA script. Full raw-data counts in the overview table describe cleaning only.

Global's training period is January–September 2023, so its monthly plot is an incomplete annual profile. Global hourly patterns use UTC rather than each city's local time. Beijing's monthly plot pools multiple training years. All calendar averages describe retained observations; counts are saved to show unequal coverage.

The EDA is descriptive. Run `python3 term_project/feature_selection.py` for the separate linear-regression feature-set comparison. It selects among pre-specified groups on chronological validation data within training. The NN permutation rankings summarize test-set model reliance. See [validation scores](results/feature_selection/validation_summary.csv) and [slide notes](SLIDE_UPDATES.md).

## Checking current model results

### Seasonal ARIMA comparison

Run `python3 term_project/sarima_model.py` with statsmodels (tested with 0.15.0), NumPy, pandas, and scikit-learn. The script fits one univariate SARIMA(1,0,1)(0,1,0,24) per city or station. The 24-hour seasonal difference compares PM2.5 with its value a day earlier. The order was specified in advance. Each fit uses valid hourly PM2.5 observations through the location's last training origin, including hours when unrelated variables are missing. After fitting, the model updates its state as new observations arrive and keeps its coefficients fixed. Missing hours stay on the hourly grid.

The [SARIMA scores](results/sarima/summary.csv) use the same test origins, targets, metrics, and equal location weights as the original five-model comparison. [Per-location results](results/sarima/by_location.csv) include the number of forecasts scored at each horizon.

### Five-model comparison

With scikit-learn installed, run `python3 term_project/review_current_results.py`. This recalculates mean, persistence, and linear-regression scores, checks saved NN targets/baselines and summary aggregation, and writes `results/integration/`. It does not retrain the NN or random forest. The original result files are preserved.
