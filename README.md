# Forecasting solar energy injected into Portugal's grid

Can a weather-aware model beat a forecast that repeats the previous reading? On **94 held-out days**, the best model reduced mean absolute error from **187.84 to 82.11 MWh**. The comparison measures the combined effect of weather, calendar and historical features.

![Observed and estimated energy on the holdout dates](holdout.png)

## Evaluation

We trained on 1,082 daily observations from January 2023 through December 2025 and evaluated on available dates from 1 January to 19 April 2026. A day includes only hours with forecast shortwave radiation above 20 W/m?. The target is energy injected during those hours.

| Model | MAE (MWh) | RMSE (MWh) | R? |
| --- | ---: | ---: | ---: |
| Histogram gradient boosting | 82.11 | 114.05 | 0.875 |
| Random forest | 85.04 | 116.51 | 0.869 |
| Ridge | 104.22 | 126.62 | 0.845 |
| RBF support vector regression | 120.24 | 159.27 | 0.755 |

[Predictions and metrics](results/) come from a fresh run with scikit-learn 1.8.0. The original notebook run gave R? 0.877 for gradient boosting. The ranking was unchanged.

## Where did the model fail?

Gradient boosting beat the previous reading on **65 of 94 days**. In March it won on only 17 of 31 days and overestimated injection by an average of 87.86 MWh. The improvement in mean error hides a tendency to forecast too much energy.

| 2026 period | Days | Previous reading MAE | Boosting MAE | Mean signed error |
| --- | ---: | ---: | ---: | ---: |
| January | 31 | 169.54 | 59.25 | +4.89 |
| February | 18 | 177.96 | 68.98 | +61.67 |
| March | 31 | 216.78 | 107.69 | +87.86 |
| April through the 19th | 14 | 177.01 | 92.97 | +42.52 |

All values are in MWh. Signed error is prediction minus observation. The gaps in the chart cover 19?28 February and 1?5 April. Excluding the first observation after each gap reduces the relative MAE improvement from **56.3% to 54.2%**. This check addresses the previous-reading baseline only. Longer rolling windows can still span gaps.

Run `python audit.py` with standard Python to reproduce the table without fitting a model. The [SQLite query](errors.sql) computes the previous observation before filtering to the holdout dates.

## Reproduce the comparison

With an activated Python virtual environment, run from the repository root.

```bash
python -m pip install -r requirements.txt
python train.py
```

[train.py](train.py) uses the included [daily snapshot](daily.csv). The [notebook](forecast.ipynb) contains the original data preparation in Portuguese. To rebuild from raw data, export the semicolon-separated distribution grid injection file from [E-REDES](https://e-redes.opendatasoft.com/) as `energia-injetada-na-rede-de-distribuicao.csv` in the project root. The notebook requests archived weather and historical forecasts from [Open-Meteo](https://open-meteo.com/). Updated exports may change the dates and scores.

## What the backtest assumes

- Six locations contribute equally to the national weather estimate. Installed capacity differs across regions.
- The model uses forecast variables, calendar fields and lagged observations. Actual weather and forecast errors are reserved for diagnostics.
- The rolling evaluation assumes previous measurements are available. Shifts count rows, so gaps can extend the lag beyond one calendar day. Historical forecast data does not establish a fixed operational issue time.
- The same short holdout ranks the four models. A full year of rolling evaluation would better measure seasonal performance.

Academic project at ISCTE. Data sources include E-REDES and Open-Meteo. The daily table aggregates and transforms their data.
