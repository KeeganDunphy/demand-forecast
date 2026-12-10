# Demand Forecast

How many bike rentals should an operator plan for tomorrow? This project compares a calendar-and-lag regression model with two simple forecasting rules using daily Capital Bikeshare counts.

The selected model reduced mean absolute error by **33.8% against the same day last week** on a 92-day test period. It improved on the trailing seven-day mean by 7.5%.

[Interactive case study](https://sites.google.com/view/keegan-d-portfolio/demand-forecast)

![Forecast error on the same 92 test days](reports/results.svg)

## Run the analysis

Use Python 3.12. The 731-row source dataset is included, so the analysis itself runs offline after installing dependencies.

```shell
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python analysis.py
python verify.py
python render_results.py
```

Commands can be run from any working directory. Results are written next to the script in `reports/results.json` and `web-data.json`. GitHub Actions repeats the analysis and evidence checks on pushes and pull requests.

## How the comparison works

1. Keep the dates in order. Training ends June 30, 2012, validation covers July through September, and the final 92 days are reserved for testing.
2. Build features from calendar information and observed rentals from earlier days. Exclude `casual` and `registered`, which add up to the target, and same-day observed weather.
3. Compare last week's count, a trailing seven-day mean, and ridge regression with penalties of 1, 10, and 100. Fit scaling statistics on training rows only.
4. Select the model using validation MAE. Refit the selected ridge model on training plus validation, then evaluate the test period.

Each forecast is one day ahead. Rentals from yesterday are available when forecasting today. This protocol does not measure a 92-day forecast made all at once.

| Method | Test MAE, rentals/day | Test WAPE |
| --- | ---: | ---: |
| Same day last week | 1,457.59 | 28.22% |
| Trailing seven-day mean | 1,043.14 | 20.19% |
| Calendar + lag ridge, alpha 10 | 965.06 | 18.68% |

## Why these choices

A seasonal rule gives the model a meaningful comparison. A chronological split prevents later demand from influencing earlier predictions. Ridge regression makes the effect of calendar and recent demand easy to inspect without a large training pipeline.

The portfolio's capacity slider is an illustrative calculation based on these saved predictions. Daily rental volume measures service demand, and the experiment does not establish fleet requirements or operational savings. Weather forecasts, special events, and a second dataset would be useful follow-up work.

## Files worth opening

- `analysis.py` contains the features, model fitting, selection, and metrics.
- `verify.py` recomputes MAE from saved predictions and checks the test rows.
- `reports/results.json` records splits, baseline results, and limitations.
- `render_results.py` rebuilds the README chart from that report.

## Data

Fanaee-T, H. (2013), *Bike Sharing*, UCI Machine Learning Repository, DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0. `data/day.csv` contains daily records from 2011–2012. Attribution and the source download are in [data/README.md](data/README.md).
