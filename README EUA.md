# Day-ahead direction of EU carbon allowance prices

Can yesterday's market data tell us whether the EU carbon price will go up or down tomorrow? This project tests that on 963 trading days of EU Allowance (EUA) prices, comparing linear models with a CNN autoencoder.

Self-initiated research project, MSc Business Analytics, University of Edinburgh Business School (2025 to 2026). Supervised by Professor Luca Taschini (carbon markets) and Dr Adam Ntakaris (machine learning).


## Results

- **54.1% directional accuracy** for the best model (CNN autoencoder, 250-day expanding window) across 11 test periods, against 51.4% for an AR(1) baseline on the same windows. The carbon price is close to a coin flip, but not completely random.
- **Recent data beat more data.** A 250-day training window did better than longer ones, because the market changes with regulation and the energy mix.
- **Every data area helped.** Energy, trader positioning, auctions, options and their interactions all added to the CNN's accuracy.
- **Settings interact.** Combining the best setting from each separate test made the model 0.76 points worse than the default settings. Tuning settings together, or keeping the defaults, is safer.

## Data

69 features from five areas, each lagged by one day so the model only uses information available before the prediction.

| Area | Examples |
| --- | --- |
| Energy futures | TTF gas, API2 coal, Brent crude, German power, spark and dark spreads |
| Trader positioning | Commitments of Traders (COT) positions, as z-scores |
| Auctions | Auction premium, cover ratio surprise |
| Options | Implied volatility, 25-delta risk reversal, variance risk premium |
| Interactions | Cross-area terms, such as gas moves when speculator positions are extreme |

The data files are not included in this repository. The notebooks expect `consolidated_db.csv` in the main folder, and `da_model_dataset.csv` and `eua_front_year.csv` in an `uploads` folder.

## Notebooks

Run them in this order.

| Notebook | What it does |
| --- | --- |
| `data.ipynb` | Loads and cleans prices, builds log returns and lagged features, and fits the first day-ahead models (AR(1) and energy futures) |
| `data+lm.ipynb` | Adds auction and options features and compares the linear models |
| `nlm.ipynb` | Builds non-linear features (squared terms, regime flags, cross-area interactions) and selects them with Lasso and Elastic Net |
| `cnn- ilm.ipynb` | Evaluates linear models over expanding windows, then trains the CNN autoencoder on four feature pools |
| `improve.ipynb` | Tests weight initialisation, gradient clipping and normalisation, including a custom learnable normalisation layer |

## Requirements

Python 3 with:

```
pip install pandas numpy scipy statsmodels scikit-learn tensorflow matplotlib seaborn
```
