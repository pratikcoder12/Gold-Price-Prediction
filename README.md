# Gold Price Predictor – AI-Based Gold Price Prediction System

A beginner-friendly Streamlit project that explores gold-price trends and builds a Random Forest Regression model.

## Important dataset disclosure

The bundled `dataset.csv` contains **1,200 synthetic demonstration records**. It is generated for testing the complete application and is **not genuine historical market data**. The `Data_Source` column labels every row as `SYNTHETIC_DEMO_NOT_REAL_MARKET_DATA`.

The project includes two ways to use genuine data:
1. In the app sidebar, click **Download latest real data** to retrieve up to 10 years of daily COMEX gold futures (`GC=F`) and USD/INR (`INR=X`) from Yahoo Finance. This requires internet and Yahoo Finance availability.
2. Upload a CSV containing the required columns.

The optional Yahoo Finance series is COMEX gold futures in USD per troy ounce. It is not the same as Indian retail gold prices in INR per 10 grams. Local retail prices also include currency conversion, taxes, purity and local premiums. Review the data provider's terms before redistributing downloaded data.

## Project structure

- `app.py` – Streamlit dashboard, charts, data upload and forecast controls
- `model.py` – data cleaning, feature engineering, Random Forest training, evaluation and forecasting
- `dataset.csv` – 1,200 clearly labelled synthetic demonstration rows
- `requirements.txt` – Python dependencies

## Run locally

Python 3.9 or newer is recommended.

```bash
# 1. Extract the ZIP and open a terminal in the project folder
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

# 2. Install packages
pip install -r requirements.txt

# 3. Start the dashboard
streamlit run app.py
```

The browser should open automatically. If not, open the local URL printed by Streamlit (usually http://localhost:8501).

## Machine-learning workflow

1. Validate required columns, parse dates, remove duplicate dates and handle missing numeric values.
2. Create calendar features and lag/rolling features using previous gold prices.
3. Split chronologically: first 80% for training and last 20% for testing.
4. Train a Random Forest Regressor.
5. Report MAE, MSE, RMSE and R² on the holdout set.
6. Forecast future business days recursively from the latest observed price.

## CSV format

Required columns: `Date, Open, High, Low, Close, Volume, USD_INR, Gold_Price`.

- `Date`: date in `YYYY-MM-DD` format
- OHLC and `Gold_Price`: numeric price, preferably USD per troy ounce
- `Volume`: traded volume (if unavailable, use blank values; the app fills missing numeric values)
- `USD_INR`: INR per USD exchange rate (if unavailable, it is imputed)

For an uploaded genuine dataset, make sure `Gold_Price` consistently uses the same unit and market throughout the file. Do not mix spot prices, futures prices, INR/10g and USD/oz.

## Notes and limitations

- A Random Forest is a learning baseline, not a reliable long-range financial forecasting system.
- Future forecasts are recursive; errors can accumulate as the horizon grows.
- Historical holdout metrics do not guarantee future performance.
- Market prices can change sharply due to interest rates, currency movements, geopolitics, liquidity and other factors.
- This is an educational tool, not investment advice.
