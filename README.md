# Indian Gold Price Predictor – AI-Based Gold Price Prediction System

All dashboard gold prices, model targets, forecasts, charts and evaluation errors use **Indian Rupees (₹) per 10 grams**.

## Important data disclosure
The included 1,200-row CSV is a **synthetic demonstration dataset**, not genuine historical market data. Its original international demo values have been converted mathematically to INR/10g using the row's USD/INR rate. The `Data_Source` field explicitly identifies these rows as synthetic. Conversion does not make synthetic records genuine.

To use real historical data:
- In the Streamlit sidebar, choose **Download latest real data**. The app downloads Yahoo Finance COMEX gold futures (`GC=F`) and USD/INR (`INR=X`), aligns the historical exchange rate by date, and converts the OHLC prices to INR/10g.
- Or upload a CSV and select whether its price data is already INR/10g or USD/troy ounce. USD uploads must include the historical `USD_INR` rate for each date.

Yahoo Finance GC=F is an international futures reference, not the Indian retail 22K/24K jeweller price. Indian retail prices can include purity differences, duties, GST and local premiums. Do not label GC=F as official Indian retail rates.

## Conversion formula
`INR per 10g = USD per troy ounce × historical USD/INR × 10 / 31.1034768`

`1 troy ounce = 31.1034768 grams`.

The model is trained on the converted `Gold_Price` target in INR/10g. USD/INR remains an internal feature.

## Files
- `app.py` – Streamlit dashboard, INR formatting, charts, upload and real-data refresh
- `model.py` – conversion helper, preprocessing, Random Forest training, metrics and forecast
- `dataset.csv` – 1,200 labelled synthetic demo rows converted to INR/10g
- `requirements.txt` – Python dependencies
- `README.md` – setup and documentation

## Run
Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## ML workflow
1. Parse dates, validate columns, remove duplicate dates and handle missing values.
2. Convert any USD/troy-ounce inputs using the corresponding historical USD/INR rate.
3. Create date, lag and rolling-average features.
4. Split chronologically (80% train, 20% test).
5. Train Random Forest Regression on INR/10g target values.
6. Evaluate MAE, MSE, RMSE and R².
7. Recursively forecast up to 90 future business days in INR/10g.

## CSV upload format
Required columns: `Date, Open, High, Low, Close, Volume, USD_INR, Gold_Price`.
When uploading, choose the correct unit in the sidebar. For USD/troy-ounce data, the exchange-rate column must contain historical INR per USD values. Do not mix spot and futures prices, or mix units across rows.

## Limitations
Forecasts are estimates, not guaranteed market prices or investment advice. Recursive forecasting errors may accumulate. Holdout metrics do not guarantee future accuracy. The model does not independently forecast future USD/INR, taxes, duties, purity premiums or local Indian retail spreads.
