"""Beginner-friendly gold price forecasting utilities."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "USD_INR", "Gold_Price"]

def load_dataset(path="dataset.csv"):
    """Load, validate and clean the project CSV."""
    data = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for col in REQUIRED_COLUMNS[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date", "Gold_Price"]).sort_values("Date")
    data = data.drop_duplicates(subset=["Date"], keep="last")
    # Fill optional numeric fields with time-series interpolation, then median.
    for col in REQUIRED_COLUMNS[1:]:
        data[col] = data[col].interpolate(limit_direction="both")
        data[col] = data[col].fillna(data[col].median())
    if len(data) < 60:
        raise ValueError("At least 60 valid records are required to train the model.")
    return data.reset_index(drop=True)

def make_features(data):
    """Create date and lag features using only current/past information."""
    frame = data.copy().sort_values("Date").reset_index(drop=True)
    frame["day_number"] = (frame["Date"] - frame["Date"].min()).dt.days
    frame["month"] = frame["Date"].dt.month
    frame["day_of_week"] = frame["Date"].dt.dayofweek
    frame["month_sin"] = np.sin(2*np.pi*frame["month"]/12)
    frame["month_cos"] = np.cos(2*np.pi*frame["month"]/12)
    for lag in [1, 2, 5, 10, 20]:
        frame[f"lag_{lag}"] = frame["Gold_Price"].shift(lag)
    frame["rolling_mean_5"] = frame["Gold_Price"].shift(1).rolling(5).mean()
    frame["rolling_mean_20"] = frame["Gold_Price"].shift(1).rolling(20).mean()
    frame["USD_INR"] = frame["USD_INR"].ffill().bfill()
    feature_cols = [
        "day_number", "month", "day_of_week", "month_sin", "month_cos",
        "lag_1", "lag_2", "lag_5", "lag_10", "lag_20",
        "rolling_mean_5", "rolling_mean_20", "USD_INR"
    ]
    return frame.dropna(subset=feature_cols).reset_index(drop=True), feature_cols

def train_and_evaluate(data, n_estimators=250):
    """Chronological holdout evaluation (no random shuffling)."""
    featured, features = make_features(data)
    split = int(len(featured) * 0.80)
    train, test = featured.iloc[:split], featured.iloc[split:]
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=12, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    model.fit(train[features], train["Gold_Price"])
    predictions = model.predict(test[features])
    mse = mean_squared_error(test["Gold_Price"], predictions)
    metrics = {
        "MAE": mean_absolute_error(test["Gold_Price"], predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(test["Gold_Price"], predictions)
    }
    comparison = test[["Date", "Gold_Price"]].copy()
    comparison["Predicted_Price"] = predictions
    return model, features, metrics, comparison

def forecast_future(data, model, features, forecast_days):
    """Iteratively forecast business days; recursive forecasts become lag inputs."""
    if not isinstance(forecast_days, int) or not 1 <= forecast_days <= 90:
        raise ValueError("Forecast horizon must be between 1 and 90 business days.")
    history = data.sort_values("Date").copy().reset_index(drop=True)
    prices = history["Gold_Price"].astype(float).tolist()
    last_date = pd.Timestamp(history["Date"].max())
    base_date = pd.Timestamp(history["Date"].min())
    fx = float(history["USD_INR"].iloc[-1])
    output = []
    next_date = last_date
    for _ in range(forecast_days):
        next_date = next_date + pd.offsets.BDay(1)
        vals = {
            "day_number": (next_date - base_date).days,
            "month": next_date.month,
            "day_of_week": next_date.dayofweek,
            "month_sin": np.sin(2*np.pi*next_date.month/12),
            "month_cos": np.cos(2*np.pi*next_date.month/12),
            "lag_1": prices[-1],
            "lag_2": prices[-2],
            "lag_5": float(prices[-5]),
            "lag_10": float(prices[-10]),
            "lag_20": float(prices[-20]),
            "rolling_mean_5": float(np.mean(prices[-5:])),
            "rolling_mean_20": float(np.mean(prices[-20:])),
            "USD_INR": fx
        }
        row = pd.DataFrame([{c: vals[c] for c in features}])
        prediction = max(0.01, float(model.predict(row)[0]))
        prices.append(prediction)
        output.append({"Date": next_date, "Predicted_Price": prediction})
    return pd.DataFrame(output)
