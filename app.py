import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from model import load_dataset, train_and_evaluate, forecast_future

st.set_page_config(page_title="Gold Price Predictor", page_icon="🟡", layout="wide")
st.markdown("""
<style>
.stApp {background: radial-gradient(circle at top right, #29200d 0, #111111 42%, #090909 100%); color:#f5f0df;}
section[data-testid="stSidebar"] {background:#17140e;}
h1,h2,h3 {color:#f4c542 !important;}
div[data-testid="stMetric"] {background:#201b10;border:1px solid #80651c;padding:16px;border-radius:12px;}
div[data-testid="stMetric"] label {color:#d9c58c !important;}
.stButton>button {background:#d6a928;color:#111;border:0;border-radius:8px;font-weight:700;}
div[data-testid="stAlert"] {border-radius:10px;}
</style>
""", unsafe_allow_html=True)

st.title("🟡 Gold Price Predictor")
st.caption("AI-based historical trend analysis and experimental price forecasting")
st.warning("Forecasts are estimates for learning and exploration only—not guaranteed market prices or financial advice.")

@st.cache_data
def get_default_data():
    return load_dataset("dataset.csv")

try:
    data = get_default_data()
except Exception as exc:
    st.error(f"Could not load dataset.csv: {exc}")
    st.stop()

with st.sidebar:
    st.header("Data settings")
    st.write("Bundled dataset: **synthetic demonstration data**.")
    st.caption("It is not actual historical market pricing. Import a genuine CSV to replace it.")
    uploaded = st.file_uploader("Upload genuine gold CSV (same required columns)", type=["csv"])
    if uploaded:
        try:
            temp = pd.read_csv(uploaded)
            temp["Date"] = pd.to_datetime(temp["Date"], errors="coerce")
            for c in ["Open","High","Low","Close","Volume","USD_INR","Gold_Price"]:
                temp[c] = pd.to_numeric(temp[c], errors="coerce")
            temp = temp.dropna(subset=["Date","Gold_Price"]).sort_values("Date")
            for c in ["Open","High","Low","Close","Volume","USD_INR","Gold_Price"]:
                if c not in temp: temp[c] = np.nan
                temp[c] = temp[c].interpolate(limit_direction="both").fillna(temp[c].median())
            if len(temp) < 60: st.error("Upload at least 60 valid rows.")
            else: data = temp.reset_index(drop=True)
        except Exception as exc:
            st.error(f"CSV could not be read: {exc}")

    st.divider()
    st.markdown("**Optional real-data refresh**")
    st.caption("Yahoo Finance ticker GC=F (gold futures) and INR=X. Requires internet.")
    if st.button("Download latest real data"):
        try:
            import yfinance as yf
            gold = yf.download("GC=F", period="10y", interval="1d", auto_adjust=False, progress=False)
            fx = yf.download("INR=X", period="10y", interval="1d", auto_adjust=False, progress=False)
            if gold.empty: raise ValueError("Yahoo Finance returned no gold data.")
            if isinstance(gold.columns, pd.MultiIndex): gold.columns = gold.columns.get_level_values(0)
            if isinstance(fx.columns, pd.MultiIndex): fx.columns = fx.columns.get_level_values(0)
            live = gold.reset_index()
            live = live.rename(columns={"Date":"Date","Datetime":"Date","Open":"Open","High":"High","Low":"Low","Close":"Close","Volume":"Volume"})
            live["Date"] = pd.to_datetime(live["Date"]).dt.tz_localize(None)
            if not fx.empty:
                fx2 = fx.reset_index()
                fx_date = "Date" if "Date" in fx2 else "Datetime"
                fx2[fx_date] = pd.to_datetime(fx2[fx_date]).dt.tz_localize(None)
                fx2 = fx2[[fx_date, "Close"]].rename(columns={fx_date:"Date", "Close":"USD_INR"}).sort_values("Date")
                live = pd.merge_asof(live.sort_values("Date"), fx2, on="Date", direction="backward")
            else:
                live["USD_INR"] = np.nan
            live["USD_INR"] = live["USD_INR"].ffill().bfill().fillna(83.0)
            live["Gold_Price"] = live["Close"]
            data = live[["Date","Open","High","Low","Close","Volume","USD_INR","Gold_Price"]].dropna(subset=["Gold_Price"])
            st.success(f"Loaded {len(data):,} genuine Yahoo Finance GC=F rows for this session.")
            st.session_state["live_data"] = data
        except Exception as exc:
            st.error(f"Live download failed: {exc}. Check internet or use a CSV upload.")

if "live_data" in st.session_state and not uploaded:
    data = st.session_state["live_data"]

data = data.sort_values("Date").reset_index(drop=True)
try:
    model, features, metrics, comparison = train_and_evaluate(data)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

latest = float(data["Gold_Price"].iloc[-1])
previous = float(data["Gold_Price"].iloc[-2])
change = latest - previous
currency = "USD / troy oz"
st.subheader("Dashboard overview")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Latest dataset price", f"${latest:,.2f}", f"{change:+,.2f}")
c2.metric("Records available", f"{len(data):,}")
c3.metric("Latest date", pd.Timestamp(data["Date"].iloc[-1]).strftime("%d %b %Y"))
c4.metric("Model R²", f"{metrics['R2']:.3f}")
st.caption(f"Price unit: {currency}. USD_INR is an auxiliary exchange-rate feature, not an INR conversion of the displayed gold price.")

st.subheader("Historical gold price")
hist_fig = go.Figure()
hist_fig.add_trace(go.Scatter(x=data["Date"], y=data["Gold_Price"], mode="lines", name="Gold price", line=dict(color="#e6b93f", width=2)))
hist_fig.update_layout(template="plotly_dark", height=380, margin=dict(l=10,r=10,t=25,b=10), yaxis_title="USD per troy ounce", xaxis_title="Date")
st.plotly_chart(hist_fig, use_container_width=True)

st.subheader("Prediction centre")
left,right = st.columns([1,2])
with left:
    horizon = st.slider("Forecast horizon (business days)", 1, 90, 15)
    if st.button("Generate forecast", use_container_width=True):
        st.session_state["forecast"] = forecast_future(data, model, features, int(horizon))
    st.caption("Future dates are business days. Forecasts are recursive and uncertainty increases with horizon.")
with right:
    if "forecast" not in st.session_state:
        forecast = forecast_future(data, model, features, int(horizon))
    else:
        forecast = st.session_state["forecast"]
    chosen_date = st.date_input("Select a forecast date", value=pd.Timestamp(forecast["Date"].iloc[-1]).date(),
                                min_value=pd.Timestamp(forecast["Date"].iloc[0]).date(),
                                max_value=pd.Timestamp(forecast["Date"].iloc[-1]).date())
    selected = forecast[forecast["Date"].dt.date == chosen_date]
    if selected.empty:
        st.info("Choose a date within the displayed forecast horizon.")
    else:
        price = float(selected["Predicted_Price"].iloc[0])
        delta = price - latest
        st.metric("Estimated gold price", f"${price:,.2f}", f"{delta:+,.2f} vs latest dataset price")
        st.write("Estimated direction:", "**Increasing**" if delta > 0 else ("**Decreasing**" if delta < 0 else "**Unchanged**"))

pred_fig = go.Figure()
pred_fig.add_trace(go.Scatter(x=data["Date"].tail(120), y=data["Gold_Price"].tail(120), mode="lines", name="Recent actual", line=dict(color="#d5d5d5",width=2)))
pred_fig.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Predicted_Price"], mode="lines+markers", name="Forecast", line=dict(color="#f2c23e",width=3,dash="dash")))
pred_fig.update_layout(template="plotly_dark",height=390,margin=dict(l=10,r=10,t=25,b=10),yaxis_title="USD per troy ounce",xaxis_title="Date")
st.plotly_chart(pred_fig,use_container_width=True)

st.subheader("Model performance")
st.caption("Metrics are calculated on the final 20% of chronologically ordered records. This is a holdout evaluation, not a guarantee of future accuracy.")
m1,m2,m3,m4 = st.columns(4)
m1.metric("MAE", f"{metrics['MAE']:,.2f}")
m2.metric("MSE", f"{metrics['MSE']:,.2f}")
m3.metric("RMSE", f"{metrics['RMSE']:,.2f}")
m4.metric("R² score", f"{metrics['R2']:.4f}")
comp_fig = go.Figure()
comp_fig.add_trace(go.Scatter(x=comparison["Date"],y=comparison["Gold_Price"],name="Actual",mode="lines",line=dict(color="#e6b93f")))
comp_fig.add_trace(go.Scatter(x=comparison["Date"],y=comparison["Predicted_Price"],name="Predicted",mode="lines",line=dict(color="#62b6cb")))
comp_fig.update_layout(template="plotly_dark",height=350,margin=dict(l=10,r=10,t=20,b=10),yaxis_title="USD per troy ounce")
st.plotly_chart(comp_fig,use_container_width=True)

st.subheader("Dataset exploration")
st.write(f"Showing {min(20,len(data))} most recent records.")
st.dataframe(data.tail(20),use_container_width=True,hide_index=True)
with st.expander("Summary statistics"):
    st.dataframe(data[["Open","High","Low","Close","Volume","USD_INR","Gold_Price"]].describe().T,use_container_width=True)
with st.expander("Feature importance"):
    importance = pd.DataFrame({"Feature":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
    st.dataframe(importance,use_container_width=True,hide_index=True)

st.caption("Educational demonstration. Futures prices (GC=F) are not identical to local Indian retail gold rates, which also depend on USD/INR, taxes, purity, premiums and local market factors.")
