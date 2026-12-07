import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from model import load_dataset, train_and_evaluate, forecast_future, usd_oz_to_inr_10g

st.set_page_config(page_title="Indian Gold Price Predictor", page_icon="🟡", layout="wide")
st.markdown("""
<style>
.stApp {background:radial-gradient(circle at top right,#29200d 0,#111 42%,#090909 100%);color:#f5f0df;}
section[data-testid="stSidebar"] {background:#17140e;}
h1,h2,h3 {color:#f4c542 !important;}
div[data-testid="stMetric"] {background:#201b10;border:1px solid #80651c;padding:16px;border-radius:12px;}
div[data-testid="stMetric"] label {color:#d9c58c !important;}
.stButton>button {background:#d6a928;color:#111;border:0;border-radius:8px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

def inr(value):
    return f"₹{value:,.2f}"

st.title("🟡 Indian Gold Price Predictor")
st.caption("AI-based gold trend analysis and forecasting | All prices in Indian Rupees per 10 grams")
st.warning("Predictions are estimates for educational use, not guaranteed future market prices or investment advice.")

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
    st.write("Bundled CSV: **synthetic demonstration data**.")
    st.caption("These converted demo records are not genuine historical market prices.")
    uploaded = st.file_uploader("Upload gold-price CSV", type=["csv"])
    if uploaded:
        try:
            temp = pd.read_csv(uploaded)
            temp["Date"] = pd.to_datetime(temp["Date"], errors="coerce")
            unit_choice = st.selectbox("Uploaded price unit", ["INR per 10 grams", "USD per troy ounce"])
            for c in ["Open","High","Low","Close","Volume","USD_INR","Gold_Price"]:
                if c not in temp: temp[c] = np.nan
                temp[c] = pd.to_numeric(temp[c], errors="coerce")
            temp = temp.dropna(subset=["Date","Gold_Price"]).sort_values("Date")
            if unit_choice == "USD per troy ounce":
                if temp["USD_INR"].isna().all():
                    st.error("USD/oz uploads require a historical USD_INR value for each date.")
                else:
                    for c in ["Open","High","Low","Close","Gold_Price"]:
                        temp[c] = usd_oz_to_inr_10g(temp[c], temp["USD_INR"])
                    temp["Price_Unit"] = "INR_per_10g"
                    data = temp.dropna(subset=["Gold_Price"]).reset_index(drop=True)
            else:
                temp["Price_Unit"] = "INR_per_10g"
                data = temp.dropna(subset=["Gold_Price"]).reset_index(drop=True)
            for c in ["Open","High","Low","Close","Volume","USD_INR","Gold_Price"]:
                data[c] = data[c].interpolate(limit_direction="both").fillna(data[c].median())
            if len(data) < 60: st.error("Upload at least 60 valid rows.")
        except Exception as exc:
            st.error(f"CSV could not be processed: {exc}")

    st.divider()
    st.markdown("**Fetch genuine international market data**")
    st.caption("Downloads COMEX gold futures (GC=F) and USD/INR (INR=X), then converts each date to ₹/10g.")
    if st.button("Download latest real data"):
        try:
            import yfinance as yf
            gold = yf.download("GC=F", period="10y", interval="1d", auto_adjust=False, progress=False)
            fx = yf.download("INR=X", period="10y", interval="1d", auto_adjust=False, progress=False)
            if gold.empty or fx.empty: raise ValueError("Gold or exchange-rate data was unavailable.")
            if isinstance(gold.columns,pd.MultiIndex): gold.columns=gold.columns.get_level_values(0)
            if isinstance(fx.columns,pd.MultiIndex): fx.columns=fx.columns.get_level_values(0)
            g=gold.reset_index(); f=fx.reset_index()
            gd="Date" if "Date" in g else "Datetime"
            fd="Date" if "Date" in f else "Datetime"
            g[gd]=pd.to_datetime(g[gd]).dt.tz_localize(None)
            f[fd]=pd.to_datetime(f[fd]).dt.tz_localize(None)
            f=f[[fd,"Close"]].rename(columns={fd:"Date","Close":"USD_INR"}).sort_values("Date")
            live=g.rename(columns={gd:"Date"}).sort_values("Date")
            live=pd.merge_asof(live,f,on="Date",direction="backward")
            live=live.dropna(subset=["USD_INR","Close"])
            for c in ["Open","High","Low","Close"]:
                live[c]=usd_oz_to_inr_10g(live[c],live["USD_INR"])
            live["Gold_Price"]=live["Close"]
            live["Volume"]=live.get("Volume",0)
            live["Price_Unit"]="INR_per_10g"
            live["Data_Source"]="Yahoo Finance GC=F converted using historical INR=X"
            data=live[["Date","Open","High","Low","Close","Volume","USD_INR","Gold_Price","Price_Unit","Data_Source"]].reset_index(drop=True)
            st.session_state["live_data"]=data
            st.success(f"Loaded and converted {len(data):,} real market records.")
        except Exception as exc:
            st.error(f"Live download failed: {exc}. Check internet or upload a CSV.")

if "live_data" in st.session_state and not uploaded:
    data=st.session_state["live_data"]

data=data.sort_values("Date").reset_index(drop=True)
try:
    model,features,metrics,comparison=train_and_evaluate(data)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

latest=float(data["Gold_Price"].iloc[-1])
previous=float(data["Gold_Price"].iloc[-2])
st.subheader("Dashboard overview")
a,b,c,d=st.columns(4)
a.metric("Latest gold price",inr(latest),f"{latest-previous:+,.2f} ₹")
b.metric("Historical records",f"{len(data):,}")
c.metric("Latest data date",pd.Timestamp(data["Date"].iloc[-1]).strftime("%d %b %Y"))
d.metric("Model R²",f"{metrics['R2']:.3f}")
st.caption("Unit throughout this dashboard: Indian Rupees (₹) per 10 grams.")

st.subheader("Historical gold price")
fig=go.Figure(go.Scatter(x=data["Date"],y=data["Gold_Price"],mode="lines",name="Gold price",line=dict(color="#e6b93f",width=2)))
fig.update_layout(template="plotly_dark",height=380,margin=dict(l=10,r=10,t=25,b=10),yaxis_title="Price (₹ per 10 grams)",xaxis_title="Date",yaxis=dict(tickprefix="₹"))
st.plotly_chart(fig,use_container_width=True)

st.subheader("Gold price prediction")
left,right=st.columns([1,2])
with left:
    horizon=st.slider("Forecast horizon (business days)",1,90,15)
    if st.button("Generate forecast",use_container_width=True):
        st.session_state["forecast"]=forecast_future(data,model,features,int(horizon))
    st.caption("Recursive forecast; uncertainty generally increases with forecast horizon.")
with right:
    forecast=st.session_state.get("forecast")
    if forecast is None or len(forecast)!=horizon:
        forecast=forecast_future(data,model,features,int(horizon))
    chosen=st.date_input("Select forecast date",value=pd.Timestamp(forecast["Date"].iloc[-1]).date(),
        min_value=pd.Timestamp(forecast["Date"].iloc[0]).date(),max_value=pd.Timestamp(forecast["Date"].iloc[-1]).date())
    selected=forecast[forecast["Date"].dt.date==chosen]
    if not selected.empty:
        p=float(selected["Predicted_Price"].iloc[0])
        delta=p-latest
        st.metric("Predicted gold price",inr(p),f"{delta:+,.2f} ₹ vs latest")
        st.write("Expected direction:", "**Increasing**" if delta>0 else ("**Decreasing**" if delta<0 else "**Unchanged**"))

pf=go.Figure()
pf.add_trace(go.Scatter(x=data["Date"].tail(120),y=data["Gold_Price"].tail(120),name="Recent actual",mode="lines",line=dict(color="#d5d5d5",width=2)))
pf.add_trace(go.Scatter(x=forecast["Date"],y=forecast["Predicted_Price"],name="Forecast",mode="lines+markers",line=dict(color="#f2c23e",width=3,dash="dash")))
pf.update_layout(template="plotly_dark",height=390,margin=dict(l=10,r=10,t=25,b=10),yaxis_title="Price (₹ per 10 grams)",xaxis_title="Date",yaxis=dict(tickprefix="₹"))
st.plotly_chart(pf,use_container_width=True)

st.subheader("Model performance")
st.caption("Chronological holdout: first 80% training, final 20% testing. Error metrics are also expressed in ₹ per 10 grams.")
m1,m2,m3,m4=st.columns(4)
m1.metric("MAE",inr(metrics["MAE"]))
m2.metric("MSE",f"{metrics['MSE']:,.2f} ₹²")
m3.metric("RMSE",inr(metrics["RMSE"]))
m4.metric("R² score",f"{metrics['R2']:.4f}")
cf=go.Figure()
cf.add_trace(go.Scatter(x=comparison["Date"],y=comparison["Gold_Price"],name="Actual",mode="lines",line=dict(color="#e6b93f")))
cf.add_trace(go.Scatter(x=comparison["Date"],y=comparison["Predicted_Price"],name="Predicted",mode="lines",line=dict(color="#62b6cb")))
cf.update_layout(template="plotly_dark",height=350,margin=dict(l=10,r=10,t=20,b=10),yaxis_title="Price (₹ per 10 grams)",yaxis=dict(tickprefix="₹"))
st.plotly_chart(cf,use_container_width=True)

st.subheader("Dataset exploration")
st.write(f"Showing the latest {min(20,len(data))} records.")
display_cols=["Date","Open","High","Low","Close","Volume","USD_INR","Gold_Price"]
st.dataframe(data[display_cols].tail(20).rename(columns={"Gold_Price":"Gold_Price_INR_per_10g"}),use_container_width=True,hide_index=True,
    column_config={c:st.column_config.NumberColumn(c,format="₹ %.2f") for c in ["Open","High","Low","Close","Gold_Price_INR_per_10g"]})
with st.expander("Summary statistics (INR per 10 grams)"):
    st.dataframe(data[["Open","High","Low","Close","Gold_Price"]].describe().T,use_container_width=True)
with st.expander("Feature importance"):
    imp=pd.DataFrame({"Feature":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
    st.dataframe(imp,use_container_width=True,hide_index=True)

st.caption("The bundled dataset is synthetic demo data. Yahoo Finance GC=F represents international gold futures converted to ₹/10g; it is not the same as Indian retail 22K/24K rates. Indian retail prices may include purity differences, GST, duties and local premiums.")
