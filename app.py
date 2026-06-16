import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="AirSense India", page_icon="💧", layout="wide")

st.markdown("""
<style>
    .main { background-color: #f0f6ff; }
    .block-container { padding: 2rem 3rem; }
    h1 { font-size: 2rem; font-weight: 700; color: #0d2b5e; }
    h2, h3 { color: #0d2b5e; font-weight: 600; }
    .stMetric { background: #ffffff; border: 1px solid #cce0ff; border-radius: 12px; padding: 1rem; }
    .stMetric label { color: #3a72c4; font-size: 13px; font-weight: 500; }
    .stSidebar { background-color: #ffffff; border-right: 1px solid #cce0ff; }
    .stSidebar h1, .stSidebar h2, .stSidebar h3 { color: #0d2b5e; }
    .stButton > button { background-color: #1a6fd4; color: white; border: none;
        border-radius: 8px; padding: 0.5rem 1.5rem; font-weight: 600; width: 100%; }
    .stButton > button:hover { background-color: #1559b0; }
    .stSelectbox label, .stDateInput label, .stNumberInput label { color: #1a4f9c; font-weight: 500; }
    footer { visibility: hidden; }
    .aqi-card { border-radius: 14px; padding: 1.2rem 1.5rem; margin-top: 1rem; }
    .section-title { font-size: 1rem; font-weight: 600; color: #0d2b5e;
        border-left: 4px solid #1a6fd4; padding-left: 10px; margin: 1.5rem 0 0.75rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open("models/xgb_aqi_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/city_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open("models/feature_names.pkl", "rb") as f:
        features = pickle.load(f)
    return model, le, features

@st.cache_data
def load_data():
    df = pd.read_csv("data/city_day.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.dropna(subset=["AQI"])

def aqi_category(aqi):
    if aqi <= 50:   return "Good", "#1565C0", "#e3f2fd"
    if aqi <= 100:  return "Satisfactory", "#1976D2", "#e8f4fd"
    if aqi <= 200:  return "Moderate", "#F9A825", "#fffde7"
    if aqi <= 300:  return "Poor", "#EF6C00", "#fff3e0"
    if aqi <= 400:  return "Very Poor", "#C62828", "#ffebee"
    return "Severe", "#6A1B9A", "#f3e5f5"

PLOT_LAYOUT = dict(
    plot_bgcolor="#ffffff",
    paper_bgcolor="#f0f6ff",
    font=dict(family="Inter, sans-serif", color="#0d2b5e"),
    margin=dict(t=30, b=30, l=10, r=10),
    xaxis=dict(showgrid=True, gridcolor="#e8f0fe", linecolor="#cce0ff"),
    yaxis=dict(showgrid=True, gridcolor="#e8f0fe", linecolor="#cce0ff"),
)

model, le, FEATURES = load_model()
df = load_data()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## AirSense")
    st.markdown("<p style='color:#3a72c4; font-size:13px; margin-top:-10px;'>AQI Forecasting · SDG 13</p>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### Predict AQI")
    cities = sorted(df["City"].unique().tolist())
    city = st.selectbox("City", cities, index=cities.index("Hyderabad") if "Hyderabad" in cities else 0)
    date = st.date_input("Date")
    city_df_sidebar = df[df["City"] == city]
    pollutants = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]

    with st.expander("Pollutant values (auto-filled)", expanded=False):
        inputs = {}
        for p in pollutants:
            median_val = float(city_df_sidebar[p].median()) if not city_df_sidebar[p].isna().all() else 0.0
            inputs[p] = st.number_input(p, min_value=0.0, value=round(median_val, 2), key=p)

    predict_clicked = st.button("Predict AQI")

    if predict_clicked:
        row = {p: inputs[p] for p in pollutants}
        row["year"]      = date.year
        row["month"]     = date.month
        row["day"]       = date.day
        row["dayofweek"] = pd.Timestamp(date).dayofweek
        row["quarter"]   = pd.Timestamp(date).quarter
        row["city_enc"]  = le.transform([city])[0] if city in le.classes_ else -1

        X_pred  = pd.DataFrame([row])[FEATURES]
        aqi_val = float(model.predict(X_pred)[0])
        label, color, bg = aqi_category(aqi_val)

        st.markdown(f"""
        <div class="aqi-card" style="background:{bg}; border-left: 5px solid {color};">
            <p style="margin:0; font-size:12px; color:{color}; font-weight:600;
               text-transform:uppercase; letter-spacing:0.05em;">Predicted AQI</p>
            <p style="margin:4px 0; font-size:42px; font-weight:800;
               color:{color}; line-height:1;">{aqi_val:.0f}</p>
            <p style="margin:0; font-size:14px; color:{color}; font-weight:500;">{label}</p>
            <p style="margin:6px 0 0; font-size:11px; color:#777;">
               for {city} on {date.strftime('%d %b %Y')}</p>
        </div>
        """, unsafe_allow_html=True)

        advice = {
            "Good":         "Air quality is great. Enjoy outdoor activities.",
            "Satisfactory": "Acceptable air quality. Sensitive individuals should take care.",
            "Moderate":     "Sensitive groups may experience discomfort. Limit outdoor activity.",
            "Poor":         "Health effects possible. Wear a mask outdoors.",
            "Very Poor":    "Serious health risk. Avoid outdoor activity.",
            "Severe":       "Emergency conditions. Stay indoors. Use air purifiers.",
        }
        st.info(advice[label])

# ── Main area ─────────────────────────────────────────────────
city_df = df[df["City"] == city]

st.markdown("# AirSense India")
st.markdown(f"<p style='color:#3a72c4; margin-top:-12px;'>Real-time air quality insights · Showing data for <b>{city}</b></p>",
            unsafe_allow_html=True)
st.divider()

# ── Metric cards ──────────────────────────────────────────────
avg_aqi = city_df["AQI"].mean()
max_aqi = city_df["AQI"].max()
min_aqi = city_df["AQI"].min()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Average AQI", f"{avg_aqi:.0f}")
with col2:
    st.metric("Worst AQI recorded", f"{max_aqi:.0f}")
with col3:
    st.metric("Best AQI recorded", f"{min_aqi:.0f}")
with col4:
    st.metric("Total records", f"{len(city_df):,}")

# ── AQI Trend ─────────────────────────────────────────────────
st.markdown("<div class='section-title'>AQI trend over time</div>", unsafe_allow_html=True)
trend = city_df.groupby("Date")["AQI"].mean().reset_index()
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=trend["Date"], y=trend["AQI"],
    mode="lines", name="AQI",
    line=dict(color="#1a6fd4", width=2),
    fill="tozeroy", fillcolor="rgba(26,111,212,0.08)"
))
fig1.add_hline(y=100, line_dash="dot", line_color="#F9A825",
               annotation_text="Moderate", annotation_font_color="#F9A825")
fig1.add_hline(y=200, line_dash="dot", line_color="#EF6C00",
               annotation_text="Poor", annotation_font_color="#EF6C00")
fig1.update_layout(**PLOT_LAYOUT, height=280)
st.plotly_chart(fig1, use_container_width=True)

# ── Monthly + City comparison ─────────────────────────────────
col4, col5 = st.columns(2)
with col4:
    st.markdown("<div class='section-title'>Monthly average AQI</div>", unsafe_allow_html=True)
    city_df2 = city_df.copy()
    city_df2["month"] = city_df2["Date"].dt.month
    monthly = city_df2.groupby("month")["AQI"].mean().reset_index()
    monthly["Month"] = pd.to_datetime(monthly["month"], format="%m").dt.strftime("%b")
    fig2 = px.bar(monthly, x="Month", y="AQI",
                  color="AQI",
                  color_continuous_scale=["#90caf9", "#1a6fd4", "#0d2b5e"])
    fig2.update_layout(**PLOT_LAYOUT, height=280, coloraxis_showscale=False)
    fig2.update_traces(marker_line_width=0)
    st.plotly_chart(fig2, use_container_width=True)

with col5:
    st.markdown("<div class='section-title'>Top 10 most polluted cities</div>", unsafe_allow_html=True)
    city_avg = df.groupby("City")["AQI"].mean().sort_values(ascending=True).tail(10).reset_index()
    fig3 = px.bar(city_avg, x="AQI", y="City", orientation="h",
                  color="AQI",
                  color_continuous_scale=["#90caf9", "#1a6fd4", "#0d2b5e"])
    fig3.update_layout(**PLOT_LAYOUT, height=280, coloraxis_showscale=False)
    fig3.update_traces(marker_line_width=0)
    st.plotly_chart(fig3, use_container_width=True)

# ── Pollutant breakdown ───────────────────────────────────────
st.markdown("<div class='section-title'>Pollutant breakdown</div>", unsafe_allow_html=True)
pollutant_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
poll_means = city_df[pollutant_cols].mean().reset_index()
poll_means.columns = ["Pollutant", "Value"]
fig4 = px.bar(poll_means, x="Pollutant", y="Value",
              color="Value",
              color_continuous_scale=["#e3f2fd", "#1a6fd4", "#0d2b5e"])
fig4.update_layout(**PLOT_LAYOUT, height=250, coloraxis_showscale=False)
fig4.update_traces(marker_line_width=0)
st.plotly_chart(fig4, use_container_width=True)

st.divider()
st.markdown(
    "<p style='text-align:center; color:#90b4e8; font-size:12px;'>"
    "Data: CPCB India · Model: XGBoost R²=0.93 · Built for UN SDG 13 Climate Action"
    "</p>",
    unsafe_allow_html=True
)