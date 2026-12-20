"""
Nepal Data Center Cooling Predictor -- MSc Project Dashboard (proposal 7.5)

STRUCTURE (top to bottom, matches how you should defend this):
  1. Model training results          -- proves the ML part of your proposal works
  2. Predict for a location          -- pick site + IT load, click Apply
  3. Monthly cooling & free-cooling  -- 12-month profile for that site, from the trained model
  4. Compare across Nepal locations  -- live weather, same model, 6 sites
  5. Cost & CO2 impact               -- "is Nepal actually cheaper/greener?"

Sections 1-4 use only your own trained models (.pkl files) and your own
collected weather data. Section 5 adds externally-sourced tariffs/carbon
intensity (cited, editable) on top of your real model output -- it never
replaces or fakes any ML result.

DESIGN NOTE: inputs are wrapped in st.form(...) blocks. Streamlit normally
re-runs the whole script on every single widget tweak (e.g. every drag of a
slider) -- annoying when you want to change several inputs before seeing a
result. A form batches all its inputs and only re-runs when its own
"Apply" button is clicked.
"""

import glob
import requests
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Nepal DC Cooling Predictor", layout="wide")

# =============================================================================
# LOAD SAVED ARTIFACTS (produced by scripts 02-05; this file never retrains)
# =============================================================================
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, for config
import config

feature_cols = joblib.load(config.MODELS / "feature_cols.pkl")
scaler = joblib.load(config.MODELS / "scaler.pkl")
results_df = pd.read_csv(config.RESULTS / "model_results.csv")
importance_df = pd.read_csv(config.RESULTS / "feature_importance.csv")
history_df = pd.read_csv(config.DATA_PROCESSED / "training_dataset.csv")  # one real year of weather, all 6 sites

# Auto-discover every trained model file (model_*.pkl). Drop a future
# model_<name>.pkl (same 14 features) into this folder and it appears here
# automatically -- no code changes needed.
KNOWN_NAMES = {"xgboost": "XGBoost"}  # "xgboost".title() would wrongly give "Xgboost"
models = {}
for path in glob.glob(str(config.MODELS / "model_*.pkl")):
    key = Path(path).name.replace("model_", "").replace(".pkl", "")
    nice_name = KNOWN_NAMES.get(key, key.replace("_", " ").title())
    models[nice_name] = joblib.load(path)

LOCATIONS = {
    "Kavre": 1550, "Kathmandu": 1135, "Mustang": 2750,
    "Pokhara": 827, "Ilam": 1600, "Hetauda": 500,
}
COORDS = {
    "Kavre": (27.6195, 85.5386), "Kathmandu": (27.7172, 85.3240),
    "Mustang": (28.7846, 83.7226), "Pokhara": (28.2096, 83.9856),
    "Ilam": (26.9127, 87.9239), "Hetauda": (27.4167, 85.0333),
}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# The single "best" model (highest R²) is used wherever showing all 3 at
# once would be too cluttered (Sections 3-5).
best_model_name = results_df.sort_values("R2", ascending=False).iloc[0]["Model"]
best_model = models[best_model_name]

MIN_IT_LOAD_KW, MAX_IT_LOAD_KW = 50, 10000  # the range the model was actually trained on (Step 3)


# =============================================================================
# SHARED HELPER FUNCTIONS
# =============================================================================
def build_feature_row(temperature, humidity, pressure, wind_speed, altitude,
                       it_load_kw, hour, month, location):
    """One scenario -> the exact scaled feature vector the models expect.
    Mirrors 03_preprocess.py exactly (same columns, same scaler)."""
    row = {col: 0 for col in feature_cols}
    row["temperature_c"] = temperature
    row["humidity_pct"] = humidity
    row["pressure_hpa"] = pressure
    row["wind_speed_ms"] = wind_speed
    row["altitude_m"] = altitude
    row["it_load_kw"] = it_load_kw
    row["hour"] = hour
    row["month"] = month
    loc_col = f"loc_{location}"
    if loc_col in row:
        row[loc_col] = 1
    X = pd.DataFrame([row])[feature_cols]
    return scaler.transform(X)


def fetch_live_weather(lat, lon):
    """Today's forecast (current hour) from Open-Meteo -- free, no API key."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon, "forecast_days": 1,
        "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m",
        "timezone": "Asia/Kathmandu",
    }
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    h = r.json()["hourly"]
    now_hour = pd.Timestamp.now(tz="Asia/Kathmandu").hour
    idx = min(now_hour, len(h["temperature_2m"]) - 1)
    return {
        "temperature": h["temperature_2m"][idx],
        "humidity": h["relative_humidity_2m"][idx],
        "pressure": h["surface_pressure"][idx],
        "wind_speed": h["wind_speed_10m"][idx],
    }


@st.cache_data(ttl=3600)  # re-fetch at most once per hour, no need to hit this on every rerun
def fetch_usd_to_npr():
    """Live USD->NPR rate from open.er-api.com (free, no API key required)."""
    r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=10)
    r.raise_for_status()
    data = r.json()
    return float(data["rates"]["NPR"]), data.get("time_last_update_utc", "unknown time")


def predict_full_year(location, it_load_kw, model):
    """
    Runs `model` across every real hour of weather we collected for
    `location` (8,784 hours from Step 2), holding IT load constant at the
    user's chosen value. Returns (monthly_summary_df, annual_total_kwh).

    This is intentionally vectorized (build the whole feature matrix once,
    scale once, predict once) rather than looping row-by-row in Python --
    with ~8,784 rows the loop version was noticeably slower.
    """
    df = history_df[history_df["location"] == location].copy()
    df["it_load_kw"] = it_load_kw
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["hour"] = df["datetime"].dt.hour
    df["month"] = df["datetime"].dt.month

    X = pd.DataFrame(0.0, index=df.index, columns=feature_cols)
    X["temperature_c"] = df["temperature_c"]
    X["humidity_pct"] = df["humidity_pct"]
    X["pressure_hpa"] = df["pressure_hpa"]
    X["wind_speed_ms"] = df["wind_speed_ms"]
    X["altitude_m"] = df["altitude_m"]
    X["it_load_kw"] = df["it_load_kw"]
    X["hour"] = df["hour"]
    X["month"] = df["month"]
    loc_col = f"loc_{location}"
    if loc_col in X.columns:
        X[loc_col] = 1.0

    X_scaled = scaler.transform(X[feature_cols])
    # Cast to plain Python-friendly float64 immediately -- some models
    # (XGBoost) return float32, which can print ugly long decimals later.
    preds = model.predict(X_scaled).astype("float64")
    df["predicted_cooling_kwh"] = preds
    df["free_cooling"] = df["temperature_c"] <= config.FREE_COOLING_MAX_C  # ASHRAE free-air-cooling threshold, discussed earlier

    monthly = df.groupby("month").agg(
        avg_temp=("temperature_c", "mean"),
        avg_cooling_kwh=("predicted_cooling_kwh", "mean"),
        free_cooling_pct=("free_cooling", lambda s: float(s.mean()) * 100),
    ).reindex(range(1, 13)).reset_index()

    annual_kwh = float(preds.sum())
    return monthly, annual_kwh


st.title("Nepal Data Center — Cooling Energy Predictor")
st.caption("MSc Project (CT7P01NI): Machine Learning-Based Prediction of Data Center Cooling Energy "
           "Using Environmental and Workload Parameters — A Nepal Case Study")

# =============================================================================
# SECTION 1: MODEL TRAINING RESULTS
# =============================================================================
st.header("1. Model Training Results")
st.markdown(
    "Your proposal's hypothesis: *advanced models (Random Forest, XGBoost) predict cooling energy "
    "more accurately than a simple baseline (Linear Regression).* The table below is the real test, "
    "measured on data the models never saw during training."
)

col1, col2 = st.columns([3, 2])
with col1:
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.markdown(
        "- **R² (R-squared):** the fraction of real-world variation in cooling energy the model "
        "explains, from 0 (useless) to 1 (perfect). 0.99 means the model explains 99% of what actually happens.\n"
        "- **MAE (Mean Absolute Error):** the average size of the model's mistakes, in kWh -- easy to say out loud "
        "(e.g. \"typically off by ±22 kWh\").\n"
        "- **RMSE (Root Mean Squared Error):** like MAE, but punishes big/rare mistakes harder. If RMSE is much "
        "bigger than MAE, the model has occasional large errors even if it's usually accurate."
    )
with col2:
    st.bar_chart(results_df.set_index("Model")["R2"])
    st.caption(f"**{best_model_name}** scored highest and is used as the single 'best model' in Sections 3-5 below.")

st.subheader("What actually drives the prediction? (Feature Importance)")
st.markdown(
    "Your XGBoost model looks at **14 inputs** every time it predicts: temperature, IT load, location, "
    "hour of day, month, humidity, pressure, and wind speed. But it doesn't use them all equally.\n\n"
    "**Feature importance** answers: *\"if this input were removed, how much worse would the model's "
    "predictions get?\"* XGBoost calculates this itself, automatically, while training -- based on how "
    "often and how effectively each input helped its internal decision trees reduce their errors. It is "
    "not something a person estimated by hand.\n\n"
    "The chart below shows the real answer for your model. A bigger bar = that input had a bigger real "
    "effect on the predicted cooling energy. If **temperature** and **IT load** dominate the chart, that "
    "is the model itself proving your thesis's central physical claim -- hot weather plus heavy workload "
    "genuinely drives up cooling demand -- rather than the model latching onto irrelevant noise like the "
    "exact hour of day or which location dummy column is switched on."
)
st.bar_chart(importance_df.set_index("feature")["importance"])
st.caption("Values read directly from the trained model's `feature_importances_` attribute.")

st.divider()

# =============================================================================
# SECTION 2: PREDICT FOR A LOCATION  (form -- nothing recalculates until you
# click Apply)
# =============================================================================
st.header("2. Predict Cooling Energy for a Location")
st.caption(
    "Weather (temperature, humidity, pressure, wind) is fetched live from Open-Meteo for whichever "
    "location you pick -- you don't need to guess these values by hand."
)

with st.form("predict_form"):
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        location = st.selectbox("Location", list(LOCATIONS.keys()))
    with c3:
        # Unit selector sits to the right of the IT Load box (it controls
        # what the number to its left means), matching how a spinner+unit
        # control usually reads left-to-right.
        unit = st.radio("Unit", ["kW", "MW"], horizontal=True)
    with c2:
        # Deliberately NOT using number_input's own min_value/max_value here:
        # Streamlit silently snaps an out-of-range value back to whatever the
        # widget's default was (confusing -- looks like your input vanished).
        # Instead we accept any typed number and validate it explicitly below,
        # so an out-of-range entry produces a clear error and Apply does
        # nothing, rather than quietly substituting a different number.
        if unit == "kW":
            it_load_input = st.number_input("IT Load", value=1000.0, step=50.0)
            it_load_kw = float(it_load_input)
        else:
            it_load_input = st.number_input("IT Load", value=1.0, step=0.05)
            it_load_kw = float(it_load_input) * 1000
    st.caption(f"Trained/valid range: {MIN_IT_LOAD_KW:,} kW – {MAX_IT_LOAD_KW:,} kW "
               f"({MIN_IT_LOAD_KW/1000:.2f} MW – {MAX_IT_LOAD_KW/1000:.0f} MW). Entering a value outside this "
               f"range will block Apply with an error, rather than silently substituting a different number "
               f"-- the model was only trained on this span, so predictions outside it would be unreliable.")
    submitted = st.form_submit_button("Apply / Predict")

if submitted and not (MIN_IT_LOAD_KW <= it_load_kw <= MAX_IT_LOAD_KW):
    st.error(
        f"IT Load of {it_load_kw:,.2f} kW is outside the trained range "
        f"({MIN_IT_LOAD_KW:,} kW – {MAX_IT_LOAD_KW:,} kW / {MIN_IT_LOAD_KW/1000:.2f} MW – {MAX_IT_LOAD_KW/1000:.0f} MW). "
        f"Correct the value and click Apply again -- the dashboard below still shows your last valid result."
    )
    submitted = False  # block this run from overwriting the last valid session_state result

# Persist the last-applied result across reruns triggered by OTHER widgets
# elsewhere on the page (e.g. touching Section 5's form shouldn't blank this out).
if submitted or "last_prediction" not in st.session_state:
    lat, lon = COORDS[location]
    try:
        wx = fetch_live_weather(lat, lon)
        now = pd.Timestamp.now(tz="Asia/Kathmandu")
        st.session_state["last_prediction"] = {
            "location": location, "it_load_kw": it_load_kw, "wx": wx,
            "hour": now.hour, "month": now.month, "fetched_at": now.strftime("%b %d, %H:%M"),
        }
    except Exception as e:
        st.error(f"Could not fetch live weather ({e}). Check your internet connection.")
        st.stop()

state = st.session_state["last_prediction"]
location, it_load_kw, wx = state["location"], state["it_load_kw"], state["wx"]
altitude = LOCATIONS[location]

w1, w2, w3, w4 = st.columns(4)
w1.metric("Live temperature", f"{wx['temperature']:.1f}°C")
w2.metric("Live humidity", f"{wx['humidity']:.0f}%")
w3.metric("Live pressure", f"{wx['pressure']:.0f} hPa")
w4.metric("Live wind speed", f"{wx['wind_speed']:.1f} m/s")
st.caption(f"Fetched for {location}, {state['fetched_at']} local time.")

X_scaled = build_feature_row(wx["temperature"], wx["humidity"], wx["pressure"], wx["wind_speed"],
                              altitude, it_load_kw, state["hour"], state["month"], location)

pred_rows = []
for name, model in models.items():
    pred = float(model.predict(X_scaled)[0])  # explicit float cast fixes the long-decimal display bug
    r2 = float(results_df.loc[results_df["Model"] == name, "R2"].values[0])
    mae = float(results_df.loc[results_df["Model"] == name, "MAE (kWh)"].values[0])
    pred_rows.append({"Model": name, "pred": pred, "R2": r2, "mae": mae})
pred_df = pd.DataFrame(pred_rows).sort_values("R2", ascending=False)

cols = st.columns(len(pred_df))
for i, (_, r) in enumerate(pred_df.iterrows()):
    with cols[i]:
        star = " ⭐" if r["Model"] == best_model_name else ""
        st.metric(r["Model"] + star, f"{r['pred']:.2f} kWh/hr",
                  help=f"Test-set accuracy: R²={r['R2']:.3f}, typically within ±{r['mae']:.2f} kWh")

st.divider()

# =============================================================================
# SECTION 3: MONTHLY COOLING & FREE-COOLING PROFILE (for the location/IT load
# applied in Section 2), computed by running the best model over a real,
# full year of weather -- not a formula, the actual trained model.
# =============================================================================
st.header(f"3. Monthly Cooling & Free-Cooling Profile — {location}")
st.caption(
    f"Bars: average cooling energy {best_model_name} predicts for each month (green = free-cooling "
    f"favorable month, i.e. average temperature below 22°C; red = mechanical cooling needed). "
    f"Line: % of hours in that month where free air cooling alone would be sufficient."
)
st.info(
    "**What 'free cooling' actually means here:** the threshold used throughout this project is "
    "**22°C ambient outside air temperature** (a conservative cutoff inside ASHRAE TC 9.9's recommended "
    "18-27°C data-center inlet range). Below 22°C, the mechanical compressor/chiller (the energy-hungry "
    "part of AC) is switched off entirely -- but **fans keep running** to physically pull cool outside "
    "air in and push the servers' hot exhaust air back out. So free cooling is not zero energy, it's "
    "*fan-only* energy, which uses roughly 80% less electricity than running a compressor. Above 22°C, "
    "the compressor switches back on (red bars above)."
)

monthly_df, annual_kwh = predict_full_year(location, it_load_kw, best_model)

fig = go.Figure()
fig.add_bar(
    x=MONTH_NAMES, y=monthly_df["avg_cooling_kwh"], name="Avg predicted cooling (kWh/hr)",
    marker_color=["#22c55e" if t < 22 else "#ef4444" for t in monthly_df["avg_temp"]],
)
fig.add_scatter(
    x=MONTH_NAMES, y=monthly_df["free_cooling_pct"], name="Free cooling % of hours",
    mode="lines+markers", line=dict(color="#3b82f6", width=2), yaxis="y2",
)
fig.update_layout(
    yaxis=dict(title="Predicted cooling energy (kWh/hr, monthly avg)"),
    yaxis2=dict(title="Free cooling % of hours", overlaying="y", side="right", range=[0, 100]),
    legend=dict(orientation="h", y=1.15),
    margin=dict(t=10, l=10, r=10, b=10), height=380,
)
st.plotly_chart(fig, use_container_width=True)

st.metric(f"Predicted annual cooling energy — {location}, {it_load_kw:,.0f} kW IT load",
          f"{annual_kwh:,.2f} kWh/year")
st.caption(
    "This total comes from running the trained model across all 8,784 real hourly weather "
    "observations collected for this site (Step 2), holding IT load fixed at the value applied above -- "
    "not a single snapshot multiplied out."
)

st.divider()

# =============================================================================
# SECTION 4: COMPARE ACROSS ALL 6 NEPAL LOCATIONS (live weather)
# =============================================================================
st.header("4. Compare All 6 Nepal Locations")
st.caption(f"Runs {best_model_name} for every site at the IT load applied in Section 2 ({it_load_kw:,.0f} kW). "
           f"Choose 'Live weather' for right-now conditions, or a specific month to see historical seasonal "
           f"differences between sites.")

compare_mode = st.selectbox("Compare using", ["Live weather (now)"] + MONTH_NAMES)

if st.button("Run comparison"):
    live_results = []
    if compare_mode == "Live weather (now)":
        for name, (lat, lon) in COORDS.items():
            try:
                wx_i = fetch_live_weather(lat, lon)
            except Exception as e:
                st.warning(f"Could not fetch live weather for {name}: {e}")
                continue
            now = pd.Timestamp.now(tz="Asia/Kathmandu")
            X = build_feature_row(wx_i["temperature"], wx_i["humidity"], wx_i["pressure"], wx_i["wind_speed"],
                                   LOCATIONS[name], it_load_kw, now.hour, now.month, name)
            pred = float(best_model.predict(X)[0])
            live_results.append({"Location": name, "Avg temp (°C)": round(wx_i["temperature"], 1),
                                  "Predicted cooling (kWh/hr)": round(pred, 2)})
    else:
        # Historical mode: reuse the same full-year prediction function used
        # in Section 3, once per location, and pull out just the chosen month.
        month_num = MONTH_NAMES.index(compare_mode) + 1
        for name in LOCATIONS:
            monthly_i, _ = predict_full_year(name, it_load_kw, best_model)
            row = monthly_i[monthly_i["month"] == month_num].iloc[0]
            live_results.append({"Location": name, "Avg temp (°C)": round(float(row["avg_temp"]), 1),
                                  "Predicted cooling (kWh/hr)": round(float(row["avg_cooling_kwh"]), 2)})

    if live_results:
        live_df = pd.DataFrame(live_results).sort_values("Predicted cooling (kWh/hr)")
        st.dataframe(live_df, use_container_width=True, hide_index=True)
        st.bar_chart(live_df.set_index("Location")["Predicted cooling (kWh/hr)"])
        spread = live_df["Predicted cooling (kWh/hr)"].max() - live_df["Predicted cooling (kWh/hr)"].min()
        st.caption(f"Lower bars = less cooling energy needed at that site, for the same IT load. "
                   f"Spread between coolest and warmest site: {spread:,.2f} kWh/hr.")

st.divider()

# =============================================================================
# SECTION 5: COST & CO2 IMPACT -- "is Nepal actually worth it?"
# =============================================================================
st.header("5. Cost & CO₂ Impact — Is a Green Data Center in Nepal Worth It?")
st.markdown(
    "**Methodology:** we take the real annual cooling energy predicted in Section 3 for your chosen "
    "location and IT load (from your actual collected weather data, not a guess), then price and "
    "carbon-account that same energy usage under each region's own electricity tariff and grid carbon "
    "intensity. This isolates the price/carbon-intensity effect honestly -- **it does not claim to model "
    "India/USA/Asia's own climate**, only what your Nepal-climate-driven prediction would cost or emit "
    "if billed elsewhere."
)

REGION_DEFAULTS = {
    "Nepal":        {"tariff": 9.21, "currency": "NPR", "co2": 24,
                      "tariff_src": "[GlobalPetrolPrices, Dec 2025](https://www.globalpetrolprices.com/Nepal/electricity_prices/) (tracks ERC/NEA rates)",
                      "co2_src": "[IPCC AR5 Annex III](https://www.ipcc.ch/site/assets/uploads/2018/02/ipcc_wg3_ar5_annex-iii.pdf), lifecycle median for hydropower"},
    "India":        {"tariff": 0.108, "currency": "USD", "co2": 708,
                      "tariff_src": "[GlobalPetrolPrices, Dec 2025](https://www.globalpetrolprices.com/India/electricity_prices/)",
                      "co2_src": "[Ember Global Electricity Review 2025](https://ember-energy.org/latest-insights/global-electricity-review-2025/major-countries-and-regions/)"},
    "USA":          {"tariff": 0.135, "currency": "USD", "co2": 350,
                      "tariff_src": "[EIA Electric Power Monthly](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=table_5_03)",
                      "co2_src": "[EPA eGRID 2023](https://www.epa.gov/egrid), national average"},
    "Asia-Pacific": {"tariff": 0.12, "currency": "USD", "co2": 573,
                      "tariff_src": "[GlobalPetrolPrices electricity price rankings](https://www.globalpetrolprices.com/electricity_prices/) -- composite estimate, edit with your own cited figure if preferred",
                      "co2_src": "[Ember Global Electricity Review 2025](https://ember-energy.org/latest-insights/global-electricity-review-2025/major-countries-and-regions/)"},
}

try:
    live_fx, fx_updated = fetch_usd_to_npr()
except Exception:
    live_fx, fx_updated = 133.0, "live fetch failed -- using fallback default"

with st.form("cost_form"):
    fx_npr_per_usd = st.number_input(
        f"NPR per USD (live rate: {live_fx:.2f}, as of {fx_updated}) -- editable",
        value=live_fx, step=0.5)
    cols = st.columns(4)
    tariff_inputs, co2_inputs = {}, {}
    for i, (region, d) in enumerate(REGION_DEFAULTS.items()):
        with cols[i]:
            st.markdown(f"**{region}**")
            tariff_inputs[region] = st.number_input(f"Tariff ({d['currency']}/kWh)", value=d["tariff"],
                                                      key=f"tariff_{region}", format="%.3f")
            co2_inputs[region] = st.number_input("Grid CO₂ (g/kWh)", value=float(d["co2"]), key=f"co2_{region}")
            st.caption(f"Tariff source: {d['tariff_src']}")
            st.caption(f"CO₂ source: {d['co2_src']}")
    apply_cost = st.form_submit_button("Apply changes")

if apply_cost or "last_cost_result" not in st.session_state:
    rows = []
    for region, d in REGION_DEFAULTS.items():
        tariff = tariff_inputs[region]
        co2 = co2_inputs[region]
        cost_local = annual_kwh * tariff
        # Convert to BOTH currencies regardless of which one the tariff was
        # entered in, so every region has a directly comparable USD figure
        # and a directly comparable NPR figure.
        cost_usd = cost_local / fx_npr_per_usd if d["currency"] == "NPR" else cost_local
        cost_npr = cost_local if d["currency"] == "NPR" else cost_local * fx_npr_per_usd
        co2_tons = annual_kwh * co2 / 1_000_000
        rows.append({"Region": region, "Cost (USD)": round(cost_usd, 2), "Cost (NPR)": round(cost_npr, 2),
                     "CO2 (tonnes/yr)": round(co2_tons, 3)})
    st.session_state["last_cost_result"] = pd.DataFrame(rows)

impact_df = st.session_state["last_cost_result"]
st.subheader("Result: annual cost & CO₂ if this exact energy usage were billed in each region")

display_df = impact_df.copy()
display_df["Cost (USD)"] = display_df["Cost (USD)"].map(lambda v: f"$ {v:,.2f}")
display_df["Cost (NPR)"] = display_df["Cost (NPR)"].map(lambda v: f"NPR {v:,.2f}")
display_df["CO2 (tonnes/yr)"] = display_df["CO2 (tonnes/yr)"].map(lambda v: f"{v:,.3f} t")
st.dataframe(display_df, use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
with c1:
    fig_cost = go.Figure(go.Bar(
        x=impact_df["Region"], y=impact_df["Cost (USD)"],
        marker_color=["#22c55e", "#BA7517", "#7F77DD", "#378ADD"],
        text=impact_df["Cost (USD)"].map(lambda v: f"${v:,.0f}"), textposition="outside",
    ))
    fig_cost.update_layout(title="Annual OPEX (USD)", margin=dict(t=40, l=10, r=10, b=10), height=340)
    st.plotly_chart(fig_cost, use_container_width=True)
with c2:
    fig_co2 = go.Figure(go.Bar(
        x=impact_df["Region"], y=impact_df["CO2 (tonnes/yr)"],
        marker_color=["#22c55e", "#BA7517", "#7F77DD", "#378ADD"],
        text=impact_df["CO2 (tonnes/yr)"].map(lambda v: f"{v:,.1f} t"), textposition="outside",
    ))
    fig_co2.update_layout(title="Annual CO₂ Emissions (tonnes)", margin=dict(t=40, l=10, r=10, b=10), height=340)
    st.plotly_chart(fig_co2, use_container_width=True)

nepal_row = impact_df[impact_df["Region"] == "Nepal"].iloc[0]
savings_cols = st.columns(3)
for i, region in enumerate(["India", "USA", "Asia-Pacific"]):
    r = impact_df[impact_df["Region"] == region].iloc[0]
    with savings_cols[i]:
        st.metric(f"Cheaper than {region} by",
                  f"$ {r['Cost (USD)'] - nepal_row['Cost (USD)']:,.2f}/yr")
        st.caption(f"= NPR {r['Cost (NPR)'] - nepal_row['Cost (NPR)']:,.2f}/yr")
        st.metric(f"Less CO₂ than {region} by", f"{r['CO2 (tonnes/yr)'] - nepal_row['CO2 (tonnes/yr)']:,.2f} t/yr")
