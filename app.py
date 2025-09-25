# app.py — upload-only dashboard (JSON → 24h CPI forecast → KPIs + charts + LLM)

# --- quiet noisy logs (must run before google libs import) ---
import os, logging, warnings
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["ABSL_LOGGING_MIN_LOG_LEVEL"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
try:
    import grpc
    logging.getLogger("grpc").setLevel(logging.ERROR)
except Exception:
    pass

# --- std libs / third-party ---
import json
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ====================== Page/UI ======================
st.set_page_config(page_title="Carbon-Aware CPI Forecast", layout="wide")
st.title("🔋 Carbon-Aware CPI Forecast Dashboard")

# Model expects these columns
REQUIRED_FEATURES = ["mean_co2", "load", "outdoor_temp", "solar_rad"]

# ====================== Prompt (your exact text) ======================
PROMPT_TEMPLATE = """
You are an AI assistant expert in energy optimization and sustainability for a commercial building.
Your task is to analyze the provided historical and predicted building data and generate actionable recommendations to improve energy efficiency, reduce CO2 emissions, and optimize load management, with the ultimate goal of increasing the overall optimization score.

Analyze the following data:

Historical data for the last 24 hours:
{historical_data}

Predicted data for the next 24 hours (Baseline Scenario):
{predicted_data}

Data descriptions:
- mean_co2: Average CO2 concentration in parts per million (ppm). A lower value indicates better indoor air quality. Target is typically below 800 ppm.
- load: Total building electricity load in kilowatts (kW). Lower load indicates better energy efficiency and can reduce costs and emissions.
- outdoor_temp: Outdoor air temperature in Celsius. This significantly impacts heating and cooling loads.
- solar_rad: Solar radiation in Watts per square meter (W/m²). High solar radiation can increase cooling loads and indicates potential for solar energy generation.
- carbon_usage_kg: Carbon emissions in kilograms of CO2. Directly related to load and carbon intensity of the energy source. Lower is better for sustainability.
- CO2_Index: An index from 0-100 representing indoor air quality based on CO2 levels. 100 is excellent, 0 is poor. Higher is better.
- CPI_Index: An index from 0-100 representing Carbon Price Impact, reflecting the cost associated with carbon emissions. Higher indicates lower carbon cost impact. Higher is better.
- optimization_score: An overall score (0-100) combining CO2 and load. A higher score indicates better overall building performance in terms of IAQ and energy efficiency.

Based on this data, identify specific patterns or issues, such as:
- Periods of high CO2 concentration (especially above 800 ppm).
- Peaks or consistently high electricity load.
- Correlation between outdoor temperature or solar radiation and load/CO2.
- Opportunities to improve the CO2 Index or CPI Index.
- Discrepancies between historical and predicted trends.

Provide concrete, actionable recommendations for building managers. For each recommendation, include:
- A clear 'Action' to be taken.
- A suggested 'When' the action should be implemented (e.g., Immediately, Within 1 month, Within 6 months).
- The 'Why' this action is recommended, explicitly referencing the data patterns observed (e.g., "Predicted high CO2 levels during morning hours suggest a need for improved pre-occupancy ventilation").
- The 'Expected effect' of implementing the action, quantifying the potential impact on CO2, load, and the optimization score if possible (e.g., "Potential reduction in CO2 by X ppm and increase in optimization score by Y points").

Prioritize recommendations that address the most significant issues identified in the data. Consider a range of interventions, including adjustments to HVAC schedules, ventilation strategies, building envelope improvements, demand-side management, and potential renewable energy integration.

Format your recommendations as a JSON array of objects, with each object containing the keys: 'Action', 'When', 'Why', and 'Expected effect'. Ensure the output is strictly a JSON array, without any additional text or formatting outside the JSON structure.
""".strip()

# ====================== Helpers ======================
@st.cache_resource
def load_xgb_model(model_path: str = "xgb_cpi_model.json") -> xgb.Booster:
    """Load retrained CPI model (expects REQUIRED_FEATURES)."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            f"Place your XGBoost model JSON in the working folder with this name, "
            f"or change the path in load_xgb_model()."
        )
    model = xgb.Booster()
    model.load_model(model_path)
    return model

def df_from_json_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Read uploaded JSON (list of records) and validate required columns."""
    data = json.loads(file_bytes.decode("utf-8"))
    df = pd.DataFrame(data)
    missing = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded JSON missing required columns: {missing}")
    return df

def predict_next_24_hours(df_hist: pd.DataFrame, model: xgb.Booster) -> pd.DataFrame:
    """
    Forecast next 24h CPI using observed patterns:
    - If we have ≥24 rows: copy the last 24 rows of the uploaded data as the next 24h
      drivers (adds tiny noise so you can see non-identical points).
    - Else: fallback to last-point + small drifts.
    This keeps things realistic for demos and avoids a flat CPI.
    """
    cols = ["mean_co2", "load", "outdoor_temp", "solar_rad"]

    if len(df_hist) >= 24:
        recent = df_hist.tail(24)[cols].reset_index(drop=True).copy()

        # add a whisper of noise so the line isn’t perfectly overlapped
        # (kept intentionally small; tune if you want larger movement)
        eps = pd.DataFrame({
            "mean_co2": np.random.normal(0, 3.0, size=24),     # ppm
            "load": np.random.normal(0, 0.08, size=24),        # kW
            "outdoor_temp": np.random.normal(0, 0.15, size=24),# °C
            "solar_rad": np.random.normal(0, 8.0, size=24),    # W/m²
        })
        X_future = (recent + eps).clip(lower=0)
    else:
        # --- fallback: last-point + gentle drifts (what you had before) ---
        base = df_hist[cols].iloc[-1].copy()
        rows = []
        for h in range(1, 25):
            temp_shift  = 0.2 * np.sin(h / 3.0)
            solar_shift = 12.0 * max(0.0, np.sin((h - 6) / 4.0))
            load_shift  = 0.08 * np.cos(h / 5.0)
            co2_shift   = 2.0 * np.cos(h / 7.0)
            rows.append({
                "mean_co2":     float(base["mean_co2"] + co2_shift),
                "load":         float(max(0.0, base["load"] + load_shift)),
                "outdoor_temp": float(base["outdoor_temp"] + temp_shift),
                "solar_rad":    float(max(0.0, base["solar_rad"] + solar_shift)),
            })
        X_future = pd.DataFrame(rows, columns=cols)

    # predict CPI
    dmat = xgb.DMatrix(X_future, feature_names=cols)
    cpi_pred = model.predict(dmat)

    out = X_future.copy()
    out["CPI_Index_calculated"] = cpi_pred
    out["hour_ahead"] = [f"H+{i}" for i in range(1, 25)]
    return out


def normalized(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    mm = df[cols].copy()
    for c in cols:
        lo, hi = float(mm[c].min()), float(mm[c].max())
        mm[c] = 0.0 if hi == lo else (mm[c] - lo) / (hi - lo)
    return mm

# ---------- LLM helpers (AI Studio via google-generativeai) ----------
def list_gemini_models(api_key: str):
    """Return list of (full_name, short_id, supports_generateContent)."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    out = []
    for m in genai.list_models():
        supports = "generateContent" in getattr(m, "supported_generation_methods", [])
        full_name = m.name
        short_id = full_name.split("/", 1)[-1]
        out.append((full_name, short_id, supports))
    return out

def call_gemini(prompt_text: str, api_key: str, preferred_model: str = "", temperature: float = 0.3) -> str:
    """
    Robust model discovery + fallback. Now supports temperature.
    """
    import google.generativeai as genai
    if not api_key:
        raise ValueError("Missing Gemini API key. Provide it in the LLM section.")
    genai.configure(api_key=api_key)

    tried, last_err = [], None
    candidates = []
    if preferred_model:
        candidates.extend([
            preferred_model,
            preferred_model if preferred_model.startswith("models/") else f"models/{preferred_model}"
        ])
    try:
        for full_name, short_id, supports in list_gemini_models(api_key):
            if supports:
                candidates.extend([short_id, full_name])
    except Exception:
        candidates.extend(["gemini-1.5-flash", "models/gemini-1.5-flash",
                           "gemini-1.5-flash-latest", "models/gemini-1.5-flash-latest"])

    seen, ordered = set(), []
    for c in candidates:
        if c and c not in seen:
            seen.add(c); ordered.append(c)

    gen_cfg = {"temperature": float(temperature)}  # ← here

    for model_name in ordered:
        try:
            tried.append(model_name)
            model = genai.GenerativeModel(model_name)
            resp = model.generate_content(prompt_text, generation_config=gen_cfg)  # ← and here
            if getattr(resp, "text", None):
                return resp.text
            parts = []
            for cand in getattr(resp, "candidates", []) or []:
                for p in getattr(cand.content, "parts", []) or []:
                    t = getattr(p, "text", None)
                    if t: parts.append(t)
            if parts:
                return "\n".join(parts)
            raise RuntimeError(f"Empty response from {model_name}")
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"All model attempts failed ({', '.join(tried)}). Last error: {last_err}")


def to_llm_records_historical(df: pd.DataFrame) -> list:
    keep = ["mean_co2", "load", "outdoor_temp", "solar_rad"]
    if "carbon_usage_kg" in df.columns: keep.append("carbon_usage_kg")
    if "CPI_Index_calculated" in df.columns: keep.append("CPI_Index_calculated")
    hist = df.tail(24).copy()
    cols = [c for c in keep if c in hist.columns]
    return hist[cols].reset_index(drop=True).to_dict(orient="records")

def to_llm_records_predicted(df_pred: pd.DataFrame) -> list:
    keep = ["mean_co2", "load", "outdoor_temp", "solar_rad", "CPI_Index_calculated"]
    cols = [c for c in keep if c in df_pred.columns]
    return df_pred[cols].reset_index(drop=True).to_dict(orient="records")

def render_recs_markdown(llm_text: str):
    """
    Accepts LLM output expected to be a JSON array of objects.
    - Tolerates code fences (```json ... ```), or leading/trailing prose.
    - If valid JSON array -> render as readable Markdown list.
    - Else -> show the original text.
    """
    import re

    text = llm_text.strip()

    # Strip common code-fence wrappers
    fence = re.findall(r"```(?:json|JSON)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence[0].strip()

    # Try to isolate the first JSON array if there is surrounding prose
    array_match = re.search(r"\[\s*\{[\s\S]*\}\s*\]", text)
    if array_match:
        text = array_match.group(0)

    try:
        data = json.loads(text)
    except Exception:
        # Fallback: not valid JSON → show as-is
        st.markdown(text)
        return

    if not isinstance(data, list):
        st.markdown(text)
        return

    md = ["### 📋 Recommendations"]
    for i, item in enumerate(data, 1):
        action = str(item.get("Action", "")).strip()
        when = str(item.get("When", "")).strip()
        why = str(item.get("Why", "")).strip()
        effect = str(item.get("Expected effect", item.get("Expected Effect", ""))).strip()

        md.append(f"**{i}. {action or '(No action provided)'}**")
        if when:
            md.append(f"- **When:** {when}")
        if why:
            md.append(f"- **Why:** {why}")
        if effect:
            md.append(f"- **Expected effect:** {effect}")
        md.append("")  # blank line after each item

    st.markdown("\n".join(md))


# ====================== Upload (required) ======================
st.markdown("#### 📥 Upload JSON")
uploaded = st.file_uploader(
    "Drag & drop a JSON file with columns: mean_co2, load, outdoor_temp, solar_rad",
    type=["json"]
)

# Stop here until a file is provided
if uploaded is None:
    st.info("Waiting for a JSON upload to start the forecast…")
    st.stop()

# ====================== Pipeline (runs only after upload) ======================
try:
    # Load uploaded data
    df_hist = df_from_json_bytes(uploaded.read())
    st.success(f"✅ Loaded {len(df_hist)} rows from uploaded JSON")
    st.dataframe(df_hist.tail(8))

    # Carbon pricing sliders (keep visible & simple)
    st.markdown("#### 🧮 Carbon pricing")
    col_cp1, col_cp2 = st.columns(2)
    with col_cp1:
        carbon_price = st.slider("Carbon price ($ per tCO₂)", min_value=0, max_value=300, value=80, step=5)
    with col_cp2:
        emissions_factor = st.slider("Grid emissions factor (kgCO₂/kWh)", min_value=0.0, max_value=1.5, value=0.40, step=0.01)

    # Load model & forecast
    model = load_xgb_model("xgb_cpi_model.json")
    df_pred = predict_next_24_hours(df_hist, model)

    # Compute carbon & cost (forecast)
    df_pred = df_pred.copy()
    df_pred["carbon_usage_kg"] = df_pred["load"] * emissions_factor
    df_pred["carbon_cost_$"] = (df_pred["carbon_usage_kg"] / 1000.0) * carbon_price

    # ---------- Forecast chart (Plotly): drivers (norm) + CPI ----------
    drivers = ["mean_co2", "load", "outdoor_temp", "solar_rad"]
    norm = normalized(df_pred, drivers)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for c in drivers:
        fig.add_trace(
            go.Scatter(x=df_pred["hour_ahead"], y=norm[c], mode="lines+markers", name=f"{c} (norm)"),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(x=df_pred["hour_ahead"], y=df_pred["CPI_Index_calculated"], mode="lines+markers",
                   name="CPI (pred)"),
        secondary_y=True,
    )
    fig.update_layout(
        title="Forecast (next 24 hours)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_yaxes(title_text="Normalized drivers (0–1)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="CPI (pred)", secondary_y=True)
    st.subheader("📈 Forecast (next 24 hours)")
    st.plotly_chart(fig, use_container_width=True)

    # ---------- Contexted KPI Summary ----------
    st.markdown("### 📊 KPI Summary")
    # Use up to last 48h of available history for context if CPI exists there
    hist_window = df_hist.tail(48).copy() if len(df_hist) > 48 else df_hist.copy()
    hist_cpi_available = "CPI_Index_calculated" in hist_window.columns and hist_window["CPI_Index_calculated"].notna().any()
    hist_avg_cpi = float(hist_window["CPI_Index_calculated"].mean()) if hist_cpi_available else np.nan

    pred_avg_cpi = float(df_pred["CPI_Index_calculated"].mean())
    pred_min_cpi = float(df_pred["CPI_Index_calculated"].min())
    pred_max_cpi = float(df_pred["CPI_Index_calculated"].max())
    pred_std_cpi = float(df_pred["CPI_Index_calculated"].std())
    lw_cpi = float(np.average(df_pred["CPI_Index_calculated"], weights=np.maximum(df_pred["load"], 1e-6)))

    if hist_cpi_available and len(hist_window) >= 8:
        pct_rank = 100.0 * ((hist_window["CPI_Index_calculated"] <= pred_avg_cpi).sum() / len(hist_window))
        pct_label = f"{pct_rank:.0f}th pct"
    else:
        pct_label = "—"

    worst_label = df_pred.loc[df_pred["CPI_Index_calculated"].idxmin(), "hour_ahead"]
    best_label  = df_pred.loc[df_pred["CPI_Index_calculated"].idxmax(), "hour_ahead"]
    max_ramp = float(df_pred["CPI_Index_calculated"].diff().abs().max())

    co2_thresh = 800
    co2_hours_over = int((df_pred["mean_co2"] > co2_thresh).sum())
    co2_mean = float(df_pred["mean_co2"].mean())
    co2_max  = float(df_pred["mean_co2"].max())

    # Carbon cost summary
    total_carbon_pred_kg = float(df_pred["carbon_usage_kg"].sum())
    total_cost_pred = float(df_pred["carbon_cost_$"].sum())
    avg_cost_per_kwh = float((df_pred["carbon_cost_$"].sum() / max(df_pred["load"].sum(), 1e-6)))

    row1 = st.columns(5)
    row1[0].metric("Hist Avg CPI (≤48h)", f"{hist_avg_cpi:.2f}" if not np.isnan(hist_avg_cpi) else "—")
    row1[1].metric("Pred Avg CPI (24h)", f"{pred_avg_cpi:.2f}",
                   delta=f"{(pred_avg_cpi - hist_avg_cpi):+.2f}" if not np.isnan(hist_avg_cpi) else None)
    row1[2].metric("Percentile vs Hist", pct_label)
    row1[3].metric("Load-weighted CPI", f"{lw_cpi:.2f}")
    row1[4].metric("Volatility (Std)", f"{pred_std_cpi:.2f}")

    row2 = st.columns(5)
    row2[0].metric("Min CPI (hour)", f"{pred_min_cpi:.2f}", worst_label)
    row2[1].metric("Max CPI (hour)", f"{pred_max_cpi:.2f}", best_label)
    row2[2].metric("Max ramp |ΔCPI|", f"{max_ramp:.2f}")
    row2[3].metric("Hours CPI < 50", f"{int((df_pred['CPI_Index_calculated'] < 50).sum())}")
    row2[4].metric("CO₂ > 800 ppm (hrs)", f"{co2_hours_over}")
    st.caption(f"CO₂ next 24h — mean: {co2_mean:.0f} ppm, max: {co2_max:.0f} ppm (threshold {co2_thresh} ppm)")

    st.markdown("### 💵 Carbon price impact")
    cA, cB, cC = st.columns(3)
    cA.metric("Forecast carbon (24h)", f"{total_carbon_pred_kg:,.0f} kg CO₂")
    cB.metric("Forecast carbon cost (24h)", f"${total_cost_pred:,.2f}")
    cC.metric("Avg carbon cost per kWh", f"${avg_cost_per_kwh:.3f}")

    # ---------- Hourly decision table (includes carbon columns) ----------
    tab = df_pred[[
        "hour_ahead", "CPI_Index_calculated", "mean_co2", "load",
        "outdoor_temp", "solar_rad", "carbon_usage_kg", "carbon_cost_$"
    ]].copy()
    tab["ΔCPI"]  = tab["CPI_Index_calculated"].diff().round(2)
    tab["ΔCO₂"]  = tab["mean_co2"].diff().round(2)
    tab["ΔLoad"] = tab["load"].diff().round(2)
    tab["CO₂>800"] = (tab["mean_co2"] > co2_thresh)
    q75 = float(df_pred["load"].quantile(0.75))
    tab["High Load (Q4)"] = (tab["load"] >= q75)

    def _hint(row):
        hints = []
        if row["CO₂>800"]: hints.append("Boost ventilation")
        if row["High Load (Q4)"]: hints.append("Shift/curtail non-critical")
        return ", ".join(hints) if hints else ""
    tab["Hint"] = tab.apply(_hint, axis=1)

    view = tab.copy()
    view.columns = ["Hour", "CPI", "CO₂ (ppm)", "Load (kW)", "Outdoor °C", "Solar (W/m²)",
                    "Carbon (kg)", "Carbon cost ($)", "ΔCPI", "ΔCO₂", "ΔLoad",
                    "CO₂>800", "High Load (Q4)", "Hint"]

    def _color_flags(s):
        return [("background-color: #f77f48" if v is True else "") for v in s]
    def _color_delta(s):
        out = []
        for v in s:
            if pd.isna(v): out.append("")
            elif abs(v) < 0.01: out.append("")
            elif v > 0: out.append("background-color: #008000")  # rising
            else: out.append("background-color: #8B0000")        # falling
        return out

    st.subheader("🧾 Hourly forecast table")
    st.dataframe(
        view.style
            .format({
                "CPI": "{:.2f}",
                "CO₂ (ppm)": "{:.0f}",
                "Load (kW)": "{:.2f}",
                "Outdoor °C": "{:.1f}",
                "Solar (W/m²)": "{:.0f}",
                "Carbon (kg)": "{:.0f}",
                "Carbon cost ($)": "{:.2f}",
                "ΔCPI": "{:.2f}",
                "ΔCO₂": "{:.0f}",
                "ΔLoad": "{:.2f}",
            })
            .apply(_color_flags, subset=["CO₂>800"])
            .apply(_color_flags, subset=["High Load (Q4)"])
            .apply(_color_delta, subset=["ΔCPI"])
            .apply(_color_delta, subset=["ΔCO₂"])
            .apply(_color_delta, subset=["ΔLoad"]),
        use_container_width=True,
        height=480
    )

    # ---------- LLM Recommendations ----------
    st.subheader("🤖 LLM Recommendations (Gemini)")
    gemini_key = st.text_input("Gemini API Key (AI Studio)", os.getenv("GEMINI_API_KEY", ""), type="password")
    model_override = st.text_input("Gemini model override (optional)", value="gemini-1.5-flash")

    hist_records = to_llm_records_historical(df_hist)
    pred_records = to_llm_records_predicted(df_pred)
    prompt_text = PROMPT_TEMPLATE.format(
        historical_data=json.dumps(hist_records, indent=2),
        predicted_data=json.dumps(pred_records, indent=2)
    )

    # with st.expander("LLM payload (debug)", expanded=False):
    #     st.json({"historical": hist_records, "predicted": pred_records})

    if gemini_key:
        if st.button("Generate Recommendations"):
            try:
                llm_text = call_gemini(
        prompt_text,
        gemini_key,
        preferred_model=model_override.strip(),
        temperature=0.3, 
    )

                render_recs_markdown(llm_text)  # ← readable Markdown

                with st.expander("Raw JSON (debug)"):
                    # Try to pretty-print JSON if possible; else show as text
                    try:
                        obj = json.loads(llm_text)
                        st.code(json.dumps(obj, indent=2), language="json")
                    except Exception:
                        st.code(llm_text)
            except Exception as llm_err:
                st.error(f"LLM error: {llm_err}")
        else:
            st.info("Enter your Gemini API key above to generate recommendations.")


except Exception as e:
    st.error(f"❌ Error: {e}")
