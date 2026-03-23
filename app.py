"""
app.py — Hospital Resource Intelligence System
Main Streamlit entry point with sidebar navigation.
"""

import streamlit as st
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    layout="wide",
    page_title="Hospital Command Center",
    page_icon="🏥",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; background-color: #0d1117; color: #e6edf3; }
section[data-testid="stSidebar"] { background: #161b22 !important; border-right: 1px solid #30363d; }
section[data-testid="stSidebar"] * { color: #e6edf3 !important; }
.metric-card {
    background: linear-gradient(135deg,#161b22 0%,#1c2128 100%);
    border: 1px solid #30363d; border-radius: 12px;
    padding: 18px 14px; text-align: center; margin-bottom: 8px;
}
.alert-critical { border-left: 4px solid #f85149; background: #1a0f0e; padding:12px; border-radius:8px; margin:6px 0; }
.alert-warning  { border-left: 4px solid #e3b341; background: #1a150a; padding:12px; border-radius:8px; margin:6px 0; }
.alert-info     { border-left: 4px solid #3fb950; background: #0a1a0d; padding:12px; border-radius:8px; margin:6px 0; }
.kpi-red    { color: #f85149; font-size: 2rem; font-weight: 700; }
.kpi-amber  { color: #e3b341; font-size: 2rem; font-weight: 700; }
.kpi-green  { color: #3fb950; font-size: 2rem; font-weight: 700; }
.kpi-blue   { color: #58a6ff; font-size: 2rem; font-weight: 700; }
.rec-card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; margin:8px 0; }
h1,h2,h3 { color: #e6edf3 !important; }
.stDataFrame { background: #161b22 !important; }
div[data-testid="stMetricValue"] { color: #58a6ff; }
.stButton button { background:#1f6feb; color:#fff; border:none; border-radius:8px; }
.stButton button:hover { background:#388bfd; }
hr { border-color: #30363d; }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#e6edf3', family='Inter'),
    xaxis=dict(gridcolor='#30363d', zerolinecolor='#30363d'),
    yaxis=dict(gridcolor='#30363d', zerolinecolor='#30363d'),
    margin=dict(l=40, r=20, t=40, b=40),
)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
PAGES = {
    "🏥 Command Center":          "home",
    "📈 Patient Inflow Forecast":  "inflow",
    "🛏️ ICU & Bed Management":    "icu",
    "👨‍⚕️ Staff Management":        "staff",
    "⚠️ Alert System":            "alerts",
    "🤖 Decision Support":        "decision",
    "⚡ What-If Simulation":      "simulation",
    "🩺 Patient Risk Predictor":  "predictor",
    "📊 Model Performance":       "model_perf",
    "📋 Data Explorer":           "data_explorer",
}

with st.sidebar:
    st.markdown("## 🏥 HRI System")
    st.markdown(f"**{datetime.now().strftime('%A, %d %b %Y')}**")
    st.markdown(f"🕐 `{datetime.now().strftime('%H:%M:%S')}`")
    st.markdown("---")
    page_label = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e'>📌 130 US Hospitals · 1999–2008<br>~101,766 patient records</small>",
        unsafe_allow_html=True,
    )

page_key = PAGES[page_label]

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown(
    f"<h1 style='margin-bottom:0'>🏥 Hospital Resource Intelligence System</h1>"
    f"<p style='color:#8b949e;margin-top:0'>AI-powered hospital operations command center &nbsp;|&nbsp; "
    f"Last updated: {datetime.now().strftime('%H:%M:%S')}</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr>", unsafe_allow_html=True)

# ── LOAD DATA (shared cache) ──────────────────────────────────────────────────
@st.cache_data(ttl=600)
def load_data():
    import pandas as pd, numpy as np
    path = os.path.join(os.path.dirname(__file__), "data", "diabetic_data.csv")
    if not os.path.exists(path):
        path2 = os.path.join(os.path.dirname(__file__), "data", "cleaned_data.csv")
        if os.path.exists(path2):
            return pd.read_csv(path2)
        # Synthetic fallback
        np.random.seed(42)
        n = 5000
        return pd.DataFrame({
            "time_in_hospital":    np.random.randint(1,14,n),
            "num_medications":     np.random.randint(1,30,n),
            "num_procedures":      np.random.randint(0,7,n),
            "num_lab_procedures":  np.random.randint(1,70,n),
            "number_inpatient":    np.random.randint(0,5,n),
            "number_outpatient":   np.random.randint(0,10,n),
            "number_emergency":    np.random.randint(0,5,n),
            "number_diagnoses":    np.random.randint(1,9,n),
            "admission_type_id":   np.random.randint(1,8,n),
            "discharge_disposition_id": np.random.randint(1,18,n),
            "age":    np.random.choice(["[20-30)","[30-40)","[40-50)","[50-60)","[60-70)","[70-80)","[80-90)"],n),
            "gender": np.random.choice(["Male","Female"],n),
            "race":   np.random.choice(["Caucasian","AfricanAmerican","Hispanic","Asian","Other"],n),
            "readmitted": np.random.choice(["NO",">30","<30"],n,p=[0.54,0.35,0.11]),
            "diag_1": np.random.choice(["250","428","414","786","496","276","401","585"],n),
            "A1Cresult": np.random.choice(["None",">8",">7","Norm"],n),
            "insulin": np.random.choice(["No","Steady","Up","Down"],n),
            "metformin": np.random.choice(["No","Steady","Up"],n),
        })
    df = pd.read_csv(path)
    df.replace("?", float("nan"), inplace=True)
    df = df[~df.get("discharge_disposition_id", pd.Series()).isin([11,19,20,21])]
    return df

@st.cache_data(ttl=600)
def get_processed():
    import pandas as pd, numpy as np
    from utils import engineer_features, assign_simulated_dates, compute_daily_inflow
    df = load_data()
    df = engineer_features(df)
    df = assign_simulated_dates(df)
    daily = compute_daily_inflow(df)
    return df, daily

# ── PAGE ROUTING ──────────────────────────────────────────────────────────────
try:
    df, daily = get_processed()
except Exception as e:
    st.error(f"Data load error: {e}")
    st.stop()

if page_key == "home":
    from pages.p1_home import render
elif page_key == "inflow":
    from pages.p2_inflow import render
elif page_key == "icu":
    from pages.p3_icu import render
elif page_key == "staff":
    from pages.p4_staff import render
elif page_key == "alerts":
    from pages.p5_alerts import render
elif page_key == "decision":
    from pages.p6_decision import render
elif page_key == "simulation":
    from pages.p7_simulation import render
elif page_key == "predictor":
    from pages.p8_predictor import render
elif page_key == "model_perf":
    from pages.p9_model_perf import render
elif page_key == "data_explorer":
    from pages.p10_data_explorer import render

render(df, daily, PLOTLY_LAYOUT)
