"""Page 5 — Alert System"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from utils import generate_alerts, get_alert_history
from datetime import datetime

def render(df, daily, PL):
    st.subheader("⚠️ Alert Command Center")

    avg_inf = daily["daily_patient_count"].mean() if len(daily) else 130
    pred_inf = avg_inf * 1.12
    icu_pct  = 88.0
    readm_pct = 35.0

    # Threshold settings
    with st.expander("⚙️ Alert Threshold Settings", expanded=False):
        t1, t2, t3 = st.columns(3)
        icu_thresh  = t1.slider("ICU Critical %",      70, 98, 90)
        readm_thresh= t2.slider("Readmission Risk %",  10, 50, 30)
        staff_thresh= t3.slider("Staff Shortage %",    60, 95, 85)
        custom = {"icu_critical":icu_thresh,"icu_warning":icu_thresh-15,
                  "readmission_high":readm_thresh/100,"readmission_medium":0.40,
                  "staff_shortage":staff_thresh,"inflow_spike":1.20,"inflow_surge":1.40}

    alerts = generate_alerts(icu_pct, readm_pct, pred_inf, avg_inf, 87,
                             thresholds=custom)

    sev_filter = st.selectbox("Filter by severity", ["ALL","CRITICAL","WARNING","INFO"])
    filt = alerts if sev_filter=="ALL" else [a for a in alerts if a["severity"]==sev_filter]

    st.markdown(f"**{len(filt)} alerts displayed**")

    # Alert cards
    for a in filt:
        cls = {"CRITICAL":"alert-critical","WARNING":"alert-warning","INFO":"alert-info"}.get(
              a["severity"],"alert-info")
        col1, col2 = st.columns([5, 1])
        with col1:
            st.markdown(
                f'<div class="{cls}">'
                f'<b>[{a["severity"]}]</b> {a["message"]}<br>'
                f'<small>🕐 {a["timestamp"]} &nbsp;|&nbsp; '
                f'💡 {a["recommended_action"]}</small>'
                f'</div>', unsafe_allow_html=True)
        with col2:
            if st.button("✓ Ack", key=f"ack_{a['id']}"):
                st.success("Acknowledged")

    st.markdown("---")
    # Alert history log
    st.markdown("**📋 Alert History (Last 30)**")
    hist = get_alert_history(30)
    sev_hist = st.selectbox("Filter history", ["ALL","CRITICAL","WARNING","INFO"],
                            key="hist_filter")
    d = hist if sev_hist=="ALL" else hist[hist["Severity"]==sev_hist]

    def color_sev(v):
        m = {"CRITICAL":"background-color:#1a0f0e;color:#f85149",
             "WARNING": "background-color:#1a150a;color:#e3b341",
             "INFO":    "background-color:#0a1a0d;color:#3fb950"}
        return m.get(v,"")

    st.dataframe(d.style.applymap(color_sev, subset=["Severity"]),
                 use_container_width=True, hide_index=True)

    # Alert count chart
    counts = hist["Severity"].value_counts()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=["#f85149","#e3b341","#3fb950"]))
    fig.update_layout(**PL, height=220, title_text="Alert Distribution by Severity")
    st.plotly_chart(fig, use_container_width=True)
