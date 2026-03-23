"""Page 4 — Staff Management"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from utils import get_staffing_table

def render(df, daily, PL):
    st.subheader("👨‍⚕️ Staff Management")
    np.random.seed(5)
    avg_inf = daily["daily_patient_count"].mean() if len(daily) else 130
    today_staff  = int(avg_inf * 0.35)
    tomor_staff  = int(avg_inf * np.random.uniform(0.33, 0.40))
    workload_idx = round(np.random.uniform(72, 95), 1)
    eff_score    = round(np.random.uniform(0.78, 0.93), 2)

    k1,k2,k3,k4 = st.columns(4)
    def kpi(col, lbl, val, color="#58a6ff"):
        col.markdown(
            f'<div class="metric-card"><p style="color:#8b949e;font-size:.75rem;margin:0">{lbl}</p>'
            f'<p style="color:{color};font-size:1.8rem;font-weight:700;margin:4px 0">{val}</p></div>',
            unsafe_allow_html=True)
    kpi(k1,"Staff Needed Today",    str(today_staff))
    kpi(k2,"Staff Needed Tomorrow", str(tomor_staff))
    wl_color = "#f85149" if workload_idx>90 else ("#e3b341" if workload_idx>75 else "#3fb950")
    kpi(k3,"Workload Index",        f"{workload_idx}%", wl_color)
    kpi(k4,"Efficiency Score",      f"{eff_score:.0%}", "#3fb950")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        # 7-day staffing area chart
        days7 = pd.date_range(pd.Timestamp.today(), periods=7)
        sr = [int(today_staff + np.random.uniform(-3,5)) for _ in range(7)]
        fig = go.Figure(go.Scatter(
            x=days7, y=sr, fill="tozeroy",
            fillcolor="rgba(88,166,255,0.12)",
            line=dict(color="#58a6ff", width=2), name="Staff Required"))
        fig.update_layout(**PL, height=260, title_text="7-Day Staffing Forecast")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Dept grouped bar: required vs available
        stf_df = get_staffing_table()
        fig2 = go.Figure([
            go.Bar(name="Available", x=stf_df["Department"], y=stf_df["Staff Available"],
                   marker_color="#3fb950"),
            go.Bar(name="Required",  x=stf_df["Department"], y=stf_df["Staff Required"],
                   marker_color="#f85149"),
        ])
        fig2.update_layout(**PL, barmode="group", height=260,
                           title_text="Staff Available vs Required by Department")
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        # Workload heatmap hour × day
        hours = [f"{h:02d}:00" for h in range(6,22,2)]
        days_s = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        z = np.random.uniform(40, 130, (len(hours), 7))
        fig3 = go.Figure(go.Heatmap(
            z=z, x=days_s, y=hours,
            colorscale=[[0,"#3fb950"],[0.6,"#e3b341"],[1,"#f85149"]]))
        fig3.update_layout(**PL, height=260, title_text="Workload Heatmap (Hour × Day)")
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        # Efficiency scatter
        vols = np.random.randint(80,180, 30)
        effs = 0.95 - (vols - 80)/100*0.25 + np.random.normal(0,0.03,30)
        fig4 = go.Figure(go.Scatter(
            x=vols, y=effs, mode="markers",
            marker=dict(color="#bc8cff", size=8, opacity=0.7)))
        fig4.update_layout(**PL, height=260, title_text="Staff Efficiency vs Patient Volume",
                           xaxis_title="Patient Volume", yaxis_title="Efficiency Score")
        st.plotly_chart(fig4, use_container_width=True)

    # Recommendations
    st.markdown("**💡 AI Staffing Recommendations**")
    recs = [
        "⚠️ Cardiology projected at 115% load on Tuesday — schedule 2 additional nurses",
        "✅ Redistribute 1 FTE from Orthopedics to ICU on Wednesday night shift",
        "📋 Neurology understaffed on Fridays — reallocate from General Medicine",
        "🔔 Approve overtime pre-authorization for 3 Emergency nurses (high-inflow week)",
        "📊 Pediatrics within normal bounds — no action required this week",
    ]
    for r in recs:
        st.markdown(
            f'<div class="rec-card">{"🔴" if "⚠️" in r else "🟢"} {r}</div>',
            unsafe_allow_html=True)
