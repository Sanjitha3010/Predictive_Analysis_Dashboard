"""Page 7 — What-If Simulation Engine"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import run_simulation, build_scenario_comparison, get_risk_narrative

def render(df, daily, PL):
    st.subheader("⚡ What-If Simulation Engine")

    avg_inf = daily["daily_patient_count"].mean() if len(daily) else 130
    BASE = run_simulation(avg_inf, 74.0, 45, 0.38, 20)

    # ── Sidebar-style controls ─────────────────────────────────────────────
    st.markdown("**🎛️ Scenario Controls**")
    s1, s2, s3 = st.columns(3)
    inflow_chg  = s1.slider("Patient Inflow Change %",   -50, 100, 0, step=5)
    staff_avail = s2.slider("Staff Availability %",       50, 150, 100, step=5)
    icu_delta   = s3.slider("ICU Capacity Change (beds)", -20,  40, 0, step=1)

    s4, s5 = st.columns(2)
    epidemic    = s4.checkbox("🦠 Epidemic / Surge Mode (×1.8 inflow)")
    season      = s5.selectbox("Season", ["Spring","Summer","Monsoon","Winter"])

    # Run scenario
    SCEN = run_simulation(
        avg_inf, 74.0, 45, 0.38, 20,
        inflow_change_pct=inflow_chg,
        staff_availability_pct=staff_avail,
        icu_capacity_change=icu_delta,
        epidemic_surge=epidemic,
        season=season,
    )

    st.markdown("---")
    st.markdown("**📊 Impact Dashboard**")

    k1,k2,k3,k4,k5 = st.columns(5)
    def kpi(col, lbl, val, color="#58a6ff"):
        col.markdown(
            f'<div class="metric-card"><p style="color:#8b949e;font-size:.7rem;margin:0">{lbl}</p>'
            f'<p style="color:{color};font-size:1.6rem;font-weight:700;margin:4px 0">{val}</p></div>',
            unsafe_allow_html=True)

    icu_col = "#f85149" if SCEN["proj_icu_pct"]>=90 else ("#e3b341" if SCEN["proj_icu_pct"]>=75 else "#3fb950")
    beds_sign = "+" if SCEN["beds_delta"]>=0 else ""
    risk_pct = SCEN["proj_risk"]*100

    kpi(k1, "Projected Inflow",    f"{SCEN['proj_inflow']:.0f}")
    kpi(k2, "ICU Occupancy %",     f"{SCEN['proj_icu_pct']:.0f}%", icu_col)
    kpi(k3, "Staff Required",      str(SCEN["proj_staff"]))
    kpi(k4, "Readmission Risk",    f"{risk_pct:.0f}%",
        "#f85149" if risk_pct>40 else "#e3b341")
    kpi(k5, "Beds Surplus/Deficit",f"{beds_sign}{SCEN['beds_delta']:.0f}",
        "#3fb950" if SCEN["beds_delta"]>=0 else "#f85149")

    st.markdown("---")

    # Comparison table
    st.markdown("**📋 Baseline vs Scenario Comparison**")
    cmp = build_scenario_comparison(BASE, SCEN)
    st.dataframe(cmp[["Metric","Baseline","Scenario","Change"]],
                 use_container_width=True, hide_index=True)

    # Risk narrative
    narrative = get_risk_narrative(SCEN, BASE)
    st.markdown(
        f'<div class="rec-card" style="border-left:4px solid #e3b341;">{narrative}</div>',
        unsafe_allow_html=True)

    # Visual: radar comparison
    st.markdown("**📡 Scenario Radar Chart**")
    cats = ["Inflow","ICU %","Staff","Risk %"]
    base_vals = [BASE["proj_inflow"]/180*100, BASE["proj_icu_pct"],
                 BASE["proj_staff"]/80*100,   BASE["proj_risk"]*100]
    scen_vals = [SCEN["proj_inflow"]/180*100, SCEN["proj_icu_pct"],
                 SCEN["proj_staff"]/80*100,   SCEN["proj_risk"]*100]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=base_vals+[base_vals[0]], theta=cats+[cats[0]],
                                   fill="toself", name="Baseline",
                                   line_color="#58a6ff", fillcolor="rgba(88,166,255,0.15)"))
    fig.add_trace(go.Scatterpolar(r=scen_vals+[scen_vals[0]], theta=cats+[cats[0]],
                                   fill="toself", name="Scenario",
                                   line_color="#f85149", fillcolor="rgba(248,81,73,0.15)"))
    fig.update_layout(**PL, polar=dict(bgcolor="rgba(0,0,0,0)",
                       radialaxis=dict(gridcolor="#30363d")), height=350)
    st.plotly_chart(fig, use_container_width=True)
