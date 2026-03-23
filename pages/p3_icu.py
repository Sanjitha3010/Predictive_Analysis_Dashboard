"""Page 3 — ICU & Bed Management"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import get_department_bed_status

def render(df, daily, PL):
    st.subheader("🛏️ ICU & Bed Management")
    np.random.seed(7)

    icu_cap = 20
    icu_occ = int(icu_cap * np.random.uniform(0.70, 0.92))
    icu_pct = icu_occ / icu_cap * 100
    avail   = icu_cap - icu_occ
    avg_los = round(df["time_in_hospital"].mean(), 1) if "time_in_hospital" in df.columns else 4.4

    # KPIs
    k1,k2,k3,k4 = st.columns(4)
    def kpi(col, lbl, val, color="#58a6ff"):
        col.markdown(
            f'<div class="metric-card"><p style="color:#8b949e;font-size:.75rem;margin:0">{lbl}</p>'
            f'<p style="color:{color};font-size:1.8rem;font-weight:700;margin:4px 0">{val}</p></div>',
            unsafe_allow_html=True)
    color_icu = "#f85149" if icu_pct>=90 else ("#e3b341" if icu_pct>=75 else "#3fb950")
    kpi(k1,"ICU Occupancy %", f"{icu_pct:.0f}%", color_icu)
    kpi(k2,"Available ICU Beds", str(avail))
    kpi(k3,"Critical Patients", str(icu_occ))
    kpi(k4,"Avg Length of Stay", f"{avg_los} days")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        # 14-day ICU demand forecast bar
        days14 = pd.date_range(pd.Timestamp.today(), periods=14)
        dem = [int(icu_occ + np.random.uniform(-2,4)) for _ in range(14)]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=days14, y=dem,
            marker_color=["#f85149" if v/icu_cap>0.9 else ("#e3b341" if v/icu_cap>0.75 else "#58a6ff") for v in dem],
            name="ICU Demand"))
        fig.add_hline(y=icu_cap*0.9, line_dash="dash", line_color="#f85149",
                      annotation_text="90% Capacity")
        fig.update_layout(**PL, height=280, title_text="14-Day ICU Demand Forecast")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Bed occupancy by dept
        bed_df = get_department_bed_status(icu_pct)
        fig2 = go.Figure(go.Bar(
            x=bed_df["Occupancy %"], y=bed_df["Department"],
            orientation="h",
            marker_color=["#f85149" if v>=85 else ("#e3b341" if v>=70 else "#3fb950")
                          for v in bed_df["Occupancy %"]]))
        fig2.update_layout(**PL, height=280, title_text="Bed Occupancy by Department",
                           xaxis_title="Occupancy %")
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        # ICU admission rate by diag
        if "diag_group" in df.columns and "icu_flag" in df.columns:
            icu_diag = df.groupby("diag_group")["icu_flag"].mean().sort_values(ascending=False)
            fig3 = go.Figure(go.Bar(
                x=icu_diag.index, y=icu_diag.values,
                marker_color="#e3b341"))
            fig3.update_layout(**PL, height=260, title_text="ICU Rate by Diagnosis Group",
                               yaxis_title="ICU Rate")
            st.plotly_chart(fig3, use_container_width=True)

    with c4:
        # LOS distribution
        if "time_in_hospital" in df.columns:
            los = df["time_in_hospital"].dropna()
            fig4 = go.Figure()
            fig4.add_trace(go.Histogram(x=los, nbinsx=14, marker_color="#58a6ff", name="LOS"))
            fig4.add_vline(x=los.mean(), line_dash="dash", line_color="#f85149",
                           annotation_text=f"Mean {los.mean():.1f}d")
            fig4.add_vline(x=los.median(), line_dash="dot", line_color="#3fb950",
                           annotation_text=f"Median {los.median():.1f}d")
            fig4.update_layout(**PL, height=260, title_text="Length of Stay Distribution",
                               xaxis_title="Days")
            st.plotly_chart(fig4, use_container_width=True)

    # Capacity planning table
    st.markdown("**📋 Department Capacity Planning Table**")
    d = bed_df[["Department","Capacity","Current Occupancy","Occupancy %",
                "Predicted Tomorrow %","Status","Action Needed"]].copy()
    st.dataframe(d, use_container_width=True, hide_index=True)
