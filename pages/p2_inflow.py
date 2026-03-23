"""Page 2 — Patient Inflow Forecast"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import forecast_next_n_days

def render(df, daily, PL):
    st.subheader("📈 Patient Inflow Forecast")

    col_f, col_d = st.columns([3, 1])
    with col_d:
        n_days = st.slider("Forecast horizon (days)", 7, 60, 30)

    avg_inf = daily["daily_patient_count"].mean()
    last_v  = daily["daily_patient_count"].iloc[-1] if len(daily) else avg_inf
    fcast   = forecast_next_n_days(last_v, avg_inf, n=n_days)

    # ── 1. Historical + Forecast ──────────────────────────────────────────
    hist = daily.tail(90)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["simulated_date"], y=hist["daily_patient_count"],
        name="Historical", line=dict(color="#58a6ff", width=2)))
    fig.add_trace(go.Scatter(
        x=fcast["date"], y=fcast["predicted_inflow"],
        name="Forecast", line=dict(color="#f85149", width=2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=pd.concat([fcast["date"], fcast["date"][::-1]]),
        y=pd.concat([fcast["ci_upper"], fcast["ci_lower"][::-1]]),
        fill="toself", fillcolor="rgba(248,81,73,0.1)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
    fig.update_layout(**PL, height=320, title_text="Historical & Forecasted Patient Inflow")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        # ── 2. Day-of-week ────────────────────────────────────────────────
        dow_avg = daily.groupby("day_of_week")["daily_patient_count"].mean()
        days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fig2 = go.Figure(go.Bar(
            x=days, y=[dow_avg.get(i, avg_inf) for i in range(7)],
            marker_color="#e3b341"))
        fig2.update_layout(**PL, height=260, title_text="Avg Inflow by Day of Week")
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        # ── 3. Monthly seasonal ───────────────────────────────────────────
        mon_avg = daily.groupby("month")["daily_patient_count"].mean()
        months  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        fig3 = go.Figure(go.Scatter(
            x=months, y=[mon_avg.get(i, avg_inf) for i in range(1,13)],
            mode="lines+markers", line=dict(color="#3fb950", width=2),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.08)"))
        fig3.update_layout(**PL, height=260, title_text="Monthly Seasonal Trend")
        st.plotly_chart(fig3, use_container_width=True)

    # ── 4. Heatmap day_of_week × month ────────────────────────────────────
    st.markdown("**Inflow Heatmap: Day of Week × Month**")
    pivot = daily.pivot_table(
        index="day_of_week", columns="month",
        values="daily_patient_count", aggfunc="mean").fillna(avg_inf)
    fig4 = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[str(m) for m in pivot.columns],
        y=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][:len(pivot.index)],
        colorscale="Blues"))
    fig4.update_layout(**PL, height=250)
    st.plotly_chart(fig4, use_container_width=True)

    # ── Next 7-day table ──────────────────────────────────────────────────
    st.markdown("**📅 Next 7-Day Forecast Table**")
    tbl = fcast.head(7).copy()
    tbl["date"] = tbl["date"].dt.strftime("%a %d %b")
    tbl["Confidence Interval"] = tbl.apply(
        lambda r: f"{r['ci_lower']:.0f} – {r['ci_upper']:.0f}", axis=1)
    tbl = tbl[["date","predicted_inflow","trend","Confidence Interval"]]
    tbl.columns = ["Date","Predicted Inflow","Trend","95% CI"]
    st.dataframe(tbl, use_container_width=True, hide_index=True)
