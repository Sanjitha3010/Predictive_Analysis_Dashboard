"""Page 1 — Command Center (Home)"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from utils import generate_alerts, get_department_bed_status, get_staffing_table

def render(df, daily, PL):
    st.subheader("🏥 Command Center")

    # ── KPI values ─────────────────────────────────────────────────────────
    total_pts    = len(df)
    avg_inflow   = daily["daily_patient_count"].mean() if len(daily) else 130
    pred_inflow  = round(avg_inflow * np.random.uniform(0.95, 1.15), 1)
    icu_pct      = round(np.random.uniform(68, 92), 1)
    readm_risk   = round(df["readmitted"].eq("<30").mean() * 100 if "readmitted" in df.columns else 12.3, 1)
    staff_needed = int(pred_inflow * 0.35)
    alerts       = generate_alerts(icu_pct, readm_risk, pred_inflow, avg_inflow, 78)
    active_alerts = len([a for a in alerts if a["severity"] in ("CRITICAL","WARNING")])

    risk_label = "🟢 Low" if readm_risk < 10 else ("🟡 Medium" if readm_risk < 18 else "🔴 High")
    icu_color_cls = "kpi-green" if icu_pct < 60 else ("kpi-amber" if icu_pct < 80 else "kpi-red")

    # ── 6 KPI cards ────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    def kpi(col, label, value, css="kpi-blue", delta=None):
        delta_html = f'<p style="color:#8b949e;font-size:0.7rem;margin:0">{delta}</p>' if delta else ""
        col.markdown(
            f'<div class="metric-card">'
            f'<p style="color:#8b949e;margin:0;font-size:0.75rem">{label}</p>'
            f'<p class="{css}" style="margin:4px 0">{value}</p>'
            f'{delta_html}</div>',
            unsafe_allow_html=True)

    kpi(c1, "Total Patients",         f"{total_pts:,}")
    kpi(c2, "Predicted Inflow Today", f"{pred_inflow:.0f}", "kpi-blue", f"avg {avg_inflow:.0f}/day")
    kpi(c3, "ICU Beds Required",      f"{icu_pct:.0f}%", icu_color_cls, "of total capacity")
    kpi(c4, "Readmission Risk Level", risk_label, "kpi-amber", f"{readm_risk}% rate")
    kpi(c5, "Staff Units Needed",     str(staff_needed), "kpi-blue")
    kpi(c6, "Active Alerts",          f"🔔 {active_alerts}", "kpi-red" if active_alerts>2 else "kpi-amber")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 3 Panels ───────────────────────────────────────────────────────────
    p1, p2, p3 = st.columns([1.2, 1.2, 1])

    with p1:
        st.markdown("**🛏️ 7-Day Bed Occupancy Forecast**")
        days = pd.date_range(pd.Timestamp.today(), periods=7)
        vals = [pred_inflow + np.random.uniform(-10,15) for _ in range(7)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=days, y=vals, mode='lines+markers',
            line=dict(color='#58a6ff', width=2),
            fill='tozeroy', fillcolor='rgba(88,166,255,0.08)',
            name='Inflow Forecast'))
        fig.update_layout(**PL, height=220, title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with p2:
        st.markdown("**👨‍⚕️ Staff Load Heatmap (7-Day)**")
        depts = ["Cardiology","ICU","Emergency","General","Oncology","Pediatrics","Ortho"]
        days_short = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        z = np.random.uniform(60, 120, (len(depts), 7)).tolist()
        fig2 = go.Figure(go.Heatmap(
            z=z, x=days_short, y=depts,
            colorscale=[[0,"#3fb950"],[0.6,"#e3b341"],[1,"#f85149"]],
            zmin=60, zmax=120,
            text=[[f"{int(v)}%" for v in row] for row in z],
            texttemplate="%{text}",
            textfont={"size": 10},
            showscale=True))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e6edf3'),
            height=220,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(gridcolor='#30363d'),
            yaxis=dict(gridcolor='#30363d'),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with p3:
        st.markdown("**⚠️ Live Alert Feed**")
        for a in alerts[:4]:
            cls = "alert-critical" if a["severity"]=="CRITICAL" else (
                  "alert-warning"  if a["severity"]=="WARNING"  else "alert-info")
            st.markdown(
                f'<div class="{cls}"><b>{a["severity"]}</b><br>'
                f'<small>{a["message"][:80]}…</small></div>',
                unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Bottom row ─────────────────────────────────────────────────────────
    b1, b2 = st.columns(2)
    with b1:
        risk_counts = {"Low": int(total_pts*0.55), "Medium": int(total_pts*0.31), "High": int(total_pts*0.14)}
        fig3 = go.Figure(go.Pie(
            labels=list(risk_counts.keys()), values=list(risk_counts.values()),
            hole=0.55,
            marker_colors=["#3fb950","#e3b341","#f85149"]))
        fig3.update_layout(**PL, title_text="Risk Distribution", height=280)
        st.plotly_chart(fig3, use_container_width=True)

    with b2:
        adm_labels = ["Emergency","Urgent","Elective","Newborn","Trauma"]
        adm_vals   = [38, 25, 22, 10, 5]
        fig4 = go.Figure(go.Pie(
            labels=adm_labels, values=adm_vals, hole=0.45,
            marker_colors=["#f85149","#e3b341","#58a6ff","#3fb950","#bc8cff"]))
        fig4.update_layout(**PL, title_text="Admission Type Breakdown", height=280)
        st.plotly_chart(fig4, use_container_width=True)
