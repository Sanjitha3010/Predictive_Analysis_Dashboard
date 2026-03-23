"""Page 6 — Decision Support (AI Assistant)"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import generate_daily_briefing, generate_recommendations, generate_high_risk_table

def render(df, daily, PL):
    st.subheader("🤖 Decision Support — AI Assistant")

    avg_inf = daily["daily_patient_count"].mean() if len(daily) else 130
    pred_inf = avg_inf * 1.12
    icu_cap  = 20
    icu_beds = 17
    icu_pct  = icu_beds / icu_cap * 100
    high_risk_n = 31
    low_risk_n  = 47

    left, right = st.columns([1, 1.5])

    with left:
        st.markdown("**📋 Daily Hospital Briefing**")
        briefing = generate_daily_briefing(pred_inf, avg_inf, icu_beds, icu_cap, high_risk_n)
        st.markdown(
            f'<div class="rec-card" style="border-left:4px solid #58a6ff;">{briefing}</div>',
            unsafe_allow_html=True)

        st.markdown("<br>**📊 Risk Summary Gauge**", unsafe_allow_html=True)
        readm_pct = df["readmitted"].eq("<30").mean()*100 if "readmitted" in df.columns else 11.2
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=readm_pct,
            title={"text":"Readmission Risk %","font":{"color":"#e6edf3"}},
            gauge={"axis":{"range":[0,30]},
                   "bar":{"color":"#f85149"},
                   "steps":[{"range":[0,10],"color":"#0a1a0d"},
                             {"range":[10,20],"color":"#1a150a"},
                             {"range":[20,30],"color":"#1a0f0e"}],
                   "threshold":{"line":{"color":"white","width":3},"value":20}}))
        fig.update_layout(**PL, height=220)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("**🎯 Action Recommendation Cards**")
        recs = generate_recommendations(icu_pct, high_risk_n, low_risk_n, pred_inf, avg_inf)

        urgency_colors = {"high":"#f85149","medium":"#e3b341","low":"#3fb950"}
        for r in recs:
            col = urgency_colors.get(r["urgency"],"#58a6ff")
            body = "".join([f"<li>{a}</li>" for a in r["actions"]])
            done_key = f"done_{r['category']}"
            exp = st.expander(f"{r['category']}  •  urgency: {r['urgency'].upper()}")
            with exp:
                st.markdown(
                    f'<div style="border-left:3px solid {col};padding:8px;">'
                    f'<ul style="margin:0">{body}</ul></div>',
                    unsafe_allow_html=True)
                if st.button("✅ Mark as Done", key=done_key):
                    st.success("Marked complete")

    st.markdown("---")
    # High-risk patient table
    st.markdown("**🚨 High-Risk Patient List**")
    risk_tbl = generate_high_risk_table(high_risk_n)
    st.dataframe(
        risk_tbl.style.background_gradient(subset=["Risk Score"],
                                            cmap="RdYlGn_r"),
        use_container_width=True, hide_index=True)

    csv_bytes = risk_tbl.to_csv(index=False).encode()
    st.download_button("⬇️ Export High-Risk List as CSV",
                       data=csv_bytes, file_name="high_risk_patients.csv",
                       mime="text/csv")
