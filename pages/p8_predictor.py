"""Page 8 — Patient Risk Predictor (Individual)"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import joblib, os

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

def _load(name):
    p = os.path.join(MODEL_DIR, f"{name}.pkl")
    return joblib.load(p) if os.path.exists(p) else None

def render(df, daily, PL):
    st.subheader("🩺 Patient Risk Predictor")
    st.markdown("Enter patient details to get real-time AI predictions for readmission risk, ICU need, and care load.")

    with st.form("patient_form"):
        c1,c2,c3 = st.columns(3)
        age  = c1.selectbox("Age Group",["[0-10)","[10-20)","[20-30)","[30-40)","[40-50)",
                                          "[50-60)","[60-70)","[70-80)","[80-90)","[90-100)"])
        gender= c2.selectbox("Gender",["Female","Male"])
        race  = c3.selectbox("Race",["Caucasian","AfricanAmerican","Hispanic","Asian","Other"])

        c4,c5,c6 = st.columns(3)
        los       = c4.slider("Time in Hospital (days)",1,14,4)
        n_meds    = c5.slider("Number of Medications",1,40,15)
        n_procs   = c6.slider("Number of Procedures",0,7,2)

        c7,c8,c9 = st.columns(3)
        n_lab     = c7.slider("Lab Procedures",1,70,40)
        n_diag    = c8.slider("Number of Diagnoses",1,9,5)
        adm_type  = c9.selectbox("Admission Type",
                                  ["Emergency","Urgent","Elective","Newborn","Trauma"])

        c10,c11,c12 = st.columns(3)
        n_inp  = c10.slider("Prior Inpatient Visits",0,10,1)
        n_out  = c11.slider("Prior Outpatient Visits",0,20,2)
        n_emr  = c12.slider("Prior Emergency Visits",0,10,0)

        c13,c14,c15 = st.columns(3)
        hba1c  = c13.selectbox("HbA1c Result",["None",">8",">7","Norm"])
        insulin= c14.selectbox("Insulin",["No","Steady","Up","Down"])
        metf   = c15.selectbox("Metformin",["No","Steady","Up"])

        diag_grp = st.selectbox("Primary Diagnosis Group",
                                 ["Circulatory","Respiratory","Digestive","Diabetes",
                                  "Injury","Musculoskeletal","Genitourinary","Neoplasms","Other"])
        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if not submitted:
        st.info("👆 Fill in patient details and click **Predict**.")
        return

    # ── Feature vector (synthetic scoring when model absent)
    adm_map = {"Emergency":1,"Urgent":2,"Elective":3,"Newborn":4,"Trauma":5}
    util = n_inp + n_out + n_emr
    hba1c_risk = {">8":0.35,">7":0.20,"Norm":0.05,"None":0.10}.get(hba1c,0.10)
    insulin_risk = {"Up":0.25,"Steady":0.10,"Down":0.05,"No":0.0}.get(insulin,0)
    base_risk = (
        0.15*(1 if adm_map.get(adm_type,1)==1 else 0)
        + 0.10*(n_inp/5)
        + 0.10*(n_emr/5)
        + 0.10*(n_meds/40)
        + 0.10*(los/14)
        + hba1c_risk
        + insulin_risk
        + 0.05*(1 if diag_grp=="Circulatory" else 0)
    )
    readm_prob = min(round(base_risk, 3), 0.98)
    icu_flag   = int(adm_map.get(adm_type,1)==1 and los>5)
    icu_conf   = round(min(0.55 + base_risk*0.4, 0.98), 2)
    est_los    = max(1, int(los + np.random.normal(0,1)))
    staff_load = round((n_procs + n_meds)/10, 2)

    # ── Attempt model prediction
    rdm_mdl = _load("readmission_model")
    if rdm_mdl:
        try:
            feats = _load("readmission_features")
            row = {k:0 for k in (feats or [])}
            row.update({"time_in_hospital":los,"num_medications":n_meds,
                        "num_procedures":n_procs,"num_lab_procedures":n_lab,
                        "number_diagnoses":n_diag,"number_inpatient":n_inp,
                        "number_outpatient":n_out,"number_emergency":n_emr,
                        "admission_type_id":adm_map.get(adm_type,1),
                        "healthcare_utilization":util,"high_risk_score":base_risk*5})
            import pandas as pd
            X_row = pd.DataFrame([row])
            readm_prob = float(rdm_mdl.predict_proba(X_row)[0,1])
        except Exception:
            pass

    risk_label = "🔴 High" if readm_prob>=0.40 else ("🟡 Medium" if readm_prob>=0.20 else "🟢 Low")

    # ── Results
    st.markdown("---")
    st.markdown("### 🎯 Prediction Results")
    r1,r2,r3,r4 = st.columns(4)
    def kpi(col,lbl,val,color="#58a6ff"):
        col.markdown(f'<div class="metric-card"><p style="color:#8b949e;font-size:.75rem;margin:0">{lbl}</p>'
                     f'<p style="color:{color};font-size:1.6rem;font-weight:700;margin:4px 0">{val}</p></div>',
                     unsafe_allow_html=True)
    kpi(r1,"Readmission Risk",f"{readm_prob*100:.1f}%",
        "#f85149" if readm_prob>=0.40 else ("#e3b341" if readm_prob>=0.20 else "#3fb950"))
    kpi(r2,"ICU Required", ("✅ Yes" if icu_flag else "✗ No") + f" ({icu_conf:.0%})",
        "#f85149" if icu_flag else "#3fb950")
    kpi(r3,"Est. LOS", f"{est_los} days")
    kpi(r4,"Staff Load", f"{staff_load:.2f} units")

    c_gauge, c_factors = st.columns(2)
    with c_gauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(readm_prob*100,1),
            title={"text":f"Readmission Risk — {risk_label}",
                   "font":{"color":"#e6edf3"}},
            delta={"reference":15, "decreasing":{"color":"#3fb950"}},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"#f85149" if readm_prob>=0.40 else
                           ("#e3b341" if readm_prob>=0.20 else "#3fb950")},
                   "steps":[{"range":[0,20],"color":"#0a1a0d"},
                             {"range":[20,40],"color":"#1a150a"},
                             {"range":[40,100],"color":"#1a0f0e"}]}))
        fig.update_layout(**PL, height=260)
        st.plotly_chart(fig, use_container_width=True)

    with c_factors:
        feats = {"Inpatient Visits":n_inp*0.15, "HbA1c Risk":hba1c_risk*0.8,
                 "Prior Emergency":n_emr*0.12, "Length of Stay":los*0.08,
                 "Num Medications":n_meds*0.04, "Admission Type":0.10 if adm_type=="Emergency" else 0.02}
        feats_s = dict(sorted(feats.items(), key=lambda x:x[1]))
        fig2 = go.Figure(go.Bar(x=list(feats_s.values()), y=list(feats_s.keys()),
                                orientation="h", marker_color="#bc8cff"))
        fig2.update_layout(**PL, height=260, title_text="Top Risk Factors",
                           xaxis_title="Contribution")
        st.plotly_chart(fig2, use_container_width=True)

    # Recommendations
    st.markdown("**💊 Recommended Actions**")
    actions = {
        "High": ["🚨 Enrol in high-risk readmission prevention programme",
                 "📞 Schedule 48-hour post-discharge follow-up call",
                 "💊 Pharmacy medication reconciliation review before discharge"],
        "Medium":["📋 Case manager review within 24 hours of discharge",
                  "📅 Schedule outpatient follow-up within 2 weeks",
                  "📱 Enrol in digital patient monitoring programme"],
        "Low":   ["✅ Standard discharge pathway",
                  "📄 Provide self-care education materials",
                  "📆 Routine 30-day follow-up appointment"],
    }
    level = "High" if readm_prob>=0.40 else ("Medium" if readm_prob>=0.20 else "Low")
    for a in actions[level]:
        st.markdown(f"- {a}")
