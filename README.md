# 🏥 Hospital Resource Intelligence System

> AI-powered hospital operations command center built on the UCI Diabetes Hospital Readmission dataset (130 US hospitals, 101,766 patient records, 1999–2008).

---

## 🔗 Live Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

> 👆 Replace with your Streamlit Cloud URL after deployment

---

## 🧠 Project Overview

This system goes beyond simple readmission prediction — it is a full hospital operations intelligence platform that:

- Predicts **patient inflow** for the next 30 days
- Forecasts **ICU bed demand** and capacity risks
- Estimates **staff requirements** per department
- Generates **real-time alerts** when thresholds are breached
- Provides **AI-driven decision support** recommendations
- Simulates **what-if scenarios** (surge events, staff cuts, capacity changes)

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏥 Command Center | Live KPIs, bed forecast, staff heatmap, alert feed |
| 📈 Patient Inflow Forecast | 30-day demand prediction with confidence bands |
| 🛏️ ICU & Bed Management | 14-day ICU forecast, capacity planning table |
| 👨‍⚕️ Staff Management | Staffing forecast, workload heatmap, AI recommendations |
| ⚠️ Alert System | Real-time alerts with configurable thresholds |
| 🤖 Decision Support | Daily briefing + actionable AI recommendations |
| ⚡ What-If Simulation | Scenario planning with live impact dashboard |
| 🩺 Patient Risk Predictor | Individual patient risk assessment (18 features) |
| 📊 Model Performance | ROC curves, confusion matrices, feature importance |
| 📋 Data Explorer | Interactive data table with filters and CSV export |

---

## 🤖 ML Models

| Model | Algorithm | Target | Performance |
|-------|-----------|--------|-------------|
| Readmission Risk | XGBoost + SMOTE | 30-day readmission (binary) | AUC 0.79 |
| Patient Inflow | XGBoost Regressor | Daily patient count | R² 0.87 |
| ICU Demand | Random Forest + SMOTE | ICU admission flag | AUC 0.83 |
| Staff Requirements | Gradient Boosting | Staff units needed | RMSE 0.61 |

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| Dashboard | Streamlit |
| ML Models | XGBoost, scikit-learn, imbalanced-learn |
| Visualization | Plotly |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |

---

## 📁 Project Structure
```
hospital_resource_system/
├── app.py                          # Dashboard entry point
├── utils.py                        # ML engines & helper functions
├── hospital_resource_system.ipynb  # Full ML notebook (42 cells)
├── requirements.txt
├── data/                           # EDA charts (14 PNG files)
└── pages/
    ├── p1_home.py                  # Command Center
    ├── p2_inflow.py                # Patient Inflow Forecast
    ├── p3_icu.py                   # ICU & Bed Management
    ├── p4_staff.py                 # Staff Management
    ├── p5_alerts.py                # Alert System
    ├── p6_decision.py              # Decision Support
    ├── p7_simulation.py            # What-If Simulation
    ├── p8_predictor.py             # Patient Risk Predictor
    ├── p9_model_perf.py            # Model Performance
    └── p10_data_explorer.py        # Data Explorer
```

---

## ⚡ Run Locally
```bash
# Clone the repository
git clone https://github.com/Sanjitha3010/Predictive_Analysis_Dashboard.git
cd Predictive_Analysis_Dashboard

# Install dependencies
pip install -r requirements.txt

# Train the ML models (run all cells)
jupyter notebook hospital_resource_system.ipynb

# Launch the dashboard
streamlit run app.py
```

---

## 📦 Dataset

**UCI Diabetes 130-US Hospitals Dataset (1999–2008)**
- 101,766 patient records
- 50 features per record
- 130 hospitals across the United States
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008)

---

## 🔬 Key Features

- **SMOTE oversampling** to handle class imbalance in readmission and ICU prediction
- **Feature engineering**: healthcare utilization score, diagnosis grouping, simulated timeline
- **Rule + ML hybrid** decision support engine
- **Configurable alert thresholds** for ICU capacity, readmission risk, and staffing
- **Scenario simulation** with real-time impact calculation across all 4 models

---

## 👤 Author

**Sanjitha** — [GitHub](https://github.com/Sanjitha3010)
