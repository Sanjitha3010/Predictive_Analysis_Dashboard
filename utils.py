"""
utils.py — Hospital Resource Intelligence System
Helper functions for alert generation, decision support rules,
simulation engine calculations, and model utilities.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import joblib
import os

# ─────────────────────────────────────────────
# CONFIGURATION & THRESHOLDS
# ─────────────────────────────────────────────

THRESHOLDS = {
    "icu_critical": 90,        # % capacity
    "icu_warning": 75,
    "readmission_high": 0.65,
    "readmission_medium": 0.40,
    "staff_shortage": 85,      # % utilization
    "inflow_spike": 1.20,      # 20% above average
    "inflow_surge": 1.40,      # 40% above average
}

DEPARTMENTS = ["Cardiology", "Orthopedics", "Neurology", "Oncology",
               "General Medicine", "Emergency", "Pediatrics", "ICU"]

BASE_CAPACITY = {
    "Cardiology": 45,
    "Orthopedics": 30,
    "Neurology": 35,
    "Oncology": 25,
    "General Medicine": 60,
    "Emergency": 40,
    "Pediatrics": 30,
    "ICU": 20,
}

BASE_STAFF = {
    "Cardiology": 18,
    "Orthopedics": 12,
    "Neurology": 14,
    "Oncology": 10,
    "General Medicine": 22,
    "Emergency": 16,
    "Pediatrics": 12,
    "ICU": 20,
}

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def load_model(name: str):
    """Load a saved model by filename stem."""
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


def get_all_models():
    """Return dict of all available models."""
    names = ["readmission_model", "inflow_model", "icu_demand_model", "staffing_model"]
    return {n: load_model(n) for n in names}


# ─────────────────────────────────────────────
# FEATURE ENGINEERING HELPERS
# ─────────────────────────────────────────────

ICD_GROUPS = {
    "Circulatory": list(range(390, 460)) + [785],
    "Respiratory": list(range(460, 520)) + [786],
    "Digestive": list(range(520, 580)) + [787],
    "Diabetes": list(range(250, 251)),
    "Injury": list(range(800, 1000)),
    "Musculoskeletal": list(range(710, 740)),
    "Genitourinary": list(range(580, 630)) + [788],
    "Neoplasms": list(range(140, 240)),
}


def map_diag_to_group(code):
    """Map an ICD-9 diagnosis code to a disease group."""
    try:
        code_str = str(code).strip()
        if code_str.startswith('V') or code_str.startswith('E'):
            return "Other"
        num = float(code_str)
        icd = int(num)
        for group, ranges in ICD_GROUPS.items():
            if icd in ranges:
                return group
        return "Other"
    except (ValueError, TypeError):
        return "Other"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering to raw / cleaned dataframe."""
    df = df.copy()

    # Healthcare utilization
    df["healthcare_utilization"] = (
        df.get("number_outpatient", 0)
        + df.get("number_inpatient", 0)
        + df.get("number_emergency", 0)
    )

    # Diabetes medication count
    drug_cols = [
        "metformin", "repaglinide", "nateglinide", "chlorpropamide",
        "glimepiride", "acetohexamide", "glipizide", "glyburide",
        "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
        "miglitol", "troglitazone", "tolazamide", "examide",
        "citoglipton", "insulin", "glyburide-metformin",
        "glipizide-metformin", "glimepiride-pioglitazone",
        "metformin-rosiglitazone", "metformin-pioglitazone",
    ]
    present = [c for c in drug_cols if c in df.columns]
    df["num_diabetes_meds"] = df[present].apply(
        lambda row: sum(1 for v in row if v != "No"), axis=1
    )

    # Diagnosis group
    if "diag_1" in df.columns:
        df["diag_group"] = df["diag_1"].apply(map_diag_to_group)

    # LOS category
    if "time_in_hospital" in df.columns:
        df["los_category"] = pd.cut(
            df["time_in_hospital"],
            bins=[0, 3, 6, 100],
            labels=["Short", "Medium", "Long"],
        )

    # Visit frequency
    df["visit_frequency"] = (
        df.get("number_inpatient", 0)
        + df.get("number_outpatient", 0)
        + df.get("number_emergency", 0)
    )

    # High risk score (weighted)
    df["high_risk_score"] = (
        0.3 * df.get("number_inpatient", 0)
        + 0.2 * df.get("number_emergency", 0)
        + 0.2 * df.get("num_diabetes_meds", 0)
        + 0.15 * df.get("num_medications", 0)
        + 0.15 * df.get("time_in_hospital", 0)
    )

    # ICU flag
    if "admission_type_id" in df.columns and "time_in_hospital" in df.columns:
        df["icu_flag"] = (
            (df["admission_type_id"] == 1) & (df["time_in_hospital"] > 5)
        ).astype(int)

    # Staff units needed
    df["staff_units_needed"] = (
        df.get("num_procedures", 0) + df.get("num_medications", 0)
    ) / 10.0

    return df


def assign_simulated_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Assign synthetic dates spanning 2000-2008 for time-series features."""
    df = df.copy()
    start = pd.Timestamp("2000-01-01")
    end = pd.Timestamp("2008-12-31")
    n = len(df)
    total_days = (end - start).days
    day_offsets = np.linspace(0, total_days, n, dtype=int)
    df["simulated_date"] = pd.to_datetime(
        [start + timedelta(days=int(d)) for d in day_offsets]
    )
    df["day_of_week"] = df["simulated_date"].dt.dayofweek
    df["month"] = df["simulated_date"].dt.month
    df["season"] = df["month"].map(
        {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
         6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    )  # 0=Winter,1=Spring,2=Summer,3=Fall
    return df


def compute_daily_inflow(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate patient counts by simulated_date."""
    if "simulated_date" not in df.columns:
        df = assign_simulated_dates(df)
    daily = (
        df.groupby("simulated_date")
        .size()
        .reset_index(name="daily_patient_count")
    )
    daily["day_of_week"] = daily["simulated_date"].dt.dayofweek
    daily["month"] = daily["simulated_date"].dt.month
    daily["season"] = daily["month"].map(
        {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
         6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    )
    daily["rolling_7day_avg"] = (
        daily["daily_patient_count"].rolling(7, min_periods=1).mean()
    )
    daily["rolling_30day_avg"] = (
        daily["daily_patient_count"].rolling(30, min_periods=1).mean()
    )
    return daily


# ─────────────────────────────────────────────
# ALERT GENERATION
# ─────────────────────────────────────────────

def generate_alerts(
    icu_pct: float,
    readmission_risk_pct: float,
    predicted_inflow: float,
    avg_inflow: float,
    staff_utilization: float,
    low_risk_count: int = 47,
    thresholds: dict = None,
) -> list[dict]:
    """
    Generate rule-based alert list.
    Returns list of alert dicts with keys:
      id, severity, message, recommended_action, timestamp
    """
    if thresholds is None:
        thresholds = THRESHOLDS

    alerts = []
    now = datetime.now()

    def _alert(sev, msg, action):
        alerts.append({
            "id": len(alerts) + 1,
            "severity": sev,
            "message": msg,
            "recommended_action": action,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "acknowledged": False,
        })

    # ICU
    if icu_pct >= thresholds["icu_critical"]:
        _alert(
            "CRITICAL",
            f"🔴 ICU capacity will exceed {thresholds['icu_critical']}% in the next 24 hours (current: {icu_pct:.0f}%)",
            "Activate overflow protocol. Pre-authorise overtime for ICU staff. Prepare overflow beds.",
        )
    elif icu_pct >= thresholds["icu_warning"]:
        _alert(
            "WARNING",
            f"🟡 ICU occupancy at {icu_pct:.0f}% — approaching capacity threshold",
            "Review discharge eligibility. Alert ICU charge nurse. Monitor hourly.",
        )
    else:
        _alert(
            "INFO",
            f"🟢 ICU occupancy stable at {icu_pct:.0f}% — within normal range for next 7 days",
            "No immediate action required. Continue routine monitoring.",
        )

    # Readmission
    if readmission_risk_pct >= 35:
        _alert(
            "CRITICAL",
            f"🔴 Readmission spike detected — high-risk patients up {readmission_risk_pct:.0f}% this week",
            "Deploy care coordination team. Schedule proactive follow-up calls for high-risk patients.",
        )

    # Inflow
    inflow_ratio = predicted_inflow / max(avg_inflow, 1)
    if inflow_ratio >= thresholds["inflow_surge"]:
        _alert(
            "CRITICAL",
            f"🔴 Patient inflow surge: {predicted_inflow:.0f} patients predicted ({(inflow_ratio-1)*100:.0f}% above average)",
            "Activate surge protocol. Open overflow areas. Call in additional staff.",
        )
    elif inflow_ratio >= thresholds["inflow_spike"]:
        _alert(
            "WARNING",
            f"🟡 Patient inflow forecast {(inflow_ratio-1)*100:.0f}% above average next period",
            "Prepare additional triage stations. Alert department heads.",
        )

    # Staff
    if staff_utilization >= thresholds["staff_shortage"]:
        _alert(
            "WARNING",
            f"🟡 Staff shortage predicted in Cardiology — Tuesday, Thursday ({staff_utilization:.0f}% utilization)",
            "Approve overtime for 3 nurses. Reallocate 1 FTE from Orthopedics.",
        )

    # Positive info
    if low_risk_count > 0:
        _alert(
            "INFO",
            f"🟢 Low-risk patient backlog eligible for early discharge (n={low_risk_count})",
            "Review discharge summaries and initiate early discharge for eligible patients.",
        )

    return alerts


def get_alert_history(n: int = 30) -> pd.DataFrame:
    """Generate synthetic historical alert log."""
    np.random.seed(42)
    severities = np.random.choice(
        ["CRITICAL", "WARNING", "INFO"], size=n, p=[0.2, 0.4, 0.4]
    )
    messages = {
        "CRITICAL": [
            "ICU capacity exceeded 90% threshold",
            "Readmission spike detected — 35% increase",
            "Code Blue — mass casualty protocol activated",
        ],
        "WARNING": [
            "Staff shortage predicted in Cardiology",
            "Patient inflow 22% above forecast",
            "Medication stockout risk for insulin",
        ],
        "INFO": [
            "Low-risk discharge candidates identified",
            "ICU occupancy stable",
            "Routine maintenance scheduled for MRI",
        ],
    }

    rows = []
    for i, sev in enumerate(severities):
        msg = np.random.choice(messages[sev])
        ts = datetime.now() - timedelta(hours=i * 3)
        rows.append({
            "ID": i + 1,
            "Severity": sev,
            "Message": msg,
            "Timestamp": ts.strftime("%Y-%m-%d %H:%M"),
            "Status": np.random.choice(["Active", "Acknowledged", "Resolved"],
                                        p=[0.3, 0.4, 0.3]),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# DECISION SUPPORT ENGINE
# ─────────────────────────────────────────────

def generate_daily_briefing(
    predicted_inflow: float,
    avg_inflow: float,
    icu_beds_required: int,
    icu_capacity: int,
    high_risk_count: int,
    extra_staff: int = 2,
) -> str:
    """Generate the AI daily briefing text."""
    inflow_pct = ((predicted_inflow - avg_inflow) / max(avg_inflow, 1)) * 100
    icu_pct = (icu_beds_required / icu_capacity) * 100
    sign = "+" if inflow_pct >= 0 else ""
    return (
        f"📋 **Today's Hospital Briefing:**\n\n"
        f"• Predicted inflow: **{int(predicted_inflow)} patients** "
        f"({sign}{inflow_pct:.0f}% vs last week)\n"
        f"• ICU demand: **{icu_beds_required} beds required** ({icu_pct:.0f}% capacity)\n"
        f"• High readmission risk patients: **{high_risk_count}**\n"
        f"• Staff recommendation: Increase cardiology shift by **{extra_staff}**"
    )


def generate_recommendations(
    icu_pct: float,
    high_risk_count: int,
    low_risk_discharge: int,
    predicted_inflow: float,
    avg_inflow: float,
) -> list[dict]:
    """Generate actionable recommendation cards."""
    recs = []

    # Bed management
    bed_urgency = "high" if icu_pct >= 85 else "medium" if icu_pct >= 70 else "low"
    recs.append({
        "category": "🛏️ Bed Management",
        "urgency": bed_urgency,
        "actions": [
            f"Discharge {low_risk_discharge} low-risk patients early to free capacity before Tuesday surge",
            f"Prepare 2 overflow beds in Ward C by Monday" if icu_pct > 80 else "Monitor bed utilization closely",
            "Reserve 4 additional ventilators for ICU — inflow spike expected" if icu_pct > 85 else "Ventilator supply adequate",
        ],
    })

    # Staffing
    inflow_ratio = predicted_inflow / max(avg_inflow, 1)
    staff_urgency = "high" if inflow_ratio > 1.3 else "medium"
    recs.append({
        "category": "👨‍⚕️ Staffing",
        "urgency": staff_urgency,
        "actions": [
            "Increase cardiology staff by 2 on Tuesday and Thursday (predicted peak days)",
            "Reallocate 1 orthopaedic nurse to ICU on Wednesday night shift",
            "Approve overtime for 3 nurses if inflow exceeds forecast by 15%",
        ],
    })

    # Patient care
    care_urgency = "high" if high_risk_count > 30 else "medium"
    recs.append({
        "category": "⚕️ Patient Care",
        "urgency": care_urgency,
        "actions": [
            f"Flag {high_risk_count} high-risk patients for proactive intervention (list downloadable)",
            "Schedule follow-up calls for 47 patients discharged in last 72 hours",
            "Initiate post-discharge monitoring program for high-risk diabetics",
        ],
    })

    # Resource allocation
    recs.append({
        "category": "🏥 Resource Allocation",
        "urgency": "medium",
        "actions": [
            "Ensure pharmacy stocked for anticipated surge in diabetes medications",
            "Confirm lab capacity for additional glucose monitoring over peak period",
            "Schedule equipment maintenance during projected low-traffic periods",
        ],
    })

    return recs


def generate_high_risk_table(n: int = 31) -> pd.DataFrame:
    """Synthetic high-risk patient table for Decision Support page."""
    np.random.seed(99)
    ages = np.random.choice(
        ["[50-60)", "[60-70)", "[70-80)", "[80-90)"], n
    )
    diags = np.random.choice(
        ["Circulatory", "Diabetes", "Respiratory", "Neoplasms", "Other"], n
    )
    scores = np.round(np.random.uniform(0.60, 0.98, n), 2)
    actions = np.random.choice(
        [
            "Schedule follow-up within 48h",
            "Enrol in diabetes care programme",
            "Cardiology referral",
            "Pharmacy medication review",
            "Social work assessment",
        ],
        n,
    )
    statuses = np.random.choice(
        ["Action Required", "In Progress", "Escalated"], n, p=[0.5, 0.35, 0.15]
    )
    return pd.DataFrame({
        "Patient ID": [f"PT-{1000+i}" for i in range(n)],
        "Risk Score": scores,
        "Age Group": ages,
        "Diagnosis": diags,
        "Recommended Action": actions,
        "Status": statuses,
    })


# ─────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────

def run_simulation(
    base_inflow: float,
    base_icu_pct: float,
    base_staff: int,
    base_readmission_risk: float,
    base_icu_capacity: int,
    inflow_change_pct: float = 0,
    staff_availability_pct: float = 100,
    icu_capacity_change: int = 0,
    epidemic_surge: bool = False,
    season: str = "Summer",
) -> dict:
    """
    Run a what-if scenario simulation.
    Returns dict with scenario metrics.
    """
    # Season multipliers on inflow
    season_factors = {"Spring": 0.95, "Summer": 1.0, "Monsoon": 1.12, "Winter": 1.08}
    season_mult = season_factors.get(season, 1.0)

    # Compute projected inflow
    proj_inflow = base_inflow * (1 + inflow_change_pct / 100) * season_mult
    if epidemic_surge:
        proj_inflow *= 1.8

    # Projected ICU capacity
    proj_icu_capacity = base_icu_capacity + icu_capacity_change
    # ICU demand scales with inflow
    inflow_ratio = proj_inflow / max(base_inflow, 1)
    proj_icu_beds = int(base_icu_pct / 100 * base_icu_capacity * inflow_ratio)
    proj_icu_pct = (proj_icu_beds / max(proj_icu_capacity, 1)) * 100

    # Projected staff
    proj_staff = int(base_staff * inflow_ratio / (staff_availability_pct / 100))

    # Projected readmission risk
    risk_delta = (inflow_ratio - 1) * 0.1 + (0 if not epidemic_surge else 0.08)
    proj_risk = min(base_readmission_risk + risk_delta, 1.0)

    # Bed surplus / deficit
    beds_delta = proj_icu_capacity - proj_icu_beds

    return {
        "proj_inflow": proj_inflow,
        "proj_icu_pct": proj_icu_pct,
        "proj_staff": proj_staff,
        "proj_risk": proj_risk,
        "beds_delta": beds_delta,
        "proj_icu_beds": proj_icu_beds,
        "proj_icu_capacity": proj_icu_capacity,
    }


def build_scenario_comparison(
    base: dict, scenario: dict
) -> pd.DataFrame:
    """Build the scenario vs baseline comparison table."""
    metrics = [
        ("Daily Inflow", base["proj_inflow"], scenario["proj_inflow"], "patients"),
        ("ICU Occupancy", base["proj_icu_pct"], scenario["proj_icu_pct"], "%"),
        ("Staff Required", base["proj_staff"], scenario["proj_staff"], "units"),
        ("Readmission Risk", base["proj_risk"] * 100, scenario["proj_risk"] * 100, "%"),
    ]
    rows = []
    for name, b_val, s_val, unit in metrics:
        change = s_val - b_val
        pct_change = (change / max(abs(b_val), 0.001)) * 100
        sign = "+" if change >= 0 else ""
        rows.append({
            "Metric": name,
            "Baseline": f"{b_val:.1f}{unit}",
            "Scenario": f"{s_val:.1f}{unit}",
            "Change": f"{sign}{pct_change:.1f}%",
            "Delta": change,
        })
    return pd.DataFrame(rows)


def get_risk_narrative(scenario: dict, base: dict) -> str:
    """Auto-generate scenario risk narrative."""
    icu_delta = scenario["proj_icu_pct"] - base["proj_icu_pct"]
    inflow_delta = scenario["proj_inflow"] - base["proj_inflow"]
    extra_staff = max(0, scenario["proj_staff"] - base["proj_staff"])
    overflow_beds = max(0, -scenario["beds_delta"])

    if scenario["proj_icu_pct"] >= 90:
        level = "⚠️ CRITICAL"
        detail = (
            f"Under this scenario, ICU capacity approaches critical levels by Day 3. "
            f"Recommend pre-authorising overtime for {extra_staff} staff members "
            f"and activating overflow protocol for {overflow_beds + 5} additional beds."
        )
    elif scenario["proj_icu_pct"] >= 75:
        level = "🟡 WARNING"
        detail = (
            f"ICU occupancy rises to {scenario['proj_icu_pct']:.0f}% under this scenario. "
            f"Monitor closely and prepare {extra_staff} additional staff on standby."
        )
    else:
        level = "🟢 STABLE"
        detail = (
            f"This scenario remains within manageable bounds. "
            f"No immediate emergency action required — routine monitoring sufficient."
        )
    return f"**{level}** — {detail}"


# ─────────────────────────────────────────────
# INFLOW FORECAST HELPER
# ─────────────────────────────────────────────

def forecast_next_n_days(
    last_value: float,
    rolling_avg: float,
    n: int = 30,
    noise_std: float = 8.0,
) -> pd.DataFrame:
    """Simple forward simulation of patient inflow."""
    np.random.seed(7)
    today = pd.Timestamp.today().normalize()
    dates = [today + timedelta(days=i) for i in range(1, n + 1)]
    base = rolling_avg
    values = []
    lo = []
    hi = []
    for i, d in enumerate(dates):
        weekly_effect = [0, -5, 3, 5, 8, -3, -8][d.dayofweek]
        v = base + weekly_effect + np.random.normal(0, noise_std * 0.3)
        values.append(max(v, 0))
        lo.append(max(v - noise_std * (1 + i * 0.05), 0))
        hi.append(v + noise_std * (1 + i * 0.05))
    df = pd.DataFrame({
        "date": dates,
        "predicted_inflow": np.round(values, 1),
        "ci_lower": np.round(lo, 1),
        "ci_upper": np.round(hi, 1),
    })
    df["trend"] = df["predicted_inflow"].diff().apply(
        lambda x: "↑" if x > 0 else ("↓" if x < 0 else "→")
    ).fillna("→")
    return df


# ─────────────────────────────────────────────
# ICU & BED MANAGEMENT HELPERS
# ─────────────────────────────────────────────

def get_department_bed_status(
    base_icu_pct: float = 74.0,
) -> pd.DataFrame:
    """Generate department bed occupancy status table."""
    np.random.seed(13)
    rows = []
    for dept, cap in BASE_CAPACITY.items():
        occ = int(cap * np.random.uniform(0.55, 0.95))
        occ_pct = occ / cap * 100
        # Slightly higher tomorrow
        tomorrow_pct = min(occ_pct + np.random.uniform(-5, 12), 100)
        if tomorrow_pct < 70:
            status = "✅ Safe"
            action = "Routine monitoring"
        elif tomorrow_pct < 85:
            status = "🟡 Warning"
            action = "Review discharge candidates"
        else:
            status = "🔴 Critical"
            action = "Activate overflow protocol"
        rows.append({
            "Department": dept,
            "Capacity": cap,
            "Current Occupancy": occ,
            "Occupancy %": round(occ_pct, 1),
            "Predicted Tomorrow %": round(tomorrow_pct, 1),
            "Status": status,
            "Action Needed": action,
        })
    return pd.DataFrame(rows)


def get_staffing_table(base_inflow: float = 130) -> pd.DataFrame:
    """Generate department staffing requirement vs available table."""
    np.random.seed(22)
    rows = []
    for dept, avail in BASE_STAFF.items():
        required = int(avail * np.random.uniform(0.80, 1.25))
        utilization = required / avail * 100
        rows.append({
            "Department": dept,
            "Staff Available": avail,
            "Staff Required": required,
            "Utilization %": round(utilization, 1),
            "Surplus/Deficit": avail - required,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# KPI HELPERS
# ─────────────────────────────────────────────

def risk_label(prob: float) -> str:
    if prob >= THRESHOLDS["readmission_high"]:
        return "High"
    elif prob >= THRESHOLDS["readmission_medium"]:
        return "Medium"
    return "Low"


def icu_color(pct: float) -> str:
    if pct >= THRESHOLDS["icu_critical"]:
        return "#f85149"
    elif pct >= THRESHOLDS["icu_warning"]:
        return "#e3b341"
    return "#3fb950"


def format_pct_change(val: float, ref: float) -> str:
    pct = ((val - ref) / max(abs(ref), 0.001)) * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"
