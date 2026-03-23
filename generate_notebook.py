"""
generate_notebook.py
Generates hospital_resource_system.ipynb programmatically.
Run:  python generate_notebook.py
"""

import json, os

NB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hospital_resource_system.ipynb")

def cell(source, cell_type="code", outputs=None):
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": source,
    }

cells = []

# ── TITLE
cells.append(cell("# 🏥 Hospital Resource Prediction & Intelligence System\n\n"
                   "**Dataset:** UCI Diabetes 130-US Hospitals 1999-2008  \n"
                   "**Models:** Readmission Risk · Patient Inflow · ICU Demand · Staff Requirements",
                   "markdown"))

# ── 0. INSTALL & IMPORTS
cells.append(cell("""\
# Cell 0 – Imports & Setup
import warnings, os, sys, json
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.figsize'] = (12, 5)
import seaborn as sns
sns.set_style("darkgrid")

# Sklearn
from sklearn.model_selection import train_test_split, TimeSeriesSplit, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             classification_report, precision_recall_curve)
from xgboost import XGBClassifier, XGBRegressor
from imblearn.over_sampling import SMOTE
import joblib

DATA_DIR   = "data"
MODEL_DIR  = "models"
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
print("Setup complete.")
"""))

# ── 1. LOAD DATA
cells.append(cell('## Step 1 – Download & Load Dataset', "markdown"))
cells.append(cell("""\
import urllib.request, zipfile, io

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"
RAW_PATH = os.path.join(DATA_DIR, "diabetic_data.csv")

if not os.path.exists(RAW_PATH):
    print("Downloading dataset …")
    try:
        resp = urllib.request.urlopen(URL, timeout=60)
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
        for name in z.namelist():
            if name.endswith("diabetic_data.csv"):
                z.extract(name, DATA_DIR)
                extracted = os.path.join(DATA_DIR, name)
                if extracted != RAW_PATH:
                    os.rename(extracted, RAW_PATH)
                break
        print("Downloaded successfully.")
    except Exception as e:
        print(f"Download failed: {e}\\nPlease place diabetic_data.csv in {DATA_DIR}/")
else:
    print("Dataset already present.")

df_raw = pd.read_csv(RAW_PATH)
print(f"Shape: {df_raw.shape}")
df_raw.head(3)
"""))

# ── 2. PREPROCESSING
cells.append(cell('## Step 2 – Data Preprocessing', "markdown"))
cells.append(cell("""\
df = df_raw.copy()

# Drop high-missingness columns
df.drop(columns=['weight', 'payer_code', 'medical_specialty'], inplace=True, errors='ignore')

# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Remove death/hospice discharges
df = df[~df['discharge_disposition_id'].isin([11, 19, 20, 21])]

# Drop rows with nulls in key columns
key_cols = ['race', 'diag_1', 'diag_2', 'diag_3']
df.dropna(subset=key_cols, inplace=True)

# Target encoding: '<30' → 1, else → 0
df['readmitted_binary'] = (df['readmitted'] == '<30').astype(int)

# Convert numeric-ish columns
num_cols = ['time_in_hospital','num_lab_procedures','num_procedures',
            'num_medications','number_outpatient','number_emergency',
            'number_inpatient','number_diagnoses','admission_type_id',
            'discharge_disposition_id','admission_source_id']
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

df.reset_index(drop=True, inplace=True)
print(f"Clean shape: {df.shape}")
print(f"Readmission rate: {df['readmitted_binary'].mean():.3f}")
"""))

# ── 3. FEATURE ENGINEERING
cells.append(cell('## Step 3 – Feature Engineering', "markdown"))
cells.append(cell("""\
sys.path.insert(0, os.path.dirname(os.path.abspath('.')))
from utils import (engineer_features, assign_simulated_dates, compute_daily_inflow, map_diag_to_group)

df = engineer_features(df)
df = assign_simulated_dates(df)

print("New columns:", [c for c in df.columns if c not in df_raw.columns])
print(df[['healthcare_utilization','num_diabetes_meds','diag_group',
          'high_risk_score','los_category','visit_frequency',
          'icu_flag','staff_units_needed','day_of_week','season']].head(3))
"""))

# ── 4. EDA
cells.append(cell('## Step 4 – Exploratory Data Analysis', "markdown"))

cells.append(cell("""\
# 1. Readmission rate distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
counts = df['readmitted_binary'].value_counts()
axes[0].bar(['Not Readmitted (<30d)', 'Readmitted (≥30d or None)'],
            [counts.get(0,0), counts.get(1,0)],
            color=['#3fb950','#f85149'])
axes[0].set_title('Readmission Count Distribution')
axes[0].set_ylabel('Count')
axes[1].pie([counts.get(0,0), counts.get(1,0)],
            labels=['Not <30', '<30 Readmitted'],
            colors=['#3fb950','#f85149'], autopct='%1.1f%%', startangle=90)
axes[1].set_title('Readmission Proportion')
plt.tight_layout(); plt.savefig('data/eda_01_readmission_dist.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 2. Age group vs readmission rate
age_read = df.groupby('age')['readmitted_binary'].mean().reset_index()
age_read.columns = ['Age Group', 'Readmission Rate']
plt.figure(figsize=(10,4))
sns.barplot(x='Age Group', y='Readmission Rate', data=age_read, palette='RdYlGn_r')
plt.title('Age Group vs Readmission Rate'); plt.xticks(rotation=45)
plt.tight_layout(); plt.savefig('data/eda_02_age_readmission.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 3. Time in hospital distribution
plt.figure(figsize=(10,4))
df['time_in_hospital'].hist(bins=14, color='#58a6ff', edgecolor='black')
plt.title('Time in Hospital Distribution (days)')
plt.xlabel('Days'); plt.ylabel('Frequency')
plt.tight_layout(); plt.savefig('data/eda_03_los_dist.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 4. Diagnosis group vs readmission rate
dg_read = df.groupby('diag_group')['readmitted_binary'].mean().sort_values(ascending=False)
plt.figure(figsize=(10,4))
dg_read.plot(kind='bar', color='#e3b341')
plt.title('Diagnosis Group vs Readmission Rate')
plt.xlabel('Diagnosis Group'); plt.ylabel('Readmission Rate')
plt.xticks(rotation=45, ha='right')
plt.tight_layout(); plt.savefig('data/eda_04_diag_readmission.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 5. HbA1c result vs readmission rate
if 'A1Cresult' in df.columns:
    hba1c_read = df.groupby('A1Cresult')['readmitted_binary'].mean().sort_values(ascending=False)
    plt.figure(figsize=(8,4))
    hba1c_read.plot(kind='bar', color='#bc8cff')
    plt.title('HbA1c Result vs Readmission Rate')
    plt.xlabel('A1C Result'); plt.ylabel('Readmission Rate')
    plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig('data/eda_05_hba1c_readmission.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 6. Number of medications vs readmission (box plot)
plt.figure(figsize=(8,4))
df.boxplot(column='num_medications', by='readmitted_binary', patch_artist=True,
           boxprops=dict(facecolor='#58a6ff'), medianprops=dict(color='red'))
plt.title('Medications vs Readmission'); plt.suptitle('')
plt.xlabel('Readmitted (1=Yes)'); plt.ylabel('Num Medications')
plt.tight_layout(); plt.savefig('data/eda_06_meds_readmission.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 7. Healthcare utilization score distribution
plt.figure(figsize=(10,4))
df['healthcare_utilization'].hist(bins=30, color='#3fb950', edgecolor='black')
plt.title('Healthcare Utilization Score Distribution')
plt.xlabel('Utilization Score'); plt.ylabel('Frequency')
plt.tight_layout(); plt.savefig('data/eda_07_utilization_dist.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 8. Race and gender breakdown (stacked bar)
if 'race' in df.columns and 'gender' in df.columns:
    rg = df[df['gender'].isin(['Male','Female'])].groupby(['race','gender']).size().unstack(fill_value=0)
    rg.plot(kind='bar', stacked=True, figsize=(10,4), color=['#58a6ff','#f78166'])
    plt.title('Race & Gender Breakdown')
    plt.xlabel('Race'); plt.ylabel('Count'); plt.xticks(rotation=45, ha='right')
    plt.tight_layout(); plt.savefig('data/eda_08_race_gender.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 9. Correlation heatmap
num_feats = ['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
             'number_outpatient','number_emergency','number_inpatient','number_diagnoses',
             'healthcare_utilization','num_diabetes_meds','high_risk_score','readmitted_binary']
num_feats = [c for c in num_feats if c in df.columns]
corr = df[num_feats].corr()
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout(); plt.savefig('data/eda_09_corr_heatmap.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 10. Monthly patient inflow trend
daily = compute_daily_inflow(df)
monthly = daily.groupby('month')['daily_patient_count'].mean()
plt.figure(figsize=(10,4))
plt.plot(monthly.index, monthly.values, marker='o', color='#58a6ff', linewidth=2)
plt.fill_between(monthly.index, monthly.values, alpha=0.2, color='#58a6ff')
plt.title('Average Monthly Patient Inflow Trend')
plt.xlabel('Month'); plt.ylabel('Avg Daily Patients')
plt.xticks(range(1,13), ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
plt.tight_layout(); plt.savefig('data/eda_10_monthly_inflow.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 11. Weekly seasonality
dow_counts = daily.groupby('day_of_week')['daily_patient_count'].mean()
days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
plt.figure(figsize=(8,4))
plt.bar(days, dow_counts.values, color='#e3b341')
plt.title('Weekly Seasonality of Admissions')
plt.xlabel('Day of Week'); plt.ylabel('Avg Patients')
plt.tight_layout(); plt.savefig('data/eda_11_weekly_seasonality.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 12. ICU admission rate by diagnosis group
if 'icu_flag' in df.columns:
    icu_diag = df.groupby('diag_group')['icu_flag'].mean().sort_values(ascending=False)
    plt.figure(figsize=(10,4))
    icu_diag.plot(kind='bar', color='#f85149')
    plt.title('ICU Admission Rate by Diagnosis Group')
    plt.xlabel('Diagnosis Group'); plt.ylabel('ICU Admission Rate'); plt.xticks(rotation=45, ha='right')
    plt.tight_layout(); plt.savefig('data/eda_12_icu_diag.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 13. Staffing load distribution
if 'staff_units_needed' in df.columns:
    plt.figure(figsize=(10,4))
    df['staff_units_needed'].hist(bins=30, color='#bc8cff', edgecolor='black')
    plt.title('Staffing Load Distribution')
    plt.xlabel('Staff Units Needed'); plt.ylabel('Frequency')
    plt.tight_layout(); plt.savefig('data/eda_13_staffing_load.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# 14. Readmission risk score distribution
if 'high_risk_score' in df.columns:
    plt.figure(figsize=(10,4))
    df['high_risk_score'].hist(bins=40, color='#f78166', edgecolor='black')
    plt.axvline(df['high_risk_score'].mean(), color='yellow', linestyle='--', label='Mean')
    plt.title('Readmission Risk Score Distribution')
    plt.xlabel('Risk Score'); plt.ylabel('Frequency'); plt.legend()
    plt.tight_layout(); plt.savefig('data/eda_14_risk_dist.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

# ── 5. MODELS
cells.append(cell('## Step 5 – Predictive Models', "markdown"))

# MODEL 1
cells.append(cell('### Model 1: Readmission Risk Classifier', "markdown"))
cells.append(cell("""\
# Prepare features for readmission model
cat_cols = ['race','gender','age','diag_group']
drop_cols = ['readmitted','readmitted_binary','simulated_date','los_category',
             'diag_1','diag_2','diag_3','encounter_id','patient_nbr']

df_model = df.copy()
df_model = pd.get_dummies(df_model, columns=[c for c in cat_cols if c in df_model.columns], drop_first=True)

# Drop non-feature cols
drop_existing = [c for c in drop_cols if c in df_model.columns]
df_model.drop(columns=drop_existing, inplace=True)

# Drop remaining object columns
obj_cols = df_model.select_dtypes(include=['object','category']).columns.tolist()
df_model.drop(columns=obj_cols, inplace=True)
df_model.fillna(df_model.median(numeric_only=True), inplace=True)

X = df_model.drop(columns=['readmitted_binary'], errors='ignore')
y = df['readmitted_binary'].loc[df_model.index]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Class balance (train): {y_train.mean():.3f}")
"""))

cells.append(cell("""\
# SMOTE for class imbalance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)
print(f"After SMOTE: {X_res.shape}, class balance: {y_res.mean():.3f}")
"""))

cells.append(cell("""\
# Train 4 classifiers
models_clf = {
    'Logistic Regression': LogisticRegression(max_iter=500, class_weight='balanced', random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=200, scale_pos_weight=(y_res==0).sum()/(y_res==1).sum(),
                                         eval_metric='logloss', random_state=42, verbosity=0),
}

results_clf = {}
roc_data = {}

for name, clf in models_clf.items():
    clf.fit(X_res, y_res)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    results_clf[name] = {
        'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall':    round(recall_score(y_test, y_pred), 4),
        'F1':        round(f1_score(y_test, y_pred), 4),
        'AUC-ROC':   round(auc, 4),
    }
    roc_data[name] = (fpr, tpr, auc)
    print(f"{name}: AUC={auc:.4f}, F1={results_clf[name]['F1']:.4f}")

clf_df = pd.DataFrame(results_clf).T
print("\\n", clf_df)
"""))

cells.append(cell("""\
# ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#58a6ff','#3fb950','#e3b341','#f85149']
for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), colors):
    axes[0].plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=col, linewidth=2)
axes[0].plot([0,1],[0,1],'--', color='gray', alpha=0.5)
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('ROC Curves – All Classifiers'); axes[0].legend()

# XGBoost confusion matrix
best_clf = models_clf['XGBoost']
y_pred_best = best_clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_title('Confusion Matrix – XGBoost')
axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Actual')
plt.tight_layout(); plt.savefig('data/model1_roc_cm.png', dpi=80, bbox_inches='tight'); plt.show()
"""))

cells.append(cell("""\
# Feature importance – XGBoost
fi = pd.Series(best_clf.feature_importances_, index=X.columns).nlargest(15)
plt.figure(figsize=(10,5))
fi.sort_values().plot(kind='barh', color='#58a6ff')
plt.title('Top 15 Feature Importances – XGBoost Readmission Model')
plt.tight_layout(); plt.savefig('data/model1_feature_importance.png', dpi=80, bbox_inches='tight'); plt.show()
print("Top 15 features saved.")

# Save model
joblib.dump(best_clf, os.path.join(MODEL_DIR, 'readmission_model.pkl'))
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, 'readmission_features.pkl'))
print("readmission_model.pkl saved.")
"""))

# MODEL 2
cells.append(cell('### Model 2: Daily Patient Inflow Predictor', "markdown"))
cells.append(cell("""\
daily = compute_daily_inflow(df)
daily['rolling_7day_avg']  = daily['daily_patient_count'].rolling(7,  min_periods=1).mean()
daily['rolling_30day_avg'] = daily['daily_patient_count'].rolling(30, min_periods=1).mean()

feat_inflow = ['day_of_week','month','season','rolling_7day_avg','rolling_30day_avg']
X_inf = daily[feat_inflow].fillna(0)
y_inf = daily['daily_patient_count']

# Time-series split (last 20% as test)
split = int(len(daily) * 0.8)
X_tr, X_te = X_inf.iloc[:split], X_inf.iloc[split:]
y_tr, y_te = y_inf.iloc[:split], y_inf.iloc[split:]

from sklearn.linear_model import LinearRegression
lr_inf = LinearRegression().fit(X_tr, y_tr)
xgb_inf = XGBRegressor(n_estimators=200, random_state=42, verbosity=0).fit(X_tr, y_tr)

for name, mdl in [('Linear Regression', lr_inf), ('XGBoost', xgb_inf)]:
    yp = mdl.predict(X_te)
    print(f"{name}: MAE={mean_absolute_error(y_te,yp):.2f}, "
          f"RMSE={np.sqrt(mean_squared_error(y_te,yp)):.2f}, R²={r2_score(y_te,yp):.4f}")
"""))

cells.append(cell("""\
# Plot Actual vs Predicted
yp_xgb = xgb_inf.predict(X_te)
fig, ax = plt.subplots(figsize=(14,5))
ax.plot(y_te.values, label='Actual', color='#3fb950', linewidth=2)
ax.plot(yp_xgb,       label='XGBoost Predicted', color='#f85149', linewidth=2)
ax.set_title('Daily Patient Inflow – Actual vs Predicted')
ax.set_xlabel('Days (test set)'); ax.set_ylabel('Patients')
ax.legend()
plt.tight_layout(); plt.savefig('data/model2_inflow_pred.png', dpi=80, bbox_inches='tight'); plt.show()

joblib.dump(xgb_inf, os.path.join(MODEL_DIR, 'inflow_model.pkl'))
print("inflow_model.pkl saved.")
"""))

# MODEL 3
cells.append(cell('### Model 3: ICU Bed Demand Predictor', "markdown"))
cells.append(cell("""\
icu_feat_cols = ['admission_type_id','time_in_hospital','num_procedures',
                 'num_medications','healthcare_utilization','high_risk_score',
                 'num_diabetes_meds']
# One-hot diag_group & age group
df_icu = pd.get_dummies(df[['diag_group','age']+icu_feat_cols+['icu_flag']].fillna(0),
                         columns=['diag_group','age'], drop_first=True)
df_icu.fillna(0, inplace=True)

X_icu = df_icu.drop(columns=['icu_flag'])
y_icu = df_icu['icu_flag']

X_tr_i, X_te_i, y_tr_i, y_te_i = train_test_split(X_icu, y_icu, test_size=0.2,
                                                     stratify=y_icu, random_state=42)
sm2 = SMOTE(random_state=42)
X_res_i, y_res_i = sm2.fit_resample(X_tr_i, y_tr_i)

rf_icu  = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
xgb_icu = XGBClassifier(n_estimators=200, eval_metric='logloss', random_state=42, verbosity=0)

for name, mdl in [('Random Forest', rf_icu), ('XGBoost', xgb_icu)]:
    mdl.fit(X_res_i, y_res_i)
    yp = mdl.predict(X_te_i)
    yprob = mdl.predict_proba(X_te_i)[:,1]
    print(f"{name}: Acc={accuracy_score(y_te_i,yp):.4f}, F1={f1_score(y_te_i,yp):.4f}, "
          f"AUC={roc_auc_score(y_te_i,yprob):.4f}")
"""))

cells.append(cell("""\
# Feature importance + confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fi_icu = pd.Series(rf_icu.feature_importances_, index=X_icu.columns).nlargest(10)
fi_icu.sort_values().plot(kind='barh', ax=axes[0], color='#e3b341')
axes[0].set_title('Top 10 Features – ICU Model')

cm_icu = confusion_matrix(y_te_i, rf_icu.predict(X_te_i))
sns.heatmap(cm_icu, annot=True, fmt='d', cmap='Oranges', ax=axes[1])
axes[1].set_title('Confusion Matrix – ICU Random Forest')
plt.tight_layout(); plt.savefig('data/model3_icu_features_cm.png', dpi=80, bbox_inches='tight'); plt.show()

# Precision-Recall curve
prec, rec, _ = precision_recall_curve(y_te_i, rf_icu.predict_proba(X_te_i)[:,1])
plt.figure(figsize=(8,4))
plt.plot(rec, prec, color='#58a6ff', linewidth=2)
plt.xlabel('Recall'); plt.ylabel('Precision')
plt.title('Precision-Recall Curve – ICU Model')
plt.tight_layout(); plt.show()

joblib.dump(rf_icu, os.path.join(MODEL_DIR, 'icu_demand_model.pkl'))
joblib.dump(list(X_icu.columns), os.path.join(MODEL_DIR, 'icu_features.pkl'))
print("icu_demand_model.pkl saved.")
"""))

# MODEL 4
cells.append(cell('### Model 4: Staff Requirements Predictor', "markdown"))
cells.append(cell("""\
# Merge daily patient count back to main df via simulated_date
daily_slim = daily[['simulated_date','daily_patient_count','day_of_week','month','season']].copy()
df_staff = df.merge(daily_slim, on='simulated_date', how='left')

staff_feat_cols = ['daily_patient_count','day_of_week','month','season',
                   'num_procedures','num_medications','healthcare_utilization',
                   'admission_type_id','icu_flag']
staff_feat_cols = [c for c in staff_feat_cols if c in df_staff.columns]

df_stf = df_staff[staff_feat_cols + ['staff_units_needed']].fillna(0)

X_stf = df_stf.drop(columns=['staff_units_needed'])
y_stf = df_stf['staff_units_needed']

X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X_stf, y_stf, test_size=0.2, random_state=42)

gb_stf = GradientBoostingRegressor(n_estimators=200, random_state=42)
gb_stf.fit(X_tr_s, y_tr_s)
yp_stf = gb_stf.predict(X_te_s)

print(f"MAE={mean_absolute_error(y_te_s,yp_stf):.4f}, "
      f"RMSE={np.sqrt(mean_squared_error(y_te_s,yp_stf)):.4f}, "
      f"R²={r2_score(y_te_s,yp_stf):.4f}")

# Bucketed report
bins_stf = pd.cut(y_te_s, bins=[-1,1,3,100], labels=['Low','Medium','High'])
bins_pred = pd.cut(yp_stf, bins=[-1,1,3,100], labels=['Low','Medium','High'])
from sklearn.metrics import classification_report as cr
print(cr(bins_stf, bins_pred))
"""))

cells.append(cell("""\
# Actual vs Predicted Plot
plt.figure(figsize=(14,5))
plt.plot(y_te_s.values[:200], label='Actual', color='#3fb950', linewidth=2)
plt.plot(yp_stf[:200], label='Predicted', color='#f85149', linewidth=2, linestyle='--')
plt.title('Staff Units – Actual vs Predicted (first 200 test records)')
plt.xlabel('Record'); plt.ylabel('Staff Units')
plt.legend()
plt.tight_layout(); plt.savefig('data/model4_staff_pred.png', dpi=80, bbox_inches='tight'); plt.show()

joblib.dump(gb_stf, os.path.join(MODEL_DIR, 'staffing_model.pkl'))
joblib.dump(list(X_stf.columns), os.path.join(MODEL_DIR, 'staffing_features.pkl'))
print("staffing_model.pkl saved.")
"""))

# MODEL COMPARISON TABLE
cells.append(cell('## Step 6 – Model Comparison Summary', "markdown"))
cells.append(cell("""\
# Pull metrics for all 4 models
xgb_auc = results_clf['XGBoost']['AUC-ROC']
xgb_f1  = results_clf['XGBoost']['F1']
xgb_acc = results_clf['XGBoost']['Accuracy']

inflow_mae  = mean_absolute_error(y_te, xgb_inf.predict(X_te))
inflow_rmse = np.sqrt(mean_squared_error(y_te, xgb_inf.predict(X_te)))
inflow_r2   = r2_score(y_te, xgb_inf.predict(X_te))

icu_auc = roc_auc_score(y_te_i, rf_icu.predict_proba(X_te_i)[:,1])
icu_f1  = f1_score(y_te_i, rf_icu.predict(X_te_i))
icu_acc = accuracy_score(y_te_i, rf_icu.predict(X_te_i))

stf_mae  = mean_absolute_error(y_te_s, yp_stf)
stf_rmse = np.sqrt(mean_squared_error(y_te_s, yp_stf))
stf_r2   = r2_score(y_te_s, yp_stf)

summary = pd.DataFrame({
    'Model':       ['Readmission (XGBoost)', 'Inflow (XGBoost Reg.)',
                    'ICU Demand (RF)', 'Staffing (GBR)'],
    'Type':        ['Classification','Regression','Classification','Regression'],
    'Accuracy/R²': [xgb_acc, round(inflow_r2,4), icu_acc, round(stf_r2,4)],
    'F1/MAE':      [xgb_f1, round(inflow_mae,2), icu_f1, round(stf_mae,2)],
    'AUC/RMSE':    [xgb_auc, round(inflow_rmse,2), icu_auc, round(stf_rmse,2)],
})
print("\\n===== MODEL COMPARISON SUMMARY =====")
print(summary.to_string(index=False))
summary
"""))

cells.append(cell('## ✅ Notebook Complete — All Models Trained & Saved\n\nRun `streamlit run app.py` to launch the dashboard.', "markdown"))

# Build notebook dict
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Notebook written to: {NB_PATH}")
print(f"Total cells: {len(nb['cells'])}")
