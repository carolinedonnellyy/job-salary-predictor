"""
Job Salary Predictor — Model Training Pipeline
================================================
Trains a HistGradientBoosting model on LinkedIn job posting data to predict salaries.

Data source: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings

Required input files (from Kaggle download):
- postings.csv (filtered to rows with salary data)
- companies.csv
- employee_counts.csv
- job_industries.csv
- industries.csv
- job_skills.csv
- skills.csv
- benefits.csv
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, median_absolute_error
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
import json
import pickle

# ============================================================
# 1. LOAD DATA
# ============================================================
print("Loading data...")
postings = pd.read_csv('postings_with_salary.csv')
companies = pd.read_csv('companies.csv', usecols=['company_id', 'company_size'])
employee_counts = pd.read_csv('employee_counts.csv')
job_industries = pd.read_csv('job_industries.csv')
industries_lookup = pd.read_csv('industries.csv')
job_skills = pd.read_csv('job_skills.csv')
skills_lookup = pd.read_csv('skills.csv')
benefits = pd.read_csv('benefits.csv')

print(f"Raw postings with salary: {len(postings)}")

# ============================================================
# 2. NORMALIZE SALARY TO YEARLY
# ============================================================
def to_yearly(salary, period):
    if period == 'HOURLY': return salary * 2080
    elif period == 'WEEKLY': return salary * 52
    elif period == 'BIWEEKLY': return salary * 26
    elif period == 'MONTHLY': return salary * 12
    return salary

postings['max_yearly'] = postings.apply(lambda r: to_yearly(r['max_salary'], r['pay_period']), axis=1)
postings['min_yearly'] = postings.apply(lambda r: to_yearly(r['min_salary'], r['pay_period']), axis=1)
postings['mid_salary'] = (postings['max_yearly'] + postings['min_yearly']) / 2

# Filter to reasonable USD salaries
df = postings[
    (postings['mid_salary'] >= 15000) & 
    (postings['mid_salary'] <= 500000) & 
    (postings['currency'] == 'USD')
].copy()
print(f"After salary filter ($15K-$500K USD): {len(df)} rows")

# ============================================================
# 3. EXTRACT & ENGINEER FEATURES
# ============================================================

# --- State from location ---
def extract_state(loc):
    if pd.isna(loc): return 'Unknown'
    parts = loc.split(',')
    if len(parts) >= 2:
        state = parts[-1].strip()
        if len(state) == 2 and state.isalpha():
            return state
    if 'United States' in loc: return 'US_General'
    return 'Other'

df['state'] = df['location'].apply(extract_state)

# --- Merge company size ---
df = df.merge(companies, on='company_id', how='left')

# --- Employee counts (most recent per company) ---
emp = employee_counts.sort_values('time_recorded').drop_duplicates('company_id', keep='last')[['company_id', 'employee_count']]
df = df.merge(emp, on='company_id', how='left')

# --- Industry (first per job) ---
ind_map = industries_lookup.set_index('industry_id')['industry_name'].to_dict()
job_ind = job_industries.copy()
job_ind['industry_name'] = job_ind['industry_id'].map(ind_map)
job_ind_first = job_ind.drop_duplicates('job_id', keep='first')[['job_id', 'industry_name']]
df = df.merge(job_ind_first, on='job_id', how='left')

# --- Skills (primary + count) ---
skill_map = skills_lookup.set_index('skill_abr')['skill_name'].to_dict()
js = job_skills.copy()
js['skill_name'] = js['skill_abr'].map(skill_map)
primary_skill = js.drop_duplicates('job_id', keep='first')[['job_id', 'skill_name']].rename(columns={'skill_name': 'primary_skill'})
skill_count = js.groupby('job_id').size().rename('num_skills').reset_index()
df = df.merge(primary_skill, on='job_id', how='left')
df = df.merge(skill_count, on='job_id', how='left')

# --- Benefits count ---
ben_count = benefits.groupby('job_id').size().rename('num_benefits').reset_index()
df = df.merge(ben_count, on='job_id', how='left')

# --- Remote flag ---
df['is_remote'] = (df['remote_allowed'] == 1.0).astype(int)

# --- Title grouping ---
def simplify_title(title):
    if pd.isna(title): return 'Other'
    t = title.lower()
    role_map = [
        ('software engineer', 'Software Engineer'), ('software developer', 'Software Engineer'),
        ('data scientist', 'Data Scientist'), ('data analyst', 'Data Analyst'),
        ('data engineer', 'Data Engineer'), ('machine learning', 'ML Engineer'),
        ('product manager', 'Product Manager'), ('project manager', 'Project Manager'),
        ('account executive', 'Account Executive'), ('account manager', 'Account Manager'),
        ('sales', 'Sales'), ('marketing', 'Marketing'),
        ('nurse', 'Nurse'), ('registered nurse', 'Nurse'), ('rn ', 'Nurse'),
        ('physician', 'Physician'), ('doctor', 'Physician'), ('therapist', 'Therapist'),
        ('accountant', 'Accountant'), ('controller', 'Accountant'),
        ('financial analyst', 'Financial Analyst'), ('finance', 'Finance'),
        ('human resource', 'HR'), ('recruiter', 'HR'),
        ('administrative', 'Administrative'), ('executive assistant', 'Administrative'),
        ('mechanic', 'Mechanic'), ('technician', 'Technician'),
        ('electrician', 'Electrician'), ('plumber', 'Plumber'),
        ('teacher', 'Teacher'), ('instructor', 'Teacher'),
        ('designer', 'Designer'), ('architect', 'Architect'),
        ('attorney', 'Attorney'), ('lawyer', 'Attorney'), ('paralegal', 'Legal'),
        ('manager', 'Manager'), ('director', 'Director'),
        ('vice president', 'VP'), ('vp ', 'VP'),
        ('engineer', 'Engineer'), ('analyst', 'Analyst'),
        ('consultant', 'Consultant'), ('coordinator', 'Coordinator'),
        ('specialist', 'Specialist'), ('supervisor', 'Supervisor'),
    ]
    for keyword, label in role_map:
        if keyword in t:
            return label
    return 'Other'

# --- Seniority from title ---
def extract_seniority(title):
    if pd.isna(title): return 'Mid'
    t = title.lower()
    if any(w in t for w in ['intern ', 'internship', 'junior', 'entry']): return 'Entry'
    if any(w in t for w in ['senior', 'sr.', 'sr ', 'lead', 'principal', 'staff']): return 'Senior'
    if any(w in t for w in ['director', 'vp', 'vice president', 'head of', 'chief']): return 'Executive'
    return 'Mid'

df['title_group'] = df['title'].apply(simplify_title)
df['title_seniority'] = df['title'].apply(extract_seniority)
df['exp_level'] = df['formatted_experience_level'].fillna('Unknown')

# --- Fill missing values ---
df['company_size'] = df['company_size'].fillna(0).astype(int)
df['employee_count'] = df['employee_count'].fillna(df['employee_count'].median())
df['num_skills'] = df['num_skills'].fillna(0).astype(int)
df['num_benefits'] = df['num_benefits'].fillna(0).astype(int)
df['industry_name'] = df['industry_name'].fillna('Unknown')
df['primary_skill'] = df['primary_skill'].fillna('Unknown')

# --- Group rare categories ---
def group_rare(series, min_count=100):
    counts = series.value_counts()
    rare = counts[counts < min_count].index
    return series.replace(rare, 'Other')

df['state_grouped'] = group_rare(df['state'], 200)
df['industry_grouped'] = group_rare(df['industry_name'], 200)
df['title_group'] = group_rare(df['title_group'], 50)
df['primary_skill_grouped'] = group_rare(df['primary_skill'], 200)

# ============================================================
# 4. ENCODE FEATURES
# ============================================================
df['log_salary'] = np.log1p(df['mid_salary'])

cat_cols = ['title_group', 'title_seniority', 'state_grouped', 'exp_level',
            'formatted_work_type', 'industry_grouped', 'primary_skill_grouped']

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = {str(label): int(idx) for idx, label in enumerate(le.classes_)}

feature_cols = [c + '_enc' for c in cat_cols] + ['company_size', 'is_remote', 'num_skills', 'num_benefits', 'employee_count']
feature_names = cat_cols + ['company_size', 'is_remote', 'num_skills', 'num_benefits', 'employee_count']

X = df[feature_cols].values
y_log = df['log_salary'].values
y_raw = df['mid_salary'].values

# ============================================================
# 5. TRAIN/TEST SPLIT & MODEL COMPARISON
# ============================================================
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X, y_log, y_raw, test_size=0.2, random_state=42
)
print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

# --- Model 1: HistGradientBoosting (log target) ---
hgb = HistGradientBoostingRegressor(
    max_depth=10, learning_rate=0.03, max_iter=800,
    min_samples_leaf=10, l2_regularization=0.1, random_state=42
)
hgb.fit(X_train, y_train_log)
preds_hgb = np.expm1(hgb.predict(X_test))

# --- Model 2: Random Forest ---
rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train_log)
preds_rf = np.expm1(rf.predict(X_test))

# --- Model 3: Ridge Regression (baseline) ---
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train_log)
preds_ridge = np.expm1(ridge.predict(X_test))

models = {
    'HistGradientBoosting': preds_hgb,
    'Random Forest': preds_rf,
    'Ridge (baseline)': preds_ridge,
}

for name, preds in models.items():
    mae = mean_absolute_error(y_test_raw, preds)
    medae = median_absolute_error(y_test_raw, preds)
    r2 = r2_score(y_test_raw, preds)
    within_20 = (np.abs(preds - y_test_raw) / y_test_raw < 0.20).mean()
    print(f"\n{name}:")
    print(f"  MAE:            ${mae:>10,.0f}")
    print(f"  Median AE:      ${medae:>10,.0f}")
    print(f"  R²:             {r2:>10.4f}")
    print(f"  Within 20%:     {within_20:>10.1%}")

# ============================================================
# 6. FEATURE IMPORTANCE
# ============================================================
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE (Permutation)")
print("=" * 60)
r = permutation_importance(hgb, X_test, y_test_log, n_repeats=5, random_state=42)
for i in np.argsort(r.importances_mean)[::-1]:
    print(f"  {feature_names[i]:35s}: {r.importances_mean[i]:.4f}")

# ============================================================
# 7. SAVE FINAL MODEL (retrained on full data)
# ============================================================
print("\nRetraining on full dataset...")
model_full = HistGradientBoostingRegressor(
    max_depth=10, learning_rate=0.03, max_iter=800,
    min_samples_leaf=10, l2_regularization=0.1, random_state=42
)
model_full.fit(X, y_log)

pickle.dump(model_full, open('model.pkl', 'wb'))
json.dump(label_encoders, open('label_encoders.json', 'w'))
json.dump(feature_cols, open('feature_cols.json', 'w'))
json.dump(feature_names, open('feature_names.json', 'w'))

valid_categories = {}
for col in cat_cols:
    valid_categories[col] = sorted(label_encoders[col].keys())
json.dump(valid_categories, open('valid_categories.json', 'w'))

json.dump({'median_employee_count': float(df['employee_count'].median())}, open('defaults.json', 'w'))

print("\nAll artifacts saved:")
print("  model.pkl, label_encoders.json, valid_categories.json,")
print("  feature_cols.json, feature_names.json, defaults.json")
print("\nDone!")
