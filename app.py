import streamlit as st
import pickle
import json
import numpy as np
from openai import OpenAI

# ========== PAGE CONFIG ==========
st.set_page_config(page_title="Job Salary Predictor", page_icon="💰", layout="centered")

st.title("💰 Job Salary Predictor")
st.markdown("Paste a job description and get an estimated salary range powered by ML + AI.")

# ========== LOAD MODEL & ARTIFACTS ==========
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl", "rb"))
    label_encoders = json.load(open("label_encoders.json"))
    valid_categories = json.load(open("valid_categories.json"))
    feature_names = json.load(open("feature_names.json"))
    defaults = json.load(open("defaults.json"))
    return model, label_encoders, valid_categories, feature_names, defaults

model, label_encoders, valid_categories, feature_names, defaults = load_artifacts()

# ========== LLM FEATURE EXTRACTION ==========
def extract_features_with_llm(job_text, api_key):
    client = OpenAI(api_key=api_key)

    system_prompt = f"""You are a job posting analyzer. Extract structured features from the job description.
Return ONLY a JSON object with these exact keys:

- "title_group": One of {valid_categories['title_group']}
- "title_seniority": One of {valid_categories['title_seniority']}
- "state_grouped": US state abbreviation, one of {valid_categories['state_grouped']}. Use "US_General" if no state found or remote-only.
- "exp_level": One of {valid_categories['exp_level']}. Use "Unknown" if not clear.
- "formatted_work_type": One of {valid_categories['formatted_work_type']}
- "industry_grouped": One of {valid_categories['industry_grouped']}
- "primary_skill_grouped": One of {valid_categories['primary_skill_grouped']}
- "company_size": Integer 0-7 (0=unknown, 1=1-10, 2=11-50, 3=51-200, 4=201-500, 5=501-1000, 6=1001-5000, 7=5001+)
- "is_remote": 1 if remote/hybrid, 0 if onsite or unclear
- "num_skills": Number of distinct skill categories mentioned (1-3)
- "num_benefits": Number of benefits mentioned (0-12)
- "employee_count": Estimated company employee count as integer. Use 150 if unknown.
- "job_title_raw": The actual job title from the posting (for display)
- "location_raw": The location from the posting (for display)
- "company_name": The company name if mentioned (for display)
- "key_factors": List of 3-5 short strings explaining what most affects salary for this role (e.g., "Senior-level position", "High-cost-of-living area", "In-demand tech skills")

Return ONLY valid JSON, no markdown or explanation."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this job posting:\n\n{job_text[:4000]}"}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)


def encode_features(features):
    """Convert extracted features dict into model input array."""
    cat_cols = ['title_group', 'title_seniority', 'state_grouped', 'exp_level',
                'formatted_work_type', 'industry_grouped', 'primary_skill_grouped']

    encoded = []
    for col in cat_cols:
        val = str(features.get(col, 'Other'))
        mapping = label_encoders.get(col, {})
        if val in mapping:
            encoded.append(mapping[val])
        else:
            encoded.append(mapping.get('Other', 0))

    encoded.append(int(features.get('company_size', 0)))
    encoded.append(int(features.get('is_remote', 0)))
    encoded.append(int(features.get('num_skills', 1)))
    encoded.append(int(features.get('num_benefits', 0)))
    encoded.append(float(features.get('employee_count', defaults['median_employee_count'])))

    return np.array([encoded])


def predict_salary(features):
    """Run model prediction and return salary estimate."""
    X = encode_features(features)
    log_pred = model.predict(X)[0]
    mid_salary = np.expm1(log_pred)

    # Create a range (±15%)
    low = mid_salary * 0.85
    high = mid_salary * 1.15

    return mid_salary, low, high


# ========== SIDEBAR: API KEY ==========
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password", help="Your key is not stored anywhere.")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("""
    1. Paste a job description
    2. GPT-4o-mini extracts structured features
    3. ML model predicts salary
    4. You get an estimate + explanation
    """)
    st.markdown("---")
    st.markdown("**Model Info:**")
    st.markdown("""
    - Trained on 29K LinkedIn job postings (2023-2024)
    - HistGradientBoosting regressor
    - MAE: ~$25,000 | R²: 0.50
    - Features: title, seniority, location, industry, experience level, company size
    """)

# ========== MAIN INPUT ==========
st.markdown("### Paste a job description")
job_text = st.text_area(
    "Job posting text",
    height=250,
    placeholder="Paste the full job description here... Include the title, location, company, requirements, and any other details."
)

# ========== OR: MANUAL INPUT ==========
with st.expander("Or enter details manually (no API key needed)"):
    col1, col2 = st.columns(2)
    with col1:
        manual_title = st.selectbox("Job Role", sorted(valid_categories['title_group']))
        manual_seniority = st.selectbox("Seniority", valid_categories['title_seniority'])
        manual_state = st.selectbox("State", sorted(valid_categories['state_grouped']))
        manual_exp = st.selectbox("Experience Level", valid_categories['exp_level'])
    with col2:
        manual_work_type = st.selectbox("Work Type", valid_categories['formatted_work_type'])
        manual_industry = st.selectbox("Industry", sorted(valid_categories['industry_grouped']))
        manual_skill = st.selectbox("Primary Skill Area", sorted(valid_categories['primary_skill_grouped']))
        manual_remote = st.selectbox("Remote?", ["No", "Yes"])

    manual_predict = st.button("Predict (Manual)", use_container_width=True)

# ========== PREDICT BUTTON ==========
predict_btn = st.button("🔮 Predict Salary", type="primary", use_container_width=True, disabled=(not job_text))

# ========== PROCESS ==========
if predict_btn and job_text:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
    else:
        with st.spinner("Analyzing job description with AI..."):
            try:
                features = extract_features_with_llm(job_text, api_key)
            except Exception as e:
                st.error(f"Error calling OpenAI: {e}")
                st.stop()

        with st.spinner("Running salary prediction..."):
            mid, low, high = predict_salary(features)

        # ========== RESULTS ==========
        st.markdown("---")
        st.markdown("## 📊 Salary Estimate")

        # Big number
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Low Estimate", f"${low:,.0f}")
        with col2:
            st.metric("Mid Estimate", f"${mid:,.0f}")
        with col3:
            st.metric("High Estimate", f"${high:,.0f}")

        # Extracted info
        st.markdown("### 🔍 What the AI extracted")
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            st.markdown(f"**Job Title:** {features.get('job_title_raw', 'N/A')}")
            st.markdown(f"**Role Category:** {features.get('title_group', 'N/A')}")
            st.markdown(f"**Seniority:** {features.get('title_seniority', 'N/A')}")
            st.markdown(f"**Experience Level:** {features.get('exp_level', 'N/A')}")
            st.markdown(f"**Work Type:** {features.get('formatted_work_type', 'N/A')}")
        with info_col2:
            st.markdown(f"**Location:** {features.get('location_raw', 'N/A')}")
            st.markdown(f"**State:** {features.get('state_grouped', 'N/A')}")
            st.markdown(f"**Industry:** {features.get('industry_grouped', 'N/A')}")
            st.markdown(f"**Primary Skill:** {features.get('primary_skill_grouped', 'N/A')}")
            st.markdown(f"**Remote:** {'Yes' if features.get('is_remote') else 'No'}")
            if features.get('company_name'):
                st.markdown(f"**Company:** {features.get('company_name')}")

        # Key factors
        st.markdown("### 💡 Key Salary Factors")
        factors = features.get('key_factors', [])
        for f in factors:
            st.markdown(f"- {f}")

        # Disclaimer
        st.markdown("---")
        st.caption("⚠️ This is an estimate based on 2023-2024 LinkedIn job posting data. Actual salaries may vary based on factors not captured in the model.")

elif manual_predict:
    features = {
        'title_group': manual_title,
        'title_seniority': manual_seniority,
        'state_grouped': manual_state,
        'exp_level': manual_exp,
        'formatted_work_type': manual_work_type,
        'industry_grouped': manual_industry,
        'primary_skill_grouped': manual_skill,
        'company_size': 3,
        'is_remote': 1 if manual_remote == "Yes" else 0,
        'num_skills': 2,
        'num_benefits': 2,
        'employee_count': defaults['median_employee_count'],
    }

    mid, low, high = predict_salary(features)

    st.markdown("---")
    st.markdown("## 📊 Salary Estimate")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Low Estimate", f"${low:,.0f}")
    with col2:
        st.metric("Mid Estimate", f"${mid:,.0f}")
    with col3:
        st.metric("High Estimate", f"${high:,.0f}")

    st.markdown("---")
    st.caption("⚠️ Manual input uses default values for company size and benefits. For more accurate results, paste the full job description.")
