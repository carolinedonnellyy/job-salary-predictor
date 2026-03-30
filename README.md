# 💰 Job Salary Predictor

An AI/ML tool that predicts salary ranges for job postings using machine learning and natural language processing.

## How It Works

1. **Paste a job description** (or enter details manually)
2. **GPT-4o-mini** extracts structured features: job title, seniority, location, industry, experience level, skills, company info
3. **HistGradientBoosting ML model** predicts the salary based on those features
4. **Get a salary range** with an explanation of key factors

## Setup & Run

### Option 1: Streamlit Cloud (Recommended)
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and deploy
4. Add your OpenAI API key in the app sidebar

### Option 2: Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model Details

- **Algorithm:** HistGradientBoostingRegressor (log-transformed target)
- **Training data:** 29,311 LinkedIn job postings (2023-2024) with salary data
- **Features:** Job title category, seniority level, state, experience level, work type, industry, primary skill area, company size, remote status, employee count
- **Performance (test set):**
  - MAE: ~$25,000
  - Median Absolute Error: ~$16,700
  - R²: 0.50
  - 52% of predictions within 20% of actual salary
  - 69% of predictions within 30% of actual salary

## Data Source

[LinkedIn Job Postings (2023-2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) on Kaggle.

## Feature Importance

| Feature | Importance |
|---------|-----------|
| Job Title Category | 0.182 |
| Experience Level | 0.153 |
| Title Seniority | 0.118 |
| Primary Skill Area | 0.109 |
| Industry | 0.083 |
| Employee Count | 0.069 |
| Work Type | 0.036 |
| State | 0.035 |
| Company Size | 0.033 |
| Remote | 0.015 |

## Files

- `app.py` — Streamlit application
- `model.pkl` — Trained model
- `label_encoders.json` — Category-to-integer mappings
- `valid_categories.json` — Valid values for each feature
- `defaults.json` — Default values for missing features
- `requirements.txt` — Python dependencies
- `model_training.py` — Full model training pipeline
