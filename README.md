# Customer Churn Prediction — End-to-End Machine Learning Project

Predict whether a customer will churn within the next month and identify the most important factors influencing churn.

**Dataset:** Telco Customer Churn (Kaggle) https://www.kaggle.com/datasets/blastchar/telco-customer-churn
**Models:** Logistic Regression, Random Forest, XGBoost, LightGBM

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Business Recommendations](#business-recommendations)
- [Next Steps](#next-steps)

---

## Overview

Customer churn is one of the biggest challenges for subscription-based businesses. This project builds an end-to-end machine learning pipeline to:

1. **Understand** the key drivers of customer churn
2. **Predict** which customers are at risk of leaving
3. **Prescribe** actionable retention strategies

The project covers the full ML lifecycle: data collection, cleaning, EDA, feature engineering, model development, evaluation, and deployment via an interactive dashboard.

![Customer churn distribution](churn_distribution.png)

---

## Project Structure

```
Customer_project/
├── churn_prediction.ipynb    # Jupyter Notebook — full analysis & modeling
├── app.py                    # Streamlit Dashboard — interactive predictions
├── pages/1_About.py          # Dashboard methodology and dataset notes
├── .streamlit/config.toml    # Streamlit theme and security settings
├── README.md                 # This file
├── README_CN.md              # Chinese documentation
├── LICENSE                   # MIT licence for the project code
└── requirements.txt          # Dashboard runtime dependencies
```

---

## Dataset

The **Telco Customer Churn** dataset contains information about a fictional telecommunications company with 7,043 customers.

**Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Place the Kaggle CSV at `dataset/Telco-Customer-Churn.csv` to use it locally.
If that ignored local file is absent, the dashboard loads the public IBM GitHub
copy at runtime. The dataset is not redistributed in this repository.

### Features

| Feature | Type | Description |
|---------|------|-------------|
| customerID | ID | Unique customer identifier |
| gender | Categorical | Customer gender (Male/Female) |
| SeniorCitizen | Binary | Whether the customer is a senior citizen |
| Partner | Categorical | Whether the customer has a partner |
| Dependents | Categorical | Whether the customer has dependents |
| tenure | Numerical | Months the customer has stayed |
| PhoneService | Categorical | Phone service (Yes/No) |
| MultipleLines | Categorical | Multiple lines (Yes/No/No phone service) |
| InternetService | Categorical | Internet type (DSL/Fiber optic/No) |
| OnlineSecurity | Categorical | Security service subscription |
| OnlineBackup | Categorical | Backup service subscription |
| DeviceProtection | Categorical | Device protection subscription |
| TechSupport | Categorical | Tech support subscription |
| StreamingTV | Categorical | TV streaming subscription |
| StreamingMovies | Categorical | Movie streaming subscription |
| Contract | Categorical | Contract term (Month-to-month/1yr/2yr) |
| PaperlessBilling | Categorical | Paperless billing (Yes/No) |
| PaymentMethod | Categorical | Payment method |
| MonthlyCharges | Numerical | Monthly charges ($) |
| TotalCharges | Numerical | Total lifetime charges ($) |
| **Churn** | **Target** | **Whether customer churned (Yes/No)** |

### Target Variable

**Churn** — Binary classification. ~26.5% of customers have churned (imbalanced dataset).

---

## Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# Clone or navigate to the project directory
cd Customer_project

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | ≥2.0.0 | Data manipulation |
| numpy | ≥1.24.0 | Numerical computing |
| matplotlib | ≥3.7.0 | Static visualizations |
| seaborn | ≥0.12.0 | Statistical visualizations |
| scikit-learn | ≥1.3.0 | ML modeling & preprocessing |
| xgboost | ≥2.0.0 | Gradient boosting |
| lightgbm | ≥4.0.0 | Gradient boosting |
| streamlit | ≥1.28.0 | Interactive dashboard |
| plotly | ≥5.17.0 | Interactive visualizations |

---

## Usage

### Jupyter Notebook

Open and run the full analysis:

```bash
jupyter notebook churn_prediction.ipynb
```

The notebook walks through all 10 sections:
1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Model Development (4 models)
6. Evaluation (5 metrics)
7. Model Comparison
8. Feature Importance (Top 10 churn drivers)
9. Business Recommendations
10. Dashboard Preview

### Streamlit Dashboard

Launch the interactive dashboard:

```bash
streamlit run app.py
```

The dashboard includes:
- **Overview & KPIs** — Churn rate, revenue metrics, distribution visualizations
- **Churn Probability Calculator** — Input customer attributes, get real-time predictions
- **Feature Importance** — Interactive charts of top churn drivers
- **Customer Risk Segmentation** — High/Medium/Low risk distribution and profiles
- **Model Performance** — ROC curves, confusion matrices, metric comparisons

---

## Methodology

### 1. Data Cleaning
- Converted `TotalCharges` from string to numeric, filling blanks with 0
- Removed `customerID` (non-predictive identifier)
- Encoded target variable (Yes→1, No→0)
- No duplicate rows found

### 2. Exploratory Data Analysis
Key findings from EDA:
- **Churn rate:** ~26.5% of customers churn
- **Contract type is the strongest signal:** Month-to-month customers churn at 42%, vs. 11% for 1-year and 3% for 2-year contracts
- **Tenure inversely correlated with churn:** Most churn happens in the first 6 months
- **Higher charges → higher churn:** Above $70/month, churn rates climb sharply
- **Fiber optic customers churn more than DSL:** Possibly due to price or reliability

### 3. Feature Engineering
Created 6 new features:
- **TenureGroup** — Bucketed tenure (0-12, 13-24, 25-48, 49+ months)
- **SpendingCategory** — Bucketed monthly charges (Low/Medium/High/Very High)
- **AvgMonthlySpend** — Derived from TotalCharges / (tenure + 1)
- **NumServices** — Count of subscribed services (stickiness proxy)
- **HasInternet** — Binary flag for internet service
- **HasMultipleLines** — Binary flag for multiple lines

### 4. Model Development
Trained 4 models with class imbalance handling:

| Model | Strategy | Hyperparameters |
|-------|----------|----------------|
| Logistic Regression | `class_weight='balanced'` | max_iter=1000 |
| Random Forest | `class_weight='balanced'` | n_estimators=200, max_depth=12 |
| XGBoost | `scale_pos_weight` | n_estimators=200, lr=0.05 |
| LightGBM | `class_weight='balanced'` | n_estimators=200, lr=0.05 |

### 5. Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score, ROC-AUC
- Stratified train/test split (80/20) to maintain churn ratio
- Focus on **Recall** (catching churners) and **ROC-AUC** (ranking quality)

---

## Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7395 | 0.5061 | **0.7807** | 0.6141 | **0.8450** |
| Random Forest | **0.7693** | **0.5467** | 0.7674 | **0.6385** | 0.8429 |
| XGBoost | 0.7551 | 0.5275 | 0.7433 | 0.6171 | 0.8375 |
| LightGBM | 0.7601 | 0.5346 | 0.7433 | 0.6219 | 0.8380 |

These are single stratified 80/20 split results with random seed 42. The
calculator uses Logistic Regression as a fixed, interpretable demo model; the
test set is not used to select the calculator model.

![Model performance comparison](model_comparison.png)

![Feature importance](feature_importance.png)

### Top 10 Churn Drivers

1. **Contract Type** — Month-to-month contracts dramatically increase churn risk
2. **Tenure** — First 12 months are the highest-risk window
3. **Monthly Charges** — Higher monthly spend correlates with higher churn
4. **Total Charges** — Lifetime value indicator; lower totals → higher risk
5. **Internet Service (Fiber Optic)** — Fiber customers churn at higher rates
6. **Online Security** — Lacking security subscription increases risk
7. **Tech Support** — Lacking tech support increases risk
8. **Payment Method (Electronic Check)** — Manual payment → higher churn
9. **Number of Services** — Fewer bundled services → less stickiness
10. **Paperless Billing** — Digital-only billing reduces physical touchpoints

---

## Business Hypotheses

The observational patterns suggest experiments rather than proven interventions:

- A/B test annual-contract incentives for month-to-month customers.
- Test onboarding support for customers in their first six months.
- Investigate service quality and pricing among fibre customers.
- Measure whether autopay or service bundles improve retention.

The notebook includes an illustrative scenario that assumes a 20% churn
reduction and a $50 annual retention cost per targeted customer. Under those
assumptions it produces a 135% ROI. This is not a measured business outcome;
the assumptions require validation through controlled experiments.

---

## Next Steps

1. Validate the model with cross-validation and a separate final holdout set.
2. Calibrate probabilities and choose thresholds from business costs.
3. Test retention hypotheses with controlled experiments.
4. Add drift, fairness, and data-quality monitoring before real deployment.

## Limitations

This is a portfolio prototype trained on a fictional, static telecom dataset.
It uses one train/test split, does not establish causal churn drivers, and has
not been validated on live customers. Risk labels and suggested actions must
not be used for real customer decisions without governance and further testing.

## Licence

The project code is released under the [MIT License](LICENSE). The Kaggle/IBM
dataset remains subject to its own terms and is not covered by the code licence.

---

> **"Predicting churn is only half the battle — the real value comes from acting on those predictions."**

*Built with Python, scikit-learn, XGBoost, LightGBM, and Streamlit.*
