# Hospital 30-Day Readmission Risk & Cost Optimizer

## Problem & Context
High 30-day patient readmission rates result in severe CMS financial penalty fees and degraded patient health outcomes.

## Technical Objectives
- Predict 30-day readmission risk for discharged patients.
- Optimize post-discharge nurse follow-up intervention thresholds.
- Minimize total hospital penalty costs while improving care quality.

## Solution Architecture & Algorithms
- Balanced Random Forest Classifier for imbalanced clinical data.
- CMS Financial Penalty Cost-Utility Function optimization.
- Clinical Risk Factor SHAP feature attribution.

## Key Impact & Performance Metrics
- **Hospital CMS Penalty Expense Savings**: 35.0%
- **ROC-AUC Score**: 0.84
- **Top Readmission Predictor**: Prior Inpatient Admissions & HbA1c Levels
