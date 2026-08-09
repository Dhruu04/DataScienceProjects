# Customer Churn & Retention Analysis

## Problem & Context
High customer turnover in subscription-based services degrades Recurring Revenue (ARR/MRR) and increases Customer Acquisition Cost (CAC) ratios.

## Technical Objectives
- Predict individual customer churn probability prior to subscription cancellation.
- Quantify customer survival duration distribution across subscription tiers.
- Identify primary behavioral and contractual drivers of customer turnover.

## Solution Architecture & Algorithms
- Kaplan-Meier Non-Parametric Survival Estimator for tenure survival curves.
- Random Forest Classifier ensemble with Out-Of-Bag error calibration.
- Permutation Feature Importance and ROC-AUC trade-off curve analysis.

## Key Impact & Performance Metrics
- **Classification Accuracy**: 86.4%
- **ROC-AUC Score**: 0.88
- **Identified Onboarding Risk Window**: Months 2-4
