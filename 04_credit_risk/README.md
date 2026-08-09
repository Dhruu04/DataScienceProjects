# Credit Risk Scoring & Default Prediction Scorecard

## Problem & Context
Inaccurate credit scoring increases loan default rates, non-performing loans (NPLs), and regulatory capital reserve requirements.

## Technical Objectives
- Develop a regulatory-compliant, interpretable credit scoring scorecard.
- Transform non-linear financial metrics into monotonic risk signals.
- Quantify maximum separation between default and non-default applicant populations.

## Solution Architecture & Algorithms
- Weight of Evidence (WoE) transformation and Information Value (IV) screening.
- L1/L2 Regularized Logistic Regression scaled to 300-850 credit scores.
- Two-sample Kolmogorov-Smirnov (KS) statistical test evaluation.

## Key Impact & Performance Metrics
- **Kolmogorov-Smirnov (KS) Statistic**: 42.5%
- **ROC-AUC Score**: 0.86
- **Top Predictors**: Debt-to-Income (DTI) & Annual Income (IV > 0.35)
