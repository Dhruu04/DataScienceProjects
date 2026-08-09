# Student Early Warning Dropout Predictor

## Problem & Context
Student academic dropouts reduce university tuition retention and degrade institutional graduation rates.

## Technical Objectives
- Flag struggling students early in the academic semester.
- Extract human-interpretable risk rules for academic advisors.
- Prioritize counselor intervention resources for high-risk students.

## Solution Architecture & Algorithms
- Decision Tree Classifier with Gini Impurity optimization.
- Rule Extraction Engine for transparent risk thresholding.
- Sensitivity-focused ROC curve calibration.

## Key Impact & Performance Metrics
- **Early Warning Recall (Sensitivity)**: 91.2%
- **ROC-AUC Score**: 0.87
- **Critical Intervention Triggers**: Attendance < 75% & Midterm GPA < 2.2
