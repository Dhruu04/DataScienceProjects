# Project 11: Patient Readmission Prediction & Risk Profiling

A medical analytics and clinical decision tool designed to predict patient readmissions and optimize post-discharge home care resources. It uses an imbalanced-class Random Forest model to flag high-risk discharges, applying a medical cost-utility threshold to identify the exact discharge risk level that warrants proactive home care intervention.

---

## Target Audience
* **Chief Medical Officers (CMOs) & Clinical Directors**: To reduce 30-day patient readmissions and improve recovery outcomes.
* **Hospital Operations Directors**: To optimize home-health nurse schedules and beds allocation.
* **Healthcare Finance Officers**: To minimize federal readmission penalties (e.g. HRRP) and maximize clinical program ROI.

---

## Technical & Clinical Approach

### 1. Handling Severe Class Imbalance
* Clinical readmission datasets are highly skewed (e.g., only $\sim 10-15\%$ of discharged patients return). 
* Trains a **Random Forest Classifier** with `class_weight='balanced'` and custom bootstrap options to ensure minority readmission patterns are captured.

### 2. Clinical Care Cost-Benefit Optimization
Discharges involve asymmetric financial costs:
* **Cost of Readmission ($C_R$)**: A readmission event costs the hospital approx. $\$12,000$ in penalties and emergency room care.
* **Cost of Proactive Intervention ($C_I$)**: Sending a nurse for a post-discharge home-care checkup costs $\$900$.
* **Intervention Effectiveness ($E$)**: Estimated that home care prevents readmission $50\%$ of the time.

#### Utility Analysis:
* **True Positive (TP)**: We predict readmission and send a nurse. The patient stays out of the hospital $50\%$ of the time.
 $$\text{Cost}_{\text{TP}} = C_I + (1 - E) \times C_R = \$900 + (0.5 \times \$12,000) = \$6,900$$
* **False Positive (FP)**: We send a nurse, but they would have stayed healthy anyway.
 $$\text{Cost}_{\text{FP}} = C_I = \$900$$
* **False Negative (FN)**: We predict they stay healthy, but they are readmitted.
 $$\text{Cost}_{\text{FN}} = C_R = \$12,000$$

The script loops through probability cutoffs to locate the **optimal business threshold** where total organizational cost is minimized.

---

## Outputs & Insights (Generated Automatically)
All outputs are written to the `outputs/` folder:
* [clinical_cost_optimization.png](file:///d:/Projects/DataScience/11_hospital_readmissions/outputs/clinical_cost_optimization.png): Simulated care costs vs. risk thresholds, identifying the optimal home-checkup trigger.
* [clinical_drivers.png](file:///d:/Projects/DataScience/11_hospital_readmissions/outputs/clinical_drivers.png): Highlights the top risk factors driving readmissions (e.g. historical inpatient stays).
* [roc_curve.png](file:///d:/Projects/DataScience/11_hospital_readmissions/outputs/roc_curve.png): ROC-AUC curve showing classification accuracy.
* [clinical_operations_report.txt](file:///d:/Projects/DataScience/11_hospital_readmissions/outputs/clinical_operations_report.txt): Executive audit summarizing total savings, optimal threshold, and clinical drivers.

---

## How to Run
Run the python script to generate patient records, fit the classification model, optimize the threshold, and export the charts:

```bash
python main.py
```
