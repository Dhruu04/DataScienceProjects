# Project 20: Fair Lending Bias Audit & Credit Decisions

A banking compliance and AI ethics analytics engine designed for financial auditors and risk officers. It audits automated credit decisions to detect demographic biases (sex, age) using industry-standard fairness metrics, and applies post-processing threshold adjustments to satisfy HUD/ECOA fair lending regulations.

---

## Target Audience
* **Chief Compliance Officers**: To verify that automated lending algorithms satisfy federal anti-discrimination laws.
* **Risk Management Committees**: To monitor algorithmic bias liabilities in loan portfolio approval pipelines.
* **Regulators & Auditors (HUD/CFPB)**: Who audit banking operations for fair lending compliance.

---

## Technical & Mathematical Approach

### 1. Fairness Metrics Audits
* **Disparate Impact Ratio ($DIR$)**: Measures demographic parity, comparing selection rates between unprivileged (e.g. Female) and privileged (e.g. Male) groups:
 $$DIR = \frac{P(\text{Approved} \mid \text{Unprivileged})}{P(\text{Approved} \mid \text{Privileged})}$$
 * *Regulatory Standard*: HUD and EEOC apply the **four-fifths rule**, which mandates that the selection rate of the protected group must be at least $80\%$ ($DIR \ge 0.8$) of the rate of the privileged group. A ratio below $0.8$ represents illegal disparate impact.
* **Statistical Parity Difference ($SPD$)**: Measures absolute differences:
 $$SPD = P(\text{Approved} \mid \text{Unprivileged}) - P(\text{Approved} \mid \text{Privileged})$$
 * $SPD = 0$: Perfect demographic parity.

### 2. Bias Mitigation (Post-Processing Thresholding)
* Machine learning models reflect historical biases present in the training data. To correct this, the code implements **Threshold Calibration**:
 * Maintains the privileged group threshold at standard $t = 0.50$.
 * Iteratively lowers the threshold for the unprivileged group ($t_{\text{unpriv}} \le 0.50$) until $DIR \ge 0.80$ is satisfied. This mitigates bias without needing retraining or exposing sensitive labels.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [disparate_impact_chart.png](file:///d:/Projects/DataScience/20_banking_fair_lending/outputs/disparate_impact_chart.png): Bar chart comparing baseline classifier disparate impact ratios vs. threshold-calibrated results against the $80\%$ limit.
* [fairness_accuracy_tradeoff.png](file:///d:/Projects/DataScience/20_banking_fair_lending/outputs/fairness_accuracy_tradeoff.png): Compares classification accuracy between standard and fair lending models.
* [compliance_audit_report.txt](file:///d:/Projects/DataScience/20_banking_fair_lending/outputs/compliance_audit_report.txt): The formal fair lending compliance audit detailing group ratios, model parameters, and threshold recommendations.

---

## How to Run
Run the python script to generate credit records, execute the bias audit, run threshold mitigations, and export all plots:

```bash
python main.py
```
