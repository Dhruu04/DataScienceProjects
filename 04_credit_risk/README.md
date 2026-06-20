# Project 4: Credit Risk Scoring & Default Prediction

An industry-standard credit scorecard modeling engine. It takes applicant credit histories, applies Weight of Evidence (WoE) and Information Value (IV) transformations, trains a calibrated Logistic Regression model, and converts model coefficients into a human-readable points scorecard used by lending officers and risk committees.

---

## Target Audience
* **Credit Risk Committees**: To set overall portfolio risk tolerances and minimum cutoff score policies.
* **Loan Underwriters & Credit Officers**: To evaluate applicant scorecards and instantly approve or deny credit applications.
* **Financial Regulators**: Who require transparent, interpretable, non-black-box models (explainable Logistic Regression) for lending decisions.

---

## Technical & Mathematical Approach

### 1. Weight of Evidence (WoE) & Information Value (IV)
* Discretizes continuous parameters (Age, Duration, Credit Amount) into bins.
* For each feature value $i$, calculates the strength of evidence ($WoE_i$) pointing towards default:
 $$WoE_i = \ln \left( \frac{\% \text{ Non-Defaults}_i}{\% \text{ Defaults}_i} \right)$$
* Measures the predictive power of each feature using Information Value ($IV$):
 $$IV = \sum_{i} \left( \% \text{ Non-Defaults}_i - \% \text{ Defaults}_i \right) \times WoE_i$$
 * $IV < 0.02$: Weak predictor
 * $0.02 \le IV < 0.1$: Medium predictor
 * $0.1 \le IV < 0.3$: Strong predictor
 * $IV \ge 0.3$: Very strong predictor

### 2. Credit Scorecard Scaling
* Converts Logistic Regression log-odds into integer points using scaling factors:
 $$\text{Factor} = \frac{\text{PDO}}{\ln(2)}$$
 $$\text{Offset} = \text{TargetScore} - \left( \text{Factor} \times \ln(\text{TargetOdds}) \right)$$
 * *Calibration Target*: A score of 600 represents 50:1 odds of non-default, and the odds double for every 20-point increase in score (PDO = 20).

### 3. Kolmogorov-Smirnov (KS) Statistic
* Measures the model's ability to separate good and bad borrowers, identifying the maximum vertical difference between the cumulative distributions of defaults vs. non-defaults.

---

## Outputs & Insights (Generated Automatically)
All outputs are written to the `outputs/` folder:
* [iv_chart.png](file:///d:/Projects/DataScience/04_credit_risk/outputs/iv_chart.png): Bar chart highlighting the predictive strength (IV) of each input feature.
* [performance_curves.png](file:///d:/Projects/DataScience/04_credit_risk/outputs/performance_curves.png): ROC-AUC and Precision-Recall evaluation charts.
* [ks_statistic.png](file:///d:/Projects/DataScience/04_credit_risk/outputs/ks_statistic.png): Cumulative distribution chart showcasing the maximum KS separation threshold.
* [scorecard.txt](file:///d:/Projects/DataScience/04_credit_risk/outputs/scorecard.txt): The final calibrated scorecard matrix mapping applicant demographics/financials to points.

---

## How to Run
Run the python script to download the applicant dataset, calculate WoE/IV, train the scorecard model, and export all assets:

```bash
python main.py
```
