# Project 6: People Analytics & Employee Attrition Prediction

An HR analytics and decision tool that predicts employee attrition and uses a cost-benefit utility matrix to optimize employee retention spend. Instead of optimizing for standard mathematical thresholds ($t=0.5$), this project optimizes for organizational bottom-line costs, finding the probability threshold that yields the highest financial return.

---

## Target Audience
* **Chief People Officers (CPOs) & HR Directors**: To implement data-driven employee retention programs and predict replacement budget requirements.
* **Department Managers**: To monitor turnover indicators and design balanced team structures.
* **Chief Financial Officers (CFOs)**: To measure the return on investment (ROI) of HR intervention budgets.

---

## Technical & Economic Approach

### 1. Turnover Driver Classification
* Trains a **Random Forest Classifier** to calculate individual turnover probability based on standard factors (Age, Overtime, Income, Satisfaction, Distance from Home).

### 2. Business Cost-Benefit Optimization
Standard models evaluate predictions at a $50\%$ probability threshold ($t=0.50$). However, HR interventions are asymmetrical in cost:
* **Cost of Attrition ($C_A$)**: Replacing a departing employee costs approximately $\$15,000$ (recruitment, onboarding, productivity lag).
* **Cost of Intervention ($C_I$)**: Proactive retention efforts (bonuses, training, salary adjustments) cost approximately $\$3,000$.
* **Intervention Success Rate ($SR$)**: Estimated at $60\%$.

#### Utility Equations per Outcome:
* **True Positive (TP)**: We predict an employee will leave and intervene. They stay $60\%$ of the time.
 $$\text{Cost}_{\text{TP}} = C_I + (1 - SR) \times C_A = \$3,000 + (0.4 \times \$15,000) = \$9,000$$
* **False Positive (FP)**: We intervene, but the employee was planning to stay.
 $$\text{Cost}_{\text{FP}} = C_I = \$3,000$$
* **False Negative (FN)**: We predict they stay, but they leave.
 $$\text{Cost}_{\text{FN}} = C_A = \$15,000$$
* **True Negative (TN)**: We predict they stay, and they stay.
 $$\text{Cost}_{\text{TN}} = \$0$$

The code simulates all thresholds $t \in [0, 1]$ to locate the **business-optimal threshold** that minimizes the total cost.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [retention_cost_optimization.png](file:///d:/Projects/DataScience/06_employee_attrition/outputs/retention_cost_optimization.png): Plots simulated organization costs against intervention thresholds, identifying the exact threshold that maximizes cost savings.
* [feature_importance.png](file:///d:/Projects/DataScience/06_employee_attrition/outputs/feature_importance.png): Identifies the top drivers of employee turnover (e.g. Overtime, Monthly Income).
* [roc_curve.png](file:///d:/Projects/DataScience/06_employee_attrition/outputs/roc_curve.png): ROC-AUC curve measuring model predictive accuracy.
* [hr_analytics_report.txt](file:///d:/Projects/DataScience/06_employee_attrition/outputs/hr_analytics_report.txt): Summarizes turnover statistics, optimal intervention threshold, and net dollar savings.

---

## How to Run
Run the python script to download the attrition logs, fit the classification model, optimize the threshold, and export the charts:

```bash
python main.py
```
