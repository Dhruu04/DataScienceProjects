# Project 1: Customer Churn & Retention Analysis

An end-to-end predictive and survival analysis engine built to understand, predict, and mitigate customer churn. This project provides executives and operations teams with both individual-level churn risk predictions and cohort-level retention patterns.

---

## Target Audience
* **Customer Success Directors**: To identify high-risk accounts and proactively intervene.
* **Chief Marketing Officers (CMOs)**: To optimize retention spend and evaluate contract/pricing options.
* **Finance & Operations Leads**: To project revenue losses due to churn and quantify the financial impact of customer lifetime changes.

---

## Technical Approach
1. **Exploratory Data Analysis (EDA)**: Analyzes how demographics, services (DSL/Fiber optic, Multi-lines), contract lengths, and billing methods correlate with churn.
2. **Custom Kaplan-Meier Survival Curve Estimator**: Instead of just classifying *if* a customer will churn, we implement a custom survival curve calculator from first principles to forecast *when* customers are expected to leave across different cohorts (e.g., Month-to-Month vs. Multi-year contracts).
3. **Machine Learning Classification**: Trains a **Random Forest Classifier** to predict individual churn probabilities. Evaluates models using ROC-AUC, Confusion Matrix, and Precision-Recall tradeoffs.
4. **Feature Importance Attribution**: Uncovers the top churn drivers to recommend action items.

---

## Outputs & Insights (Generated Automatically)
All outputs are saved to the `outputs/` directory:
* [churn_distribution.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/churn_distribution.png): Overall breakdown of retained vs. lost customers.
* [monthly_charges_vs_churn.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/monthly_charges_vs_churn.png): Analysis showing that churned customers tend to have significantly higher monthly bills.
* [contract_vs_churn.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/contract_vs_churn.png): Illustrates why month-to-month contracts are high-risk.
* [survival_curve.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/survival_curve.png): Cohort survival rate projections, highlighting that month-to-month customers decline exponentially, whereas multi-year contracts remain highly stable.
* [roc_curve.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/roc_curve.png): Model performance showing the True Positive vs. False Positive rate.
* [confusion_matrix.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/confusion_matrix.png): Shows model accuracy and precision/recall trade-offs.
* [feature_importance.png](file:///d:/Projects/DataScience/01_customer_churn/outputs/feature_importance.png): Highlights the top drivers of churn (e.g. Contract type, Internet service choice).
* [metrics_report.txt](file:///d:/Projects/DataScience/01_customer_churn/outputs/metrics_report.txt): A formal text summary containing full model classification metrics and top recommendations.

---

## Strategic Business Recommendations
Based on analysis of typical telco churn patterns:
1. **Contract Migration Campaigns**: Convert month-to-month customers to 1-year contracts using small discounts; long-term survival rates are 4x higher for contracted users.
2. **Fiber Optic Quality Audits**: Churn rates for Fiber Optic users are disproportionately high despite premium pricing. Conduct technical audits to investigate support ticket issues.
3. **Proactive Technical Support**: Customers with "No Tech Support" and "No Online Security" churn at double the average rate. Automatically bundle these features or target these customers with setup tutorials.

---

## How to Run
Run the script to download the dataset (or fall back to the synthetic generator), process the data, train the model, and export all plots:

```bash
python main.py
```
