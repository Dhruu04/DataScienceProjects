# Project 8: Customer Lifetime Value (CLV) Projections

A financial modeling and predictive analytics engine that aggregates transactional sales logs and projects individual and cohort-level Customer Lifetime Value (CLV) over a 12-month horizon. It calculates individual purchase rates, dropout probabilities, and aligns predictions with acquisition budgets (LTV:CAC).

---

## Target Audience
* **Chief Financial Officers (CFOs)**: To project future cash flows, establish customer value assets on balance sheets, and set company-wide acquisition budget caps.
* **Marketing Finance Analysts**: To optimize Customer Acquisition Cost (CAC) spending ratios across acquisition channels.
* **Growth Investors / Venture Capitalists**: To audit unit economics, check cohort health, and measure customer compounding metrics.

---

## Technical & Mathematical Approach

### 1. Customer Level Aggregation
Aggregates invoice transaction logs to calculate customer dimensions:
* **Frequency ($x$)**: Number of repeat transactions.
* **Recency ($t_x$)**: Time duration between the first and last recorded purchase.
* **Age ($T$)**: Elapsed time between the customer's first purchase and the current observation end date.

### 2. Probability of Activity & Expected Transactions
Uses custom formulations inspired by BG/NBD probability models:
* **Probability of Activity ($P(\text{Active})$)**: Measures likelihood that the customer hasn't churned, based on how recently they bought relative to their total lifespan, smoothed by frequency:
 $$P(\text{Active}) = \left( \frac{t_x + 1}{T + 2} \right)^{\frac{1}{x + 1}}$$
* **Historical Daily Purchase Rate ($r$)**:
 $$r = \frac{x}{t_x} \quad (\text{for } t_x > 0) \quad \text{else} \quad r = \frac{1}{T + 1}$$
* **Expected Future Transactions ($E[Y(t)]$ over future period $t$)**:
 $$E[Y(t)] = r \times t \times P(\text{Active})$$

### 3. Financial CLV Projection
Projects gross margin contributions:
$$\text{CLV}_t = E[Y(t)] \times \text{AOV} \times \text{Gross Margin}$$
Where $\text{AOV}$ is the Average Order Value and Gross Margin is set to $35\%$.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [recency_frequency_grid.png](file:///d:/Projects/DataScience/08_clv_prediction/outputs/recency_frequency_grid.png): Heatmap showing expected customer transaction volume grouped by historical recency and frequency, illustrating customer value concentrations.
* [clv_cohort_projections.png](file:///d:/Projects/DataScience/08_clv_prediction/outputs/clv_cohort_projections.png): Cumulative cohort value curves showing historical spend and future value growth over 12 months.
* [clv_financial_report.txt](file:///d:/Projects/DataScience/08_clv_prediction/outputs/clv_financial_report.txt): The formal financial report containing cohort stats, AOV averages, and CAC spending limits (e.g. $3:1$ LTV:CAC limit).

---

## How to Run
Run the python script to build transaction logs, calculate the CLV model, and export all assets:

```bash
python main.py
```
