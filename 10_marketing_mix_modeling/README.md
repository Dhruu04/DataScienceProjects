# Project 10: Marketing Mix Modeling (MMM) & Attribution

A marketing attribution and budget optimization engine designed to measure the revenue return on investment (ROI) of marketing media channels (TV, Radio, Social Media) and reallocate spending to maximize sales conversions under budget constraints.

---

## Target Audience
* **Chief Marketing Officers (CMOs)**: To understand channel ROI performance and justify marketing expenditures.
* **Marketing Finance Leads / CFOs**: To allocate capital efficiently across media buy options.
* **Brand & Acquisition Managers**: To track marketing decay (adstock) timelines and plan media campaign flighting.

---

## Technical & Mathematical Approach

### 1. Adstock Carryover Effect (Decay Filter)
Marketing spends have delayed, decaying effects over subsequent weeks. For any media spend $X_t$, the adstocked value is calculated recursively:
$$\text{Adstock}(X_t, \theta) = X_t + \theta \times \text{Adstock}(X_{t-1}, \theta)$$
Where $\theta \in [0.1, 0.8]$ is the retention rate (decay parameter) representing memory effects.

### 2. Diminishing Returns (Log-Saturation Curve)
Reflects media saturation limits:
$$\text{Saturation}(X_t) = \ln(X_t + 1.0)$$
Fits a linear regression model:
$$\text{Sales}_t = \beta_0 + \sum_{c} \beta_c \times \text{Saturation}(\text{Adstock}(X_{c,t}, \theta_c)) + \epsilon_t$$
Where $\beta_0$ represents baseline sales, and $\beta_c$ represent channel coefficients.

### 3. SLSQP Budget Optimization Solver
Uses the Sequential Least Squares Programming (SLSQP) algorithm via `scipy.optimize` to reallocate a fixed weekly budget ($B$) across channels to maximize expected sales, subject to constraints:
* **Constraint**:
 $$\sum_{c} X_c \le B$$
* **Bounds**:
 $$1.0 \le X_c \le 20.0 \quad \text{(in thousands of dollars)}$$

---

## Outputs & Insights (Generated Automatically)
All visualizations and mathematical reports are saved in the `outputs/` folder:
* [actual_vs_predicted_sales.png](file:///d:/Projects/DataScience/10_marketing_mix_modeling/outputs/actual_vs_predicted_sales.png): Overlay line chart of the historical sales against the fitted regression prediction.
* [channel_contributions.png](file:///d:/Projects/DataScience/10_marketing_mix_modeling/outputs/channel_contributions.png): Pie chart detailing the attributed revenue share of each marketing channel.
* [budget_optimization.png](file:///d:/Projects/DataScience/10_marketing_mix_modeling/outputs/budget_optimization.png): Side-by-side bar chart comparison showing the optimized budget reallocation vs. historical allocations.
* [mmm_report.txt](file:///d:/Projects/DataScience/10_marketing_mix_modeling/outputs/mmm_report.txt): Summarizes calculated channel ROIs, share percentages, and expected sales lifts under the optimized budget.

---

## How to Run
Run the python script to generate media spends, run the regression grid search, solve the optimization, and export all plots:

```bash
python main.py
```
