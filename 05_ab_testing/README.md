# Project 5: A/B Testing & Conversion Rate Optimization (CRO)

A rigorous statistical decision-making engine designed to evaluate web product A/B test logs. The project calculates whether a proposed layout or flow change (Treatment) generates a statistically significant lift in user conversions and engagement compared to the current baseline (Control).

---

## Target Audience
* **Product Managers**: To make data-backed product release decisions ("ship it" vs. "roll it back").
* **Growth Marketers**: To measure landing page copy conversion lifts and optimize marketing funnels.
* **UX/UI Designers**: To validate that design modifications improve user engagement (session length).

---

## Technical & Statistical Approach

### 1. Frequentist Hypothesis Testing
* **Proportion Z-Test**: Computes the significance of binary conversion rate lifts ($p_{\text{Control}}$ vs. $p_{\text{Treatment}}$).
* **Chi-Square Independence Test**: Checks if conversion outcomes are independent of the assigned user group.
* **Welch's T-Test**: Analyzes engagement differences by checking if mean session lengths ($\mu_{\text{Control}}$ vs. $\mu_{\text{Treatment}}$) differ significantly without assuming equal variances.

### 2. Bootstrap Resampling (Non-Parametric Estimation)
* Performs $3,000$ iterations of random resampling with replacement to construct the empirical probability distribution of the conversion rate difference and map out the exact $95\%$ confidence interval bounds.

### 3. Power Analysis & Planning
* Estimates the sample size requirement to achieve a target statistical power ($1 - \beta = 80\%$) at a significance level ($\alpha = 0.05$) for a specific Minimum Detectable Effect (MDE). Plots the power curve.

---

## Outputs & Insights (Generated Automatically)
All visualizations and mathematical reports are saved in the `outputs/` folder:
* [conversion_rates.png](file:///d:/Projects/DataScience/05_ab_testing/outputs/conversion_rates.png): Bar chart comparing Control vs. Treatment conversions with $95\%$ confidence interval error bars.
* [bootstrap_distributions.png](file:///d:/Projects/DataScience/05_ab_testing/outputs/bootstrap_distributions.png): Empirical probability distribution curve showing the lift margin and confidence bounds.
* [power_analysis.png](file:///d:/Projects/DataScience/05_ab_testing/outputs/power_analysis.png): Visual power curve plotting sample size limits for experiment design.
* [ab_test_report.txt](file:///d:/Projects/DataScience/05_ab_testing/outputs/ab_test_report.txt): The formal statistical sign-off report summarizing p-values, lifts, sample parameters, and recommendation.

---

## How to Run
Run the python script to simulate test logs, run the hypothesis testing algorithms, and export all results:

```bash
python main.py
```
