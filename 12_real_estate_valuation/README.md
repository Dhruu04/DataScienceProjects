# Project 12: Property Valuation & Investment Modeler

A real estate valuation and financial projection engine designed for investors and appraisers. It trains a regularized Ridge Regression model on housing physical attributes, calculates standardized price coefficients (price drivers), and simulates a 5-year capital appreciation curve for property assets across different neighborhoods.

---

## Target Audience
* **Real Estate Investors & Fund Managers**: To estimate property acquisition yields and model portfolio appreciation values.
* **Property Appraisers**: To quickly calculate baseline valuations using standardized feature weights.
* **Mortgage Underwriters**: To check values against market trends and evaluate collateral risks.

---

## Technical & Mathematical Approach

### 1. Property Valuation (Regularized Ridge Regression)
* Standardizes numeric features (Lot Area, Year Built, Rooms) using a `StandardScaler`.
* Applies L2 weight decay regularized regression to prevent collinearity issues (e.g. Lot Area and Bedrooms are highly correlated). The model solves:
 $$\min_{w} \left( \|y - Xw\|^2_2 + \alpha \|w\|^2_2 \right)$$
 Where $\alpha$ is tuned via 100-step logarithmic cross-validation (`RidgeCV`).

### 2. Standardized Coefficients (Price Drivers)
* Because features are standardized, the resulting weights ($w_i$) directly reflect the relative dollar impact of moving a feature by one standard deviation. This maps the relative value of a bathroom vs. overall construction quality.

### 3. Capital Gains Projection
* Applies location-specific Compound Annual Growth Rates (CAGR) to project future valuations:
 $$V_t = V_0 \times (1 + r)^t$$
 Where $V_0$ is the current model prediction and $r$ is the neighborhood appreciation rate (e.g. Waterfront at $6.5\%$, Suburbs at $3.8\%$).

---

## Outputs & Insights (Generated Automatically)
All visualizations and mathematical reports are saved in the `outputs/` folder:
* [house_price_fit.png](file:///d:/Projects/DataScience/12_real_estate_valuation/outputs/house_price_fit.png): Scatter plot comparing actual prices vs. model predictions, overlayed with a 45-degree perfect-fit line.
* [feature_coefficients.png](file:///d:/Projects/DataScience/12_real_estate_valuation/outputs/feature_coefficients.png): Standardized coefficient chart displaying positive/negative dollar impacts of property attributes.
* [capital_gains_forecast.png](file:///d:/Projects/DataScience/12_real_estate_valuation/outputs/capital_gains_forecast.png): 5-year compounding value curves per neighborhood cohort.
* [real_estate_valuation_report.txt](file:///d:/Projects/DataScience/12_real_estate_valuation/outputs/real_estate_valuation_report.txt): Summarizes R2, MAE, and RMSE metrics, and outlines key remodeling and location investment yields.

---

## How to Run
Run the python script to generate property records, fit the Ridge regression model, project capital gains, and export all plots:

```bash
python main.py
```
