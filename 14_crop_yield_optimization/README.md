# Project 14: Crop Yield & Soil Nutrient Optimizer

A physics-informed data science application designed for large-scale farming and agronomists. It fits a quadratic regression model to simulate crop yield responses to Nitrogen applications, solves for the optimal fertilizer point, and trains a Random Forest Classifier to identify soil categories based on N-P-K nutrient profiles.

---

## Target Audience
* **Large-Scale Farm Operators**: To minimize fertilizer procurement costs while maximizing total crop yield.
* **Agronomists & Crop Advisors**: To design localized, data-driven soil fertilization protocols.
* **Environmental Regulators**: To prevent chemical runoff by establishing scientific fertilizer application limits.

---

## Technical & Mathematical Approach

### 1. Quadratic Crop Yield Optimization
* Standard linear regression fails to model fertilizer response, as crop yields eventually decline due to nutrient toxicity/burn. 
* Fits a **2nd-degree Polynomial Regression** model on Nitrogen application ($N$):
 $$Y = \beta_0 + \beta_1 N + \beta_2 N^2 + \epsilon$$
* Where $\beta_2 < 0$, yielding a downward-facing parabola.
* Solves for the **optimal fertilizer level ($N^*$)** by finding the vertex of the curve (setting the derivative to zero):
 $$\frac{dY}{dN} = \beta_1 + 2 \beta_2 N = 0 \implies N^* = -\frac{\beta_1}{2 \beta_2}$$

### 2. Nutrient-Based Soil Classification
* Trains a **Random Forest Classifier** to map nutrient content signatures (Nitrogen, Phosphorus, Potassium ratios) to soil classifications (Clay, Loam, Sandy). This validates if nutrient concentrations match the retention profile of each soil type.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [fertilizer_response.png](file:///d:/Projects/DataScience/14_crop_yield_optimization/outputs/fertilizer_response.png): Parabolic crop yield response curve vs. Nitrogen levels, highlighting the optimal fertilizer vertex.
* [soil_classification_matrix.png](file:///d:/Projects/DataScience/14_crop_yield_optimization/outputs/soil_classification_matrix.png): Heatmap confusion matrix for the soil classifier.
* [agronomy_operations_report.txt](file:///d:/Projects/DataScience/14_crop_yield_optimization/outputs/agronomy_operations_report.txt): The formal agronomy audit summarizing optimal chemical applications, expected max yields, and soil classifier performance metrics.

---

## How to Run
Run the python script to generate farm records, fit the quadratic model, run the soil classifier, and export all plots:

```bash
python main.py
```
