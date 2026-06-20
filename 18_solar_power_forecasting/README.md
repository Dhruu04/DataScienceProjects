# Project 18: Solar Power Generation & Weather Forecaster

A physics-informed forecasting engine designed for solar power grid operators and energy traders. It models solar panel thermal efficiency decay, applies cloud-cover weather transformations, trains a **Random Forest Regressor** to project power output, and maps solar generation dependencies.

---

## Target Audience
* **Solar Power Grid Operators**: To manage battery storage requirements and maintain grid stability.
* **Energy Traders & Clean Tech Analysts**: To forecast wholesale solar power outputs and optimize market trading positions.
* **Microgrid Managers**: To balance load distribution between local solar generation and auxiliary power backup.

---

## Technical & Mathematical Approach

### 1. Panel Physics & Thermal Decay Simulation
* Solar panel efficiency drops as cell temperature rises.
* The model simulates effective solar generation output by integrating **temperature-based cell efficiency decay** (reference at $25^\circ\text{C}$):
 $$\eta_{\text{effective}} = \eta_{\text{base}} \times \left(1 - \gamma \times \max(0, T_{\text{cell}} - 25)\right)$$
 Where $\eta_{\text{base}} = 20\%$ is the PV panel efficiency, $T_{\text{cell}}$ is the temperature, and $\gamma = 0.4\%/^\circ\text{C}$ is the temperature coefficient.
* **Cloud Cover Dampening**: Models irradiance loss due to cloud cover attenuation factors.

### 2. Random Forest Generation Forecasting
* Trains a **Random Forest Regressor** to map weather input vectors (Cloud Cover, Temperature, Irradiance, Humidity) to solar energy outputs (in kWh). This regression handles the non-linear weather interaction terms natively.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [actual_vs_forecasted_generation.png](file:///d:/Projects/DataScience/18_solar_power_forecasting/outputs/actual_vs_forecasted_generation.png): Time-series overlay comparing 60 days of actual vs. predicted daily energy yields.
* [weather_correlation_matrix.png](file:///d:/Projects/DataScience/18_solar_power_forecasting/outputs/weather_correlation_matrix.png): Heatmap correlation matrix displaying physical relationships (e.g. humidity vs. irradiance).
* [solar_generation_report.txt](file:///d:/Projects/DataScience/18_solar_power_forecasting/outputs/solar_generation_report.txt): The formal energy audit report summarizing forecast accuracy ($R^2$, MAE), thermal decay limits, and storage recommendations.

---

## How to Run
Run the python script to generate plant weather logs, execute the Random Forest forecaster, and export the charts:

```bash
python main.py
```
