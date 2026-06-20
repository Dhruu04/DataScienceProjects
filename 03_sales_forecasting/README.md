# Project 3: Sales Forecasting & Inventory Optimization

A decision-support system that combines time-series sales forecasting with classical operations research to optimize retail inventory levels. By predicting demand patterns and balancing stocking costs, this project helps operations teams prevent stockouts while reducing capital tied up in warehousing.

---

## Target Audience
* **Supply Chain & Operations Managers**: To set systematic reorder levels and automate inventory replenishment cycles.
* **Retail Store Managers**: To align stock levels with local daily demand patterns.
* **Finance Officers / Procurement Leads**: To lower inventory holding costs and calculate optimal batch order sizes.

---

## Technical & Mathematical Approach

### 1. Sales Forecasting
* Uses **Holt-Winters Exponential Smoothing** (additive trend, multiplicative seasonality) fitted on weekly resampled retail revenue.
* Projects sales demand over a future 90-day horizon, capturing weekly shopping peaks and annual seasonal trends.

### 2. Inventory Optimization Parameters
* **Safety Stock ($SS$)**: Calculated using:
 $$SS = Z \times \sigma_{\text{demand}} \times \sqrt{L}$$
 Where $Z = 1.645$ (for a $95\%$ service level), $\sigma_{\text{demand}}$ is the daily standard deviation, and $L = 7$ days is the lead time.
* **Reorder Point ($ROP$)**: The critical trigger level to place an order:
 $$ROP = (d_{\text{avg}} \times L) + SS$$
 Where $d_{\text{avg}}$ is the average daily demand.
* **Economic Order Quantity ($EOQ$)**: The optimal order size that minimizes annual ordering costs ($S$) and holding costs ($H$):
 $$EOQ = \sqrt{\frac{2 \times D \times S}{H}}$$
 Where $D$ is the annualized demand.

### 3. Sawtooth Replenishment Simulation
* Performs a day-by-day simulated timeline over the 90-day forecast, tracking sales drawdowns, order triggers, delivery lags, and service levels.

---

## Outputs & Insights (Generated Automatically)
All visualizations and mathematical reports are saved in the `outputs/` folder:
* [sales_forecast.png](file:///d:/Projects/DataScience/03_sales_forecasting/outputs/sales_forecast.png): Renders the historical sales overlayed with the Holt-Winters weekly projection.
* [inventory_replenishment.png](file:///d:/Projects/DataScience/03_sales_forecasting/outputs/inventory_replenishment.png): Displays the classic "sawtooth" inventory simulation, highlighting safety stock bounds, reorder point triggers, and order arrivals.
* [operations_report.txt](file:///d:/Projects/DataScience/03_sales_forecasting/outputs/operations_report.txt): Summarizes the calculated ROP, SS, and EOQ values and evaluates simulation metrics (e.g. stockout rates and orders placed).

---

## How to Run
Run the python script to generate historical sales data, fit the exponential smoothing model, run the inventory simulation, and output the charts:

```bash
python main.py
```
