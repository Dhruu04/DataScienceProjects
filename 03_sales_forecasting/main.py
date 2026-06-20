import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Set styles for plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_historical_sales(days=3 * 365):
    """Generates realistic daily store sales data with trend, seasonality, and promotional spikes."""
    np.random.seed(42)
    date_range = pd.date_range(start="2023-01-01", periods=days, freq='D')
    
    # 1. Base trend (linear growth)
    trend = np.linspace(100, 180, days)
    
    # 2. Seasonality (weekly and yearly)
    weekly_season = np.array([1.2, 0.9, 0.8, 0.9, 1.1, 1.4, 1.3]) # high weekend sales
    weekly_factors = np.array([weekly_season[d.dayofweek] for d in date_range])
    
    yearly_factors = 1 + 0.2 * np.sin(2 * np.pi * date_range.dayofyear / 365.25)
    
    # 3. Promotions/Spikes (random events)
    promo_days = np.random.choice(days, size=15, replace=False)
    promotions = np.zeros(days)
    promotions[promo_days] = np.random.uniform(50, 150, size=15)
    
    # 4. Random Noise
    noise = np.random.normal(0, 15, days)
    
    # Combine components multiplicatively + additive promotions
    sales = (trend * weekly_factors * yearly_factors) + promotions + noise
    # Ensure no negative sales
    sales = np.clip(sales, 10, None)
    
    df = pd.DataFrame({'Date': date_range, 'Sales': sales})
    df.set_index('Date', inplace=True)
    return df

def fit_forecast(df, forecast_days=90):
    """Fits Holt-Winters Exponential Smoothing and projects future sales."""
    print("Fitting Holt-Winters Exponential Smoothing model...")
    # Resample to weekly to stabilize forecasts and handle strong seasonality
    weekly_df = df.resample('W').sum()
    
    # Exponential Smoothing with additive trend and multiplicative seasonality
    # Since weekly, seasonal period is 52 weeks
    model = ExponentialSmoothing(
        weekly_df['Sales'], 
        trend='add', 
        seasonal='mul', 
        seasonal_periods=52
    )
    fit_model = model.fit()
    
    # Forecast weeks (90 days ~ 13 weeks)
    forecast_weeks = int(np.ceil(forecast_days / 7))
    forecast_series = fit_model.forecast(forecast_weeks)
    
    # Convert weekly back to estimated daily average for inventory simulations
    daily_avg_sales = df['Sales'].rolling(window=30).mean().iloc[-1]
    daily_std_sales = df['Sales'].std()
    
    return weekly_df, forecast_series, daily_avg_sales, daily_std_sales

def perform_inventory_optimization(daily_avg, daily_std):
    """Calculates Safety Stock, Reorder Point, and Economic Order Quantity (EOQ)."""
    print("Calculating optimal inventory parameters...")
    
    # Assumptions
    lead_time = 7  # 7 days to receive order
    service_level = 0.95  # Z-score = 1.645 (retained 95% service level)
    z_score = 1.645
    
    ordering_cost = 50.0  # Cost per order ($)
    holding_cost_annual = 2.50 # Holding cost per unit per year ($)
    holding_cost_daily = holding_cost_annual / 365
    
    # Calculations
    # Safety Stock (SS) = Z * std_lead_time
    # std_lead_time = daily_std * sqrt(lead_time)
    safety_stock = z_score * daily_std * np.sqrt(lead_time)
    
    # Reorder Point (ROP) = (Daily Avg * Lead Time) + Safety Stock
    reorder_point = (daily_avg * lead_time) + safety_stock
    
    # Economic Order Quantity (EOQ)
    # Annual Demand = Daily Avg * 365
    annual_demand = daily_avg * 365
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_annual)
    
    return {
        'lead_time': lead_time,
        'safety_stock': int(np.ceil(safety_stock)),
        'reorder_point': int(np.ceil(reorder_point)),
        'eoq': int(np.ceil(eoq)),
        'daily_avg': daily_avg,
        'annual_demand': annual_demand,
        'holding_cost_daily': holding_cost_daily
    }

def simulate_inventory(df_historical, forecast_series, params, forecast_days=90):
    """Simulates inventory levels over the forecast period to create a sawtooth graph."""
    print("Running inventory replenishment simulation...")
    
    # Generate daily forecast series by repeating/interpolating weekly forecast
    # We will distribute weekly forecast evenly over the 7 days of the week
    daily_forecasts = []
    for week_sales in forecast_series:
        daily_val = week_sales / 7.0
        daily_forecasts.extend([daily_val] * 7)
    
    # Crop to exactly forecast_days
    daily_forecasts = daily_forecasts[:forecast_days]
    
    # Simulation parameters
    inventory = []
    current_inv = params['reorder_point'] + params['eoq']  # Start with high inventory
    
    rop = params['reorder_point']
    eoq = params['eoq']
    lt = params['lead_time']
    
    pending_orders = [] # list of (arrival_day, quantity)
    stockouts = 0
    orders_placed = 0
    
    for day in range(forecast_days):
        # 1. Process arrivals
        arrived_qty = 0
        pending_orders = [(arr_day, qty) for arr_day, qty in pending_orders if (arr_day != day or (arrived_qty := qty) == 0)]
        current_inv += arrived_qty
        
        # 2. Subtract daily demand (forecasted)
        demand = daily_forecasts[day]
        current_inv -= demand
        
        # 3. Check for stockout
        if current_inv < 0:
            stockouts += 1
            current_inv = 0 # Cannot have negative physical stock
            
        # 4. Check for Reorder Point
        # If inventory + pending inventory <= ROP, place order
        total_pipeline_inv = current_inv + sum(qty for _, qty in pending_orders)
        if total_pipeline_inv <= rop:
            arrival_day = day + lt
            pending_orders.append((arrival_day, eoq))
            orders_placed += 1
            
        inventory.append(current_inv)
        
    return inventory, daily_forecasts, stockouts, orders_placed

def plot_forecast_and_inventory(weekly_df, forecast_series, inventory_levels, params, forecast_days=90):
    """Plot forecasting projections and the inventory replenishment sawtooth curve."""
    # Plot 1: Sales Forecasting
    plt.figure(figsize=(10, 5))
    plt.plot(weekly_df.index[-52:], weekly_df['Sales'].iloc[-52:], label='Historical Sales (Last Year)', color='royalblue', linewidth=2)
    
    # Create dates for forecast
    forecast_dates = pd.date_range(start=weekly_df.index[-1] + pd.Timedelta(weeks=1), periods=len(forecast_series), freq='W')
    plt.plot(forecast_dates, forecast_series, label='Forecast Projection', color='darkorange', linestyle='--', linewidth=2.5)
    
    plt.title('Weekly Sales Forecast (Holt-Winters)')
    plt.xlabel('Date')
    plt.ylabel('Weekly Revenue ($)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'sales_forecast.png'), dpi=300)
    plt.close()
    
    # Plot 2: Inventory Sawtooth replenishment
    timeline = range(1, forecast_days + 1)
    plt.figure(figsize=(12, 6))
    
    plt.plot(timeline, inventory_levels, label='On-Hand Inventory Level', color='forestgreen', linewidth=2.5)
    plt.axhline(y=params['reorder_point'], color='crimson', linestyle='--', label=f"Reorder Point (ROP = {params['reorder_point']})")
    plt.axhline(y=params['safety_stock'], color='orange', linestyle=':', label=f"Safety Stock (SS = {params['safety_stock']})")
    
    plt.title('90-Day Daily Inventory Simulation (Replenishment Sawtooth)')
    plt.xlabel('Simulated Days')
    plt.ylabel('Units in Stock')
    plt.ylim(0, max(inventory_levels) * 1.15)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'inventory_replenishment.png'), dpi=300)
    plt.close()

def save_report(params, stockouts, orders_placed, forecast_days):
    """Outputs the operations text report."""
    with open(os.path.join(OUTPUT_DIR, 'operations_report.txt'), 'w') as f:
        f.write("=== Supply Chain & Inventory Optimization Report ===\n\n")
        f.write(f"Average Daily Demand: {params['daily_avg']:.2f} units\n")
        f.write(f"Estimated Annualized Demand: {params['annual_demand']:.2f} units\n\n")
        f.write("--- Optimized Stock Parameters ---\n")
        f.write(f"1. Safety Stock (SS): {params['safety_stock']} units\n")
        f.write("   - Ensures 95% protection against demand variance during lead time.\n")
        f.write(f"2. Reorder Point (ROP): {params['reorder_point']} units\n")
        f.write(f"   - Place an order of size EOQ when inventory drops to or below this level.\n")
        f.write(f"3. Economic Order Quantity (EOQ): {params['eoq']} units\n")
        f.write("   - Mathematically balances ordering costs ($50/order) and holding costs ($2.50/unit/year).\n\n")
        f.write("--- Simulation Diagnostics (90-Day Horizon) ---\n")
        f.write(f"- Simulated Window: {forecast_days} days\n")
        f.write(f"- Replenishment Orders Placed: {orders_placed}\n")
        f.write(f"- Stockout Days: {stockouts} days\n")
        f.write(f"- Service Level Achieved: {((forecast_days - stockouts) / forecast_days) * 100:.1f}%\n")
        
    print("Operations report saved successfully.")

if __name__ == "__main__":
    df_sales = generate_historical_sales()
    weekly_df, forecast_series, daily_avg, daily_std = fit_forecast(df_sales)
    params = perform_inventory_optimization(daily_avg, daily_std)
    inventory_levels, daily_forecasts, stockouts, orders_placed = simulate_inventory(df_sales, forecast_series, params)
    plot_forecast_and_inventory(weekly_df, forecast_series, inventory_levels, params)
    save_report(params, stockouts, orders_placed, 90)
    print("Project 3 processing completed successfully!")
