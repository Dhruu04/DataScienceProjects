import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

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

def generate_solar_weather_data(days=730):
    """Generates daily solar generation logs incorporating physical temperature-efficiency decay."""
    np.random.seed(42)
    
    date_range = pd.date_range(start="2024-01-01", periods=days, freq='D')
    
    # 1. Weather variables
    # Irradiance (W/m2) has yearly seasonality
    base_irradiance = 450.0
    yearly_season = 200.0 * np.sin(2 * np.pi * date_range.dayofyear / 365.25)
    irradiance = base_irradiance + yearly_season + np.random.normal(0, 30.0, size=days)
    irradiance = np.clip(irradiance, 50.0, 800.0)
    
    # Cloud Cover (0-100%) - high cloud cover reduces irradiance
    cloud_cover = np.random.uniform(0.0, 100.0, size=days)
    adjusted_irradiance = irradiance * (1.0 - 0.007 * cloud_cover)
    
    # Temperature (Celsius) - correlated with irradiance
    temp = 15.0 + 15.0 * (adjusted_irradiance / 800.0) + np.random.normal(0, 3.0, size=days)
    
    # Humidity (%) - negatively correlated with irradiance
    humidity = 90.0 - 50.0 * (adjusted_irradiance / 800.0) + np.random.normal(0, 5.0, size=days)
    humidity = np.clip(humidity, 10.0, 100.0)
    
    # 2. Solar panel physics parameters
    panel_area = 50.0       # square meters of PV panels
    base_efficiency = 0.20 # 20% standard efficiency
    
    # Thermal decay: Panels lose 0.4% efficiency per degree C above 25C reference
    thermal_loss = np.where(temp > 25.0, 0.004 * (temp - 25.0), 0.0)
    effective_efficiency = base_efficiency * (1.0 - thermal_loss)
    
    # Power Generation (kWh) = Irradiance * Area * Efficiency / 1000 (convert W to kW)
    # Add random grid inverter loss noise
    noise = np.random.normal(0, 0.5, size=days)
    generation = (adjusted_irradiance * panel_area * effective_efficiency / 10.0) + noise
    generation = np.clip(generation, 0.0, None)
    
    df = pd.DataFrame({
        'Date': date_range,
        'CloudCover': cloud_cover,
        'Temperature': temp,
        'Irradiance': adjusted_irradiance,
        'Humidity': humidity,
        'SolarGeneration': generation
    })
    df.set_index('Date', inplace=True)
    return df

def train_and_forecast(df):
    """Trains a Random Forest Regressor to forecast daily solar generation output."""
    print("Training Random Forest weather-to-generation solar forecaster...")
    
    X = df[['CloudCover', 'Temperature', 'Irradiance', 'Humidity']]
    y = df['SolarGeneration']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    rf = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    return rf, X_train, X_test, y_train, y_test, y_pred

def plot_and_save(df, X_test, y_test, y_pred):
    """Generates actual vs forecasted plots and weather correlation matrix heatmaps."""
    # Plot 1: Actual vs Forecasted Timeline (subset of 60 days for visual clarity)
    plt.figure(figsize=(10, 5))
    timeline = range(1, 61)
    plt.plot(timeline, y_test.iloc[:60], label='Actual Daily Power (kWh)', color='royalblue', marker='o', linewidth=2)
    plt.plot(timeline, y_pred[:60], label='Forecasted Daily Power (kWh)', color='darkorange', linestyle='--', marker='s', linewidth=2)
    plt.title('60-Day Solar Generation Forecast vs. Actual Output')
    plt.xlabel('Days')
    plt.ylabel('Solar Energy Output (kWh)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'actual_vs_forecasted_generation.png'), dpi=300)
    plt.close()
    
    # Plot 2: Correlation matrix
    corr = df.corr()
    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='YlGnBu')
    plt.title('Solar Weather Generation Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'weather_correlation_matrix.png'), dpi=300)
    plt.close()
    
    # Performance metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    
    # Save Report
    with open(os.path.join(OUTPUT_DIR, 'solar_generation_report.txt'), 'w') as f:
        f.write("=== Clean Energy Analytics: Solar Generation Forecast ===\n\n")
        f.write("--- Model Accuracy Diagnostics ---\n")
        f.write(f"- Forecast Coefficient of Determination (R2): {r2:.4f}\n")
        f.write(f"- Mean Absolute Forecast Error (MAE): {mae:.2f} kWh\n")
        f.write(f"- Root Mean Squared Forecast Error (RMSE): {rmse:.2f} kWh\n\n")
        
        f.write("--- Core Clean Energy Insights ---\n")
        f.write("1. High Temperature Efficiency Decay: The correlation heatmap reveals that while higher\n")
        f.write("   temperature matches high solar generation, the efficiency of PV panels begins to decay\n")
        f.write("   due to thermal resistance above 25C. Keep panels ventilated or consider cooling solutions.\n")
        f.write("2. Weather Dependency: Irradiance and Cloud Cover are the primary indicators of energy feed.\n")
        f.write("   Using this Random Forest predictor, grid operators can anticipate power swings to manage storage.\n")
        
    print("Clean energy solar forecasts generated successfully.")

if __name__ == "__main__":
    df = generate_solar_weather_data()
    model, X_train, X_test, y_train, y_test, y_pred = train_and_forecast(df)
    plot_and_save(df, X_test, y_test, y_pred)
    print("Project 18 completed successfully!")
