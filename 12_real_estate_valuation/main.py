import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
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

def generate_housing_data(num_properties=1000):
    """Generates realistic housing properties data with neighborhood premiums."""
    np.random.seed(42)
    
    neighborhoods = ["Waterfront", "Downtown", "Suburbs", "Industrial"]
    neighborhood_probs = [0.15, 0.25, 0.45, 0.15]
    
    data = []
    for i in range(num_properties):
        lot_area = int(np.random.gamma(15, 300)) # ~4500 sqft average
        bedrooms = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.3, 0.4, 0.15, 0.05])
        bathrooms = np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0], p=[0.2, 0.2, 0.4, 0.1, 0.1])
        year_built = np.random.randint(1950, 2026)
        garage_cars = np.random.choice([0, 1, 2, 3], p=[0.15, 0.45, 0.35, 0.05])
        overall_qual = np.random.choice([3, 4, 5, 6, 7, 8, 9, 10], p=[0.05, 0.1, 0.3, 0.25, 0.15, 0.1, 0.03, 0.02])
        
        neighborhood = np.random.choice(neighborhoods, p=neighborhood_probs)
        
        # Valuation math (linear baseline + interaction premiums)
        base_price = 50000.0
        base_price += lot_area * 35.0
        base_price += bedrooms * 25000.0
        base_price += bathrooms * 15000.0
        base_price += (year_built - 1950) * 1500.0
        base_price += garage_cars * 12000.0
        base_price += (overall_qual - 5) * 45000.0
        
        # Neighborhood factors
        if neighborhood == "Waterfront":
            base_price += 150000.0
        elif neighborhood == "Downtown":
            base_price += 80000.0
        elif neighborhood == "Suburbs":
            base_price += 30000.0
        else: # Industrial
            base_price -= 25000.0
            
        # Add random variance (market negotiations)
        noise = np.random.normal(0, 15000.0)
        final_price = round(base_price + noise, 2)
        
        data.append([
            lot_area, bedrooms, bathrooms, year_built, garage_cars, overall_qual, neighborhood, final_price
        ])
        
    cols = ["LotArea", "Bedrooms", "Bathrooms", "YearBuilt", "GarageCars", "OverallQual", "Neighborhood", "SalePrice"]
    return pd.DataFrame(data, columns=cols)

def preprocess_and_fit(df):
    """Encodes categoricals, scales features, and fits RidgeCV regression."""
    print("Preprocessing housing dataset and fitting Ridge Regression...")
    df_model = df.copy()
    
    # One-hot encode neighborhood
    df_model = pd.get_dummies(df_model, columns=["Neighborhood"], drop_first=True)
    
    # Ensure boolean columns are converted to 1/0
    for col in df_model.columns:
        if df_model[col].dtype == 'bool':
            df_model[col] = df_model[col].astype(int)
            
    X = df_model.drop(columns=["SalePrice"])
    y = df_model["SalePrice"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    # Standard scale variables for fair coefficient evaluation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ridge cross validation to select best alpha penalty
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 100))
    ridge.fit(X_train_scaled, y_train)
    
    y_pred = ridge.predict(X_test_scaled)
    
    return ridge, scaler, X_train, X_test, y_train, y_test, y_pred, X.columns

def forecast_capital_gains(model, scaler, feature_names):
    """Simulates a 5-year capital appreciation projection for representative property archetypes."""
    print("Running 5-year investment appreciation model...")
    # Neighborhood annual appreciation rate assumptions:
    # Waterfront: 6.5%, Downtown: 5.0%, Suburbs: 3.8%, Industrial: 2.0%
    appreciation_rates = {
        "Waterfront": 0.065,
        "Downtown": 0.050,
        "Suburbs": 0.038,
        "Industrial": 0.020
    }
    
    years = np.arange(0, 6, 1)
    
    plt.figure(figsize=(10, 6))
    
    for nhood, rate in appreciation_rates.items():
        # Build representative house profile robustly
        profile_df = pd.DataFrame(0.0, index=[0], columns=feature_names)
        profile_df["LotArea"] = 5000.0
        profile_df["Bedrooms"] = 3.0
        profile_df["Bathrooms"] = 2.0
        profile_df["YearBuilt"] = 2000.0
        profile_df["GarageCars"] = 2.0
        profile_df["OverallQual"] = 6.0
        
        # Set neighborhood dummy column to 1.0 if it exists (not dropped as first category)
        nhood_col = f"Neighborhood_{nhood}"
        if nhood_col in profile_df.columns:
            profile_df[nhood_col] = 1.0
            
        profile_scaled = scaler.transform(profile_df)
        
        # Predict base valuation
        base_value = model.predict(profile_scaled)[0]
        
        # Project future value
        appreciation_curve = [base_value * ((1 + rate) ** t) for t in years]
        
        plt.plot(years, np.array(appreciation_curve) / 1000.0, marker='s', label=f"{nhood} (Appreciation: {rate*100:.1f}%)", linewidth=2)
        
    plt.title("5-Year Property Capital Appreciation Forecast by Neighborhood")
    plt.xlabel("Years Held")
    plt.ylabel("Projected Property Value ($k)")
    plt.xticks(years)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'capital_gains_forecast.png'), dpi=300)
    plt.close()

def plot_and_save_outputs(model, y_test, y_pred, feature_names):
    """Generates evaluation scatter plot and coefficient weight bar charts."""
    # Plot 1: Actual vs Predicted prices
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test / 1000.0, y_pred / 1000.0, alpha=0.6, color='royalblue', edgecolor='w')
    max_val = max(y_test.max(), y_pred.max()) / 1000.0
    min_val = min(y_test.min(), y_pred.min()) / 1000.0
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2)
    plt.title('Property Valuation Model: Actual vs. Predicted Prices')
    plt.xlabel('Actual Sale Price ($k)')
    plt.ylabel('Model Predicted Price ($k)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'house_price_fit.png'), dpi=300)
    plt.close()
    
    # Plot 2: Scaled Coefficients
    coefs = model.coef_
    indices = np.argsort(np.abs(coefs))[::-1]
    
    plt.figure(figsize=(9, 6))
    sns.barplot(x=coefs[indices], y=feature_names[indices], palette='coolwarm')
    plt.title('Standardized Regression Coefficients (Price Drivers)')
    plt.xlabel('Standardized Weight (Dollar impact per unit deviation)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_coefficients.png'), dpi=300)
    plt.close()
    
    # Compute accuracy scores
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    
    # Write financial report
    with open(os.path.join(OUTPUT_DIR, 'real_estate_valuation_report.txt'), 'w') as f:
        f.write("=== Real Estate Analytics: Valuation & Gains Report ===\n\n")
        f.write("--- Model Accuracy Diagnostics ---\n")
        f.write(f"- Coefficient of Determination (R2): {r2:.4f}\n")
        f.write(f"- Mean Absolute Error (MAE): ${mae:,.2f}\n")
        f.write(f"- Root Mean Squared Error (RMSE): ${rmse:,.2f}\n\n")
        
        f.write("--- Property Valuation Drivers (Standardized Coefs) ---\n")
        for idx in indices:
            f.write(f"  * {feature_names[idx]:30} : ${coefs[idx]:+,.2f} impact\n")
        f.write("\n")
        
        f.write("--- Core Investment Insights ---\n")
        f.write("1. High Significance of Property Quality: Standardized coefficients show overall material\n")
        f.write("   and construction quality (OverallQual) exerts the largest positive impact on market value,\n")
        f.write("   surpassing raw lot square footage. Focus updates here to maximize remodeling ROI.\n")
        f.write("2. Locational Yield Asymmetry: Waterfront neighborhoods exhibit strong initial pricing premiums\n")
        f.write("   and high appreciation yield (6.5% CAGR). Suburbs present lower entry barriers with stable 3.8% CAGR.\n")
        
    print("Real Estate reports generated successfully.")

if __name__ == "__main__":
    df = generate_housing_data()
    model, scaler, X_train, X_test, y_train, y_test, y_pred, feature_names = preprocess_and_fit(df)
    forecast_capital_gains(model, scaler, feature_names)
    plot_and_save_outputs(model, y_test, y_pred, feature_names)
    print("Project 12 completed successfully!")
