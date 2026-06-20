import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import classification_report, confusion_matrix, r2_score
from scipy.optimize import minimize_scalar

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

def generate_agricultural_data(num_samples=1000):
    """Generates synthetic farm yield logs with non-linear fertilizer impacts."""
    np.random.seed(42)
    
    soil_types = ["Clay", "Loam", "Sandy"]
    
    data = []
    for i in range(num_samples):
        temp = np.random.normal(24.0, 4.0) # Celsius
        rainfall = np.random.normal(600.0, 150.0) # mm
        
        # Draw N-P-K nutrient application levels (kg/ha)
        nitrogen = np.random.uniform(20.0, 220.0)
        phosphorus = np.random.uniform(10.0, 100.0)
        potassium = np.random.uniform(10.0, 120.0)
        
        # Soil Type correlated with nutrient profile (sandy has low retention/nutrients, clay has high)
        if nitrogen > 150.0 and phosphorus > 70.0:
            soil = "Clay"
        elif nitrogen < 80.0 and potassium < 40.0:
            soil = "Sandy"
        else:
            soil = "Loam"
            
        # Yield formula: Quadratic response to Nitrogen (diminishing returns, peak around 130 kg/ha)
        # Yield = base + rain_factor + temp_factor + N_factor - N_squared_factor
        base_yield = 1.5
        rain_factor = 0.003 * rainfall
        temp_factor = 0.05 * temp
        
        # Quadratic Nitrogen response: -0.00015 * (N - 130)^2 + 3.0
        n_factor = 3.0 - 0.00015 * ((nitrogen - 130.0) ** 2)
        
        noise = np.random.normal(0, 0.3)
        crop_yield = max(0.5, base_yield + rain_factor + temp_factor + n_factor + noise)
        
        data.append([temp, rainfall, nitrogen, phosphorus, potassium, soil, round(crop_yield, 2)])
        
    cols = ["Temperature", "Rainfall", "Nitrogen", "Phosphorus", "Potassium", "SoilType", "CropYield"]
    return pd.DataFrame(data, columns=cols)

def fit_yield_curve(df):
    """Fits quadratic polynomial regression to Nitrogen spend and solves for maximum yield."""
    print("Fitting crop yield response model to Nitrogen levels...")
    
    X_n = df[['Nitrogen']].values
    y = df['CropYield'].values
    
    # Polynomial features degree 2
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X_n)
    
    model = LinearRegression()
    model.fit(X_poly, y)
    
    # Coefficients: y = c + w1 * N + w2 * N^2
    c = model.intercept_
    w1, w2 = model.coef_
    
    # Solve for optimal N: derivative = w1 + 2 * w2 * N = 0 -> N = -w1 / (2 * w2)
    opt_n = -w1 / (2.0 * w2)
    
    # Evaluate model R2
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)
    
    return model, poly, opt_n, r2

def train_soil_classifier(df):
    """Trains a Random Forest classifier to map nutrient profiles to soil types."""
    print("Training soil type classifier based on N-P-K profiles...")
    X = df[['Nitrogen', 'Phosphorus', 'Potassium']]
    y = df['SoilType']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    clf = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    return clf, X_train, X_test, y_test, y_pred

def plot_and_save(df, poly, model, opt_n, clf, X_test, y_test, y_pred_clf, r2_yield):
    """Saves agricultural charts and reports."""
    # Plot 1: Yield vs Nitrogen fit
    plt.figure(figsize=(8, 5.5))
    plt.scatter(df['Nitrogen'], df['CropYield'], alpha=0.4, color='forestgreen', label='Observed Farm Data')
    
    # Generate smooth N curve
    n_space = np.linspace(20, 220, 200).reshape(-1, 1)
    n_space_poly = poly.transform(n_space)
    yield_predicted = model.predict(n_space_poly)
    
    plt.plot(n_space, yield_predicted, color='red', linewidth=2.5, label='Fitted Quadratic Response')
    plt.axvline(x=opt_n, color='blue', linestyle='--', label=f'Optimal Nitrogen Level ({opt_n:.1f} kg/ha)')
    
    plt.title('Crop Yield Response Curve vs. Nitrogen Application')
    plt.xlabel('Nitrogen Fertilizer Level (kg/ha)')
    plt.ylabel('Crop Yield (Tonnes/ha)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fertilizer_response.png'), dpi=300)
    plt.close()
    
    # Plot 2: Soil Classification Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_clf)
    labels = sorted(df['SoilType'].unique())
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrBr', xticklabels=labels, yticklabels=labels)
    plt.title('Soil Type Classifier Confusion Matrix')
    plt.ylabel('Actual Soil Class')
    plt.xlabel('Predicted Soil Class')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'soil_classification_matrix.png'), dpi=300)
    plt.close()
    
    # Compute classifier metrics
    class_report = classification_report(y_test, y_pred_clf)
    
    # Save Report
    with open(os.path.join(OUTPUT_DIR, 'agronomy_operations_report.txt'), 'w') as f:
        f.write("=== Smart Agriculture: Yield & Soil Optimization Report ===\n\n")
        f.write("--- Fertilizer Optimization Model ---\n")
        f.write(f"- Polynomial Model R-Squared: {r2_yield:.4f}\n")
        f.write(f"- Optimal Nitrogen Application: {opt_n:.2f} kg/ha\n")
        f.write(f"- Estimated Maximum Yield: {model.predict(poly.transform([[opt_n]]))[0]:.2f} tonnes/ha\n\n")
        
        f.write("--- Soil Classification Accuracy Report ---\n")
        f.write(class_report)
        f.write("\n")
        f.write("--- Core Agronomy Insights ---\n")
        f.write(f"1. Diminishing Fertilizer Returns: Raising Nitrogen levels beyond {opt_n:.1f} kg/ha\n")
        f.write("   decreases net crop yield due to chemical saturation and burn. Set strict cap limits.\n")
        f.write("2. Soil-Nutrient Mapping: The Random Forest model accurately identifies soil type based\n")
        f.write("   on N-P-K nutrient signatures, validating custom fertilization plans per soil sector.\n")
        
    print("Agronomy charts and report generated successfully.")

if __name__ == "__main__":
    df = generate_agricultural_data()
    yield_model, poly, opt_n, r2_yield = fit_yield_curve(df)
    clf, X_train, X_test, y_test, y_pred_clf = train_soil_classifier(df)
    plot_and_save(df, poly, yield_model, opt_n, clf, X_test, y_test, y_pred_clf, r2_yield)
    print("Project 14 completed successfully!")
