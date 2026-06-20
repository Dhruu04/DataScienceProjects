import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.inspection import permutation_importance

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

# Create output folder
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def generate_synthetic_data(num_samples=2000):
    """Generates highly realistic synthetic Telco Customer Churn data with logical rules."""
    np.random.seed(42)
    
    # Base lists
    genders = ["Male", "Female"]
    partners = ["Yes", "No"]
    dependents = ["Yes", "No"]
    phone_service = ["Yes", "No"]
    internet_services = ["DSL", "Fiber optic", "No"]
    contracts = ["Month-to-month", "One year", "Two year"]
    payment_methods = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    
    data = []
    for i in range(num_samples):
        cust_id = f"{np.random.randint(1000, 9999)}-XYZ{i:02d}"
        gender = np.random.choice(genders)
        senior = np.random.choice([0, 1], p=[0.8, 0.2])
        partner = np.random.choice(partners)
        dep = np.random.choice(dependents, p=[0.7, 0.3])
        
        # Tenure distribution (higher weight for short & long, typical U-shape)
        tenure_type = np.random.choice(["short", "medium", "long"], p=[0.35, 0.25, 0.40])
        if tenure_type == "short":
            tenure = np.random.randint(1, 12)
        elif tenure_type == "medium":
            tenure = np.random.randint(12, 36)
        else:
            tenure = np.random.randint(36, 73)
            
        phone = np.random.choice(phone_service, p=[0.9, 0.1])
        if phone == "Yes":
            multi_lines = np.random.choice(["Yes", "No"], p=[0.4, 0.6])
        else:
            multi_lines = "No phone service"
            
        internet = np.random.choice(internet_services, p=[0.4, 0.4, 0.2])
        if internet != "No":
            online_sec = np.random.choice(["Yes", "No"], p=[0.3, 0.7])
            online_bak = np.random.choice(["Yes", "No"], p=[0.4, 0.6])
            dev_prot = np.random.choice(["Yes", "No"], p=[0.4, 0.6])
            tech_sup = np.random.choice(["Yes", "No"], p=[0.3, 0.7])
            tv = np.random.choice(["Yes", "No"], p=[0.5, 0.5])
            movies = np.random.choice(["Yes", "No"], p=[0.5, 0.5])
        else:
            online_sec = online_bak = dev_prot = tech_sup = tv = movies = "No internet service"
            
        contract = np.random.choice(contracts, p=[0.55, 0.20, 0.25])
        paperless = np.random.choice(["Yes", "No"], p=[0.6, 0.4])
        pay_method = np.random.choice(payment_methods)
        
        # Calculate charges logically based on services
        base_charge = 20.0
        if phone == "Yes": base_charge += 10.0
        if multi_lines == "Yes": base_charge += 5.0
        if internet == "DSL": base_charge += 30.0
        elif internet == "Fiber optic": base_charge += 55.0
        
        if online_sec == "Yes": base_charge += 5.0
        if online_bak == "Yes": base_charge += 5.0
        if dev_prot == "Yes": base_charge += 5.0
        if tech_sup == "Yes": base_charge += 5.0
        if tv == "Yes": base_charge += 8.0
        if movies == "Yes": base_charge += 8.0
        
        # Add slight noise to charges
        monthly_charges = round(base_charge + np.random.normal(0, 2), 2)
        total_charges = round(monthly_charges * tenure, 2)
        
        # Calculate churn probability using a logistic formula
        log_odds = -1.5  # Base log-odds
        if contract == "Month-to-month": log_odds += 1.8
        elif contract == "Two year": log_odds -= 1.5
        
        if internet == "Fiber optic": log_odds += 0.8
        if tech_sup == "No" and internet != "No": log_odds += 0.6
        if online_sec == "No" and internet != "No": log_odds += 0.5
        if tenure < 6: log_odds += 1.0
        elif tenure > 36: log_odds -= 1.2
        if pay_method == "Electronic check": log_odds += 0.6
        
        prob_churn = 1 / (1 + np.exp(-log_odds))
        churn = "Yes" if np.random.rand() < prob_churn else "No"
        
        data.append([
            cust_id, gender, senior, partner, dep, tenure, phone, multi_lines,
            internet, online_sec, online_bak, dev_prot, tech_sup, tv, movies,
            contract, paperless, pay_method, monthly_charges, str(total_charges), churn
        ])
        
    cols = [
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges", "Churn"
    ]
    return pd.DataFrame(data, columns=cols)

def load_data():
    """Attempts to download the Telco Customer Churn dataset, falls back to synthetic on failure."""
    print("Attempting to download Telco Customer Churn dataset...")
    try:
        df = pd.read_csv(DATA_URL)
        print(f"Dataset successfully loaded from URL. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading dataset from URL: {e}")
        print("Generating a highly realistic synthetic dataset as a fallback...")
        df = generate_synthetic_data(3000)
        print(f"Synthetic dataset generated. Shape: {df.shape}")
        return df

def preprocess_data(df):
    """Clean and preprocess data for EDA, Survival, and Machine Learning."""
    df_clean = df.copy()
    
    # Handle empty/whitespace values in TotalCharges
    df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    
    # Fill NaN total charges with monthly charges (where tenure is 0 or 1)
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(df_clean['MonthlyCharges'])
    
    # Store clean df before encoding for EDA / Survival
    df_eda = df_clean.copy()
    
    # Encoding features for model training
    df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    
    # Map binary features
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        if col == 'gender':
            df_clean[col] = df_clean[col].map({'Female': 1, 'Male': 0})
        else:
            df_clean[col] = df_clean[col].map({'Yes': 1, 'No': 0})
            
    # One-hot encode multi-category features
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                'Contract', 'PaymentMethod']
    
    df_model = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)
    
    # Drop customerID
    df_model = df_model.drop(columns=['customerID'])
    
    return df_eda, df_model

def perform_eda(df_eda):
    """Create and save EDA visualizations."""
    print("Performing Exploratory Data Analysis (EDA)...")
    
    # Plot 1: Churn distribution
    plt.figure(figsize=(6, 5))
    sns.countplot(x='Churn', data=df_eda, palette='Set2')
    plt.title('Overall Customer Churn Distribution')
    plt.xlabel('Churn Status')
    plt.ylabel('Number of Customers')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'churn_distribution.png'), dpi=300)
    plt.close()
    
    # Plot 2: Monthly Charges by Churn Status
    plt.figure(figsize=(7, 5))
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df_eda, palette='Set2')
    plt.title('Monthly Charges Distribution by Churn Status')
    plt.xlabel('Churn Status')
    plt.ylabel('Monthly Charges ($)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'monthly_charges_vs_churn.png'), dpi=300)
    plt.close()
    
    # Plot 3: Contract Type vs Churn
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Contract', hue='Churn', data=df_eda, palette='Set2')
    plt.title('Customer Churn rate by Contract Type')
    plt.xlabel('Contract Type')
    plt.ylabel('Count')
    plt.legend(title='Churn')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'contract_vs_churn.png'), dpi=300)
    plt.close()

def custom_kaplan_meier(df, groupby_col=None):
    """Custom implementation of Kaplan-Meier survival curves."""
    curves = {}
    
    if groupby_col is None:
        groups = [("All Customers", df)]
    else:
        groups = [(val, df[df[groupby_col] == val]) for val in df[groupby_col].unique()]
        
    for name, group in groups:
        # Sort distinct tenure values
        times = np.sort(group['tenure'].unique())
        # Add time 0
        if 0 not in times:
            times = np.insert(times, 0, 0)
            
        survival_prob = 1.0
        survival_curve = [1.0]
        timeline = [0]
        
        # Filter churn labels
        churn_numeric = group['Churn'].map({'Yes': 1, 'No': 0}).values
        tenure_values = group['tenure'].values
        
        # Calculate survival probabilities for each time t
        n_at_risk = len(group)
        for t in times[times > 0]:
            # Number of churns at exactly time t
            d = np.sum((tenure_values == t) & (churn_numeric == 1))
            # Number of censored at exactly time t
            c = np.sum((tenure_values == t) & (churn_numeric == 0))
            
            if n_at_risk > 0:
                survival_prob *= (1.0 - (d / n_at_risk))
            else:
                survival_prob = 0.0
                
            survival_curve.append(survival_prob)
            timeline.append(t)
            
            # Reduce risk set for next step
            n_at_risk -= (d + c)
            
        curves[name] = (timeline, survival_curve)
        
    return curves

def perform_survival_analysis(df_eda):
    """Generate and save survival analysis plots."""
    print("Performing Custom Survival Analysis (Kaplan-Meier)...")
    
    # Calculate KM curves grouped by Contract
    curves = custom_kaplan_meier(df_eda, groupby_col='Contract')
    
    plt.figure(figsize=(9, 6))
    for name, (timeline, survival_prob) in curves.items():
        plt.step(timeline, survival_prob, where='post', label=name, linewidth=2.5)
        
    plt.title('Customer Survival Probability (Retention Curves) by Contract Type')
    plt.xlabel('Tenure (Months)')
    plt.ylabel('Probability of Remaining Active')
    plt.ylim(0, 1.05)
    plt.legend(title='Contract')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'survival_curve.png'), dpi=300)
    plt.close()

def train_and_evaluate(df_model):
    """Train Random Forest model and output performance evaluations."""
    print("Training Random Forest Classifier...")
    
    X = df_model.drop(columns=['Churn'])
    y = df_model['Churn']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # Model
    rf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    # Evaluation Metrics
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot 1: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curve.png'), dpi=300)
    plt.close()
    
    # Plot 2: Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])
    plt.title('Model Confusion Matrix')
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Plot 3: Feature Importance (top 15)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    features = X.columns
    
    plt.figure(figsize=(9, 6))
    sns.barplot(x=importances[indices], y=features[indices], palette='viridis')
    plt.title('Top 15 Feature Importances (Random Forest)')
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # Save text report
    with open(os.path.join(OUTPUT_DIR, 'metrics_report.txt'), 'w') as f:
        f.write("=== Customer Churn Prediction Performance Report ===\n\n")
        f.write(f"Dataset Size: {df_model.shape[0]} customers\n")
        f.write(f"Train/Test split: {X_train.shape[0]} / {X_test.shape[0]} split\n\n")
        f.write("--- Classification Report ---\n")
        f.write(report)
        f.write("\n")
        f.write(f"Area Under ROC Curve (AUC): {roc_auc:.4f}\n\n")
        f.write("--- Top 10 Drivers of Customer Churn ---\n")
        for rank, idx in enumerate(indices[:10], 1):
            f.write(f"{rank}. {features[idx]}: {importances[idx]:.4f}\n")
            
    print("Model trained and reports generated successfully in 'outputs' folder.")

if __name__ == "__main__":
    df_raw = load_data()
    df_eda, df_model = preprocess_data(df_raw)
    perform_eda(df_eda)
    perform_survival_analysis(df_eda)
    train_and_evaluate(df_model)
    print("Project 1 processing completed successfully!")
