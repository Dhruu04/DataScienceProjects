import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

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

DATA_URL = "https://raw.githubusercontent.com/patil-siddhesh/Employee-Attrition-Prediction/master/WA_Fn-UseC_-HR-Employee-Attrition.csv"

def generate_synthetic_hr_data(num_samples=1200):
    """Generates highly realistic HR attrition data with structured dependencies."""
    np.random.seed(42)
    
    departments = ["Sales", "Research & Development", "Human Resources"]
    roles = ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"]
    education_fields = ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"]
    
    data = []
    for i in range(num_samples):
        age = np.random.randint(18, 60)
        gender = np.random.choice(["Male", "Female"])
        distance = np.random.randint(1, 30)
        education = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.4, 0.25, 0.05])
        edu_field = np.random.choice(education_fields)
        dept = np.random.choice(departments, p=[0.3, 0.6, 0.1])
        role = np.random.choice(roles)
        
        job_level = np.random.choice([1, 2, 3, 4, 5], p=[0.35, 0.35, 0.15, 0.1, 0.05])
        job_sat = np.random.choice([1, 2, 3, 4], p=[0.15, 0.2, 0.35, 0.3])
        env_sat = np.random.choice([1, 2, 3, 4], p=[0.15, 0.2, 0.35, 0.3])
        work_life = np.random.choice([1, 2, 3, 4], p=[0.05, 0.2, 0.6, 0.15])
        
        overtime = np.random.choice(["Yes", "No"], p=[0.3, 0.7])
        stock_level = np.random.choice([0, 1, 2, 3], p=[0.4, 0.4, 0.15, 0.05])
        
        total_years = max(1, age - 18 - np.random.randint(0, 5))
        years_at_company = np.random.randint(0, total_years + 1)
        years_in_role = np.random.randint(0, years_at_company + 1)
        years_since_promo = np.random.randint(0, years_at_company + 1)
        years_with_mgr = np.random.randint(0, years_at_company + 1)
        
        # Monthly Income scales with job level
        monthly_income = int((job_level * 2500) + np.random.normal(1000, 500))
        monthly_income = max(1500, monthly_income)
        
        # Attrition probability calculations
        log_odds = -1.8 # Base log odds of leaving
        if overtime == "Yes": log_odds += 1.2
        if job_sat == 1: log_odds += 0.8
        elif job_sat == 4: log_odds -= 0.6
        
        if env_sat == 1: log_odds += 0.6
        if stock_level == 0: log_odds += 0.5
        if distance > 15: log_odds += 0.4
        
        if years_at_company < 2: log_odds += 0.8
        elif years_at_company > 10: log_odds -= 1.0
        
        if monthly_income < 3500: log_odds += 0.6
        
        prob_attrition = 1 / (1 + np.exp(-log_odds))
        attrition = "Yes" if np.random.rand() < prob_attrition else "No"
        
        data.append([
            age, attrition, dept, distance, education, edu_field, gender, job_level,
            job_role := role, job_sat, env_sat, monthly_income, overtime, stock_level,
            total_years, years_at_company, years_in_role, years_since_promo, years_with_mgr, work_life
        ])
        
    cols = [
        "Age", "Attrition", "Department", "DistanceFromHome", "Education", "EducationField",
        "Gender", "JobLevel", "JobRole", "JobSatisfaction", "EnvironmentSatisfaction",
        "MonthlyIncome", "OverTime", "StockOptionLevel", "TotalWorkingYears", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "WorkLifeBalance"
    ]
    return pd.DataFrame(data, columns=cols)

def load_data():
    """Load HR data from URL or fall back to synthetic dataset."""
    print("Attempting to load HR employee attrition dataset...")
    try:
        df = pd.read_csv(DATA_URL)
        print(f"Dataset successfully loaded. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Generating a realistic synthetic HR dataset as fallback...")
        df = generate_synthetic_hr_data()
        print(f"Synthetic dataset generated. Shape: {df.shape}")
        return df

def preprocess_data(df):
    """Clean data and one-hot encode categoricals."""
    df_clean = df.copy()
    
    # Map Target
    df_clean['Attrition'] = df_clean['Attrition'].map({'Yes': 1, 'No': 0})
    
    # Select categorical columns robustly
    cat_cols = df_clean.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    if 'Attrition' in cat_cols:
        cat_cols.remove('Attrition')
        
    df_model = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)
    
    # Ensure all boolean outputs from get_dummies are converted to 1/0 integers
    for col in df_model.columns:
        if df_model[col].dtype == 'bool':
            df_model[col] = df_model[col].astype(int)
            
    return df_clean, df_model

def train_model(df_model):
    """Split data and train Random Forest classifier."""
    X = df_model.drop(columns=['Attrition'])
    y = df_model['Attrition']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    return rf, X_train, X_test, y_train, y_test, y_prob

def perform_cost_benefit_analysis(y_test, y_prob):
    """Optimizes classification threshold using a cost-benefit matrix."""
    print("Performing cost-benefit threshold optimization...")
    # Business assumptions
    # Cost of replacing an employee (recruitment, onboarding, lost productivity)
    cost_attrition = 15000.0  # $15,000
    # Cost of retention program intervention (salary adjustment, wellness program, training)
    cost_intervention = 3000.0 # $3,000
    # Success rate of intervention (probability that the intervention stops the employee from leaving)
    success_rate = 0.6 # 60% success rate
    
    # Utility Analysis:
    # True Positive (Predict leave, we intervene, they stay 60% of the time):
    # Cost = Cost of Intervention + (1 - Success Rate) * Cost of Attrition
    # Cost = $3,000 + 0.40 * $15,000 = $9,000 (Savings of $6,000 compared to no action)
    cost_tp = cost_intervention + (1.0 - success_rate) * cost_attrition
    
    # False Positive (Predict leave, we intervene, but they would have stayed anyway):
    # Cost = Cost of Intervention = $3,000
    cost_fp = cost_intervention
    
    # False Negative (Predict stay, but they leave):
    # Cost = Cost of Attrition = $15,000
    cost_fn = cost_attrition
    
    # True Negative (Predict stay, they stay):
    # Cost = $0
    cost_tn = 0.0
    
    thresholds = np.linspace(0, 1, 100)
    total_costs = []
    
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        
        # Calculate matrix elements
        tp = np.sum((y_pred_t == 1) & (y_test == 1))
        fp = np.sum((y_pred_t == 1) & (y_test == 0))
        fn = np.sum((y_pred_t == 0) & (y_test == 1))
        tn = np.sum((y_pred_t == 0) & (y_test == 0))
        
        # Calculate total cost
        cost = (tp * cost_tp) + (fp * cost_fp) + (fn * cost_fn) + (tn * cost_tn)
        total_costs.append(cost)
        
    total_costs = np.array(total_costs)
    opt_idx = np.argmin(total_costs)
    opt_threshold = thresholds[opt_idx]
    min_cost = total_costs[opt_idx]
    
    # Baseline cost (No Intervention - predict 0 for all)
    baseline_pred = np.zeros(len(y_test))
    base_fn = np.sum((baseline_pred == 0) & (y_test == 1))
    baseline_cost = base_fn * cost_attrition
    
    # Standard threshold cost (t = 0.50)
    std_pred = (y_prob >= 0.50).astype(int)
    std_tp = np.sum((std_pred == 1) & (y_test == 1))
    std_fp = np.sum((std_pred == 1) & (y_test == 0))
    std_fn = np.sum((std_pred == 0) & (y_test == 1))
    std_cost = (std_tp * cost_tp) + (std_fp * cost_fp) + (std_fn * cost_fn)
    
    return thresholds, total_costs, opt_threshold, min_cost, baseline_cost, std_cost

def plot_and_save_outputs(model, X_train, y_test, y_prob, thresholds, total_costs, opt_t, min_c, base_c, std_c):
    """Generates and saves the cost-benefit curve and feature importances."""
    # Plot 1: Cost Optimization Curve
    plt.figure(figsize=(9, 6))
    plt.plot(thresholds, total_costs, color='purple', linewidth=2.5, label='Retention Strategy Cost')
    plt.axhline(y=base_c, color='crimson', linestyle='--', label=f'Baseline (No Action): ${base_c:,.0f}')
    plt.axhline(y=std_c, color='orange', linestyle=':', label=f'Standard Model Threshold (0.50): ${std_c:,.0f}')
    plt.axvline(x=opt_t, color='green', linestyle='-', label=f'Optimal Business Threshold ({opt_t:.2f}): ${min_c:,.0f}')
    
    plt.title('Retention Intervention Cost vs. Classification Threshold')
    plt.xlabel('Probability Threshold to Intervene')
    plt.ylabel('Total Simulated Attrition Cost ($)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'retention_cost_optimization.png'), dpi=300)
    plt.close()
    
    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curve.png'), dpi=300)
    plt.close()
    
    # Plot 3: Feature Importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:12]
    features = X_train.columns
    
    plt.figure(figsize=(9, 6))
    sns.barplot(x=importances[indices], y=features[indices], palette='mako')
    plt.title('Top 12 Drivers of Employee Attrition')
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # Save text report
    savings_vs_base = base_c - min_c
    savings_vs_std = std_c - min_c
    
    with open(os.path.join(OUTPUT_DIR, 'hr_analytics_report.txt'), 'w') as f:
        f.write("=== People Analytics & Attrition Cost Optimization Report ===\n\n")
        f.write(f"Model AUC: {roc_auc:.3f}\n\n")
        f.write("--- Business Cost-Benefit Analysis (Test Set Evaluation) ---\n")
        f.write(f"- Baseline Cost (No retention program): ${base_c:,.2f}\n")
        f.write(f"- Cost at standard model threshold (0.50): ${std_c:,.2f}\n")
        f.write(f"- Cost at business-optimal threshold ({opt_t:.2f}): ${min_c:,.2f}\n\n")
        f.write(f"==> Net Financial Savings vs. No Action: ${savings_vs_base:,.2f}\n")
        f.write(f"==> Additional Savings by adjusting threshold: ${savings_vs_std:,.2f}\n\n")
        f.write("--- Core Strategic Insights ---\n")
        f.write("1. High Value of Lower Threshold: Because replacing an employee ($15k) is much more expensive\n")
        f.write("   than an intervention ($3k), the model suggests intervening even when attrition probability\n")
        f.write(f"   is low (at the optimal threshold of {opt_t:.2f}). This maximizes organizational savings.\n")
        f.write("2. Top 3 Attrition Drivers identified by Random Forest:\n")
        for i, idx in enumerate(indices[:3], 1):
            f.write(f"   - {features[idx]} ({importances[idx]*100:.1f}% relative weight)\n")
            
    print("HR analytics output reports saved successfully.")

if __name__ == "__main__":
    df_raw = load_data()
    df_clean, df_model = preprocess_data(df_raw)
    model, X_train, X_test, y_train, y_test, y_prob = train_model(df_model)
    thresholds, total_costs, opt_t, min_c, base_c, std_c = perform_cost_benefit_analysis(y_test, y_prob)
    plot_and_save_outputs(model, X_train, y_test, y_prob, thresholds, total_costs, opt_t, min_c, base_c, std_c)
    print("Project 6 processing completed successfully!")
