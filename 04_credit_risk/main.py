import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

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

DATA_URL = "https://raw.githubusercontent.com/S-B-Iqbal/Test/master/german_credit_data.csv"

def generate_synthetic_credit_data(num_samples=1500):
    """Generates highly realistic German Credit Data with risk associations."""
    np.random.seed(42)
    
    purposes = ["car", "furniture/equipment", "radio/TV", "domestic appliances", "repairs", "education", "business", "vacation/others"]
    savings_categories = ["little", "moderate", "quite rich", "rich"]
    checking_categories = ["little", "moderate", "rich"]
    housing_categories = ["own", "rent", "free"]
    
    data = []
    for i in range(num_samples):
        age = np.random.randint(19, 75)
        sex = np.random.choice(["male", "female"], p=[0.7, 0.3])
        job = np.random.choice([0, 1, 2, 3], p=[0.1, 0.2, 0.5, 0.2])
        housing = np.random.choice(housing_categories, p=[0.7, 0.2, 0.1])
        
        # Missing values (NaNs) are common in checkings/savings
        savings = np.random.choice(savings_categories + [np.nan], p=[0.5, 0.15, 0.05, 0.05, 0.25])
        checking = np.random.choice(checking_categories + [np.nan], p=[0.4, 0.25, 0.05, 0.3])
        
        duration = np.random.randint(4, 73)
        purpose = np.random.choice(purposes)
        
        # Credit amount scales roughly with duration and purpose
        base_amount = duration * 100
        if purpose in ["car", "business"]: base_amount *= 1.5
        credit_amount = int(base_amount + np.random.normal(500, 300))
        credit_amount = max(250, credit_amount)
        
        # Risk (default probability scorecard logic)
        log_odds = 0.5  # Positive log-odds mean good risk, negative mean bad risk
        if checking == "little": log_odds -= 1.2
        elif checking == "rich": log_odds += 0.8
        elif pd.isna(checking): log_odds += 0.2
        
        if savings == "little": log_odds -= 0.6
        elif savings == "rich": log_odds += 0.9
        
        if duration > 24: log_odds -= 0.8
        if age < 25: log_odds -= 0.4
        if housing == "rent": log_odds -= 0.5
        elif housing == "own": log_odds += 0.3
        
        prob_good = 1 / (1 + np.exp(-log_odds))
        risk = "good" if np.random.rand() < prob_good else "bad"
        
        data.append([
            i, age, sex, job, housing, savings, checking, credit_amount, duration, purpose, risk
        ])
        
    cols = ["Unnamed: 0", "Age", "Sex", "Job", "Housing", "Saving accounts", "Checking account", "Credit amount", "Duration", "Purpose", "Risk"]
    return pd.DataFrame(data, columns=cols)

def load_data():
    """Load data from raw URL or generate synthetic as fallback."""
    print("Attempting to load German Credit dataset...")
    try:
        df = pd.read_csv(DATA_URL)
        print(f"Dataset successfully loaded. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading credit dataset: {e}")
        print("Generating a realistic synthetic credit dataset as a fallback...")
        df = generate_synthetic_credit_data()
        print(f"Synthetic dataset generated. Shape: {df.shape}")
        return df

def calculate_woe_iv(df, col, target):
    """Calculates Weight of Evidence (WoE) and Information Value (IV) for a feature."""
    # Convert series to string to easily handle NaNs as a distinct category
    temp = pd.DataFrame({
        'Feature': df[col].astype(str).fillna('missing'),
        'Target': df[target]
    })
    
    # Calculate group counts
    grouped = temp.groupby('Feature')['Target'].agg(['count', 'sum'])
    grouped = grouped.rename(columns={'sum': 'Good', 'count': 'Total'})
    grouped['Bad'] = grouped['Total'] - grouped['Good']
    
    # Ensure no zero division by adding a small constant
    grouped['Good'] = grouped['Good'].replace(0, 0.5)
    grouped['Bad'] = grouped['Bad'].replace(0, 0.5)
    
    total_goods = grouped['Good'].sum()
    total_bads = grouped['Bad'].sum()
    
    grouped['Dist_Good'] = grouped['Good'] / total_goods
    grouped['Dist_Bad'] = grouped['Bad'] / total_bads
    
    grouped['WoE'] = np.log(grouped['Dist_Good'] / grouped['Dist_Bad'])
    grouped['IV'] = (grouped['Dist_Good'] - grouped['Dist_Bad']) * grouped['WoE']
    
    total_iv = grouped['IV'].sum()
    return grouped[['WoE', 'IV']], total_iv

def process_woe_scorecard(df, target='Risk'):
    """Performs full WoE binning and maps dataset values to WoE values."""
    print("Performing Weight of Evidence (WoE) transformation...")
    df_clean = df.copy()
    
    # In German Credit, Target is "Risk", map good = 1, bad = 0
    df_clean['Risk_Target'] = df_clean[target].map({'good': 1, 'bad': 0})
    
    # Categorize Continuous Variables first (Age, Duration, Credit Amount)
    df_clean['Age_Bin'] = pd.cut(df_clean['Age'], bins=[0, 25, 35, 45, 60, 100], labels=['<25', '25-35', '35-45', '45-60', '>60'])
    df_clean['Duration_Bin'] = pd.cut(df_clean['Duration'], bins=[0, 12, 24, 36, 48, 100], labels=['0-12m', '12-24m', '24-36m', '36-48m', '>48m'])
    df_clean['Credit_Amount_Bin'] = pd.qcut(df_clean['Credit amount'], q=4, labels=['Low', 'Medium', 'High', 'Very High'])
    
    features = [
        'Age_Bin', 'Duration_Bin', 'Credit_Amount_Bin', 'Sex', 'Job', 
        'Housing', 'Saving accounts', 'Checking account', 'Purpose'
    ]
    
    woe_dicts = {}
    iv_summary = {}
    
    # Calculate WoE / IV for each binned/categorical feature
    for col in features:
        woe_df, iv_val = calculate_woe_iv(df_clean, col, 'Risk_Target')
        woe_dicts[col] = woe_df['WoE'].to_dict()
        iv_summary[col] = iv_val
        
    # Map raw features to WoE values for model training
    df_woe = pd.DataFrame(index=df_clean.index)
    for col in features:
        df_woe[col] = df_clean[col].astype(str).fillna('missing').map(woe_dicts[col])
        
    df_woe['Target'] = df_clean['Risk_Target']
    
    return df_woe, woe_dicts, iv_summary, features, df_clean

def plot_iv_and_evaluate(df_woe, iv_summary, features):
    """Plot Information Value (IV) and split dataset."""
    # Plot IV Summary
    iv_df = pd.DataFrame(list(iv_summary.items()), columns=['Feature', 'IV']).sort_values(by='IV', ascending=False)
    
    plt.figure(figsize=(9, 5))
    sns.barplot(x='IV', y='Feature', data=iv_df, palette='coolwarm')
    plt.axvline(x=0.02, color='gray', linestyle='--', label='Weak Predictor (0.02)')
    plt.axvline(x=0.1, color='blue', linestyle='--', label='Medium Predictor (0.1)')
    plt.axvline(x=0.3, color='red', linestyle='--', label='Strong Predictor (0.3)')
    plt.title('Information Value (IV) by Feature')
    plt.xlabel('Information Value')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'iv_chart.png'), dpi=300)
    plt.close()
    
    X = df_woe[features]
    y = df_woe['Target']
    
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

def calculate_ks_statistic(y_true, y_prob):
    """Calculates and plots the Kolmogorov-Smirnov statistic."""
    df = pd.DataFrame({'Target': y_true, 'Prob': y_prob})
    df = df.sort_values(by='Prob', ascending=False)
    
    df['Cumulative_Good'] = df['Target'].cumsum() / df['Target'].sum()
    df['Cumulative_Bad'] = (1 - df['Target']).cumsum() / (1 - df['Target']).sum()
    
    df['KS_Diff'] = np.abs(df['Cumulative_Good'] - df['Cumulative_Bad'])
    ks_stat = df['KS_Diff'].max()
    ks_idx = df['KS_Diff'].idxmax()
    
    # We find the threshold at which the KS is maximized
    ks_threshold = df.loc[ks_idx, 'Prob']
    
    # Plot KS Curve
    plt.figure(figsize=(8, 6))
    plt.plot(df['Prob'], df['Cumulative_Good'], label='Cumulative Good (Non-Default)', color='forestgreen', linewidth=2)
    plt.plot(df['Prob'], df['Cumulative_Bad'], label='Cumulative Bad (Default)', color='crimson', linewidth=2)
    
    # Draw vertical line where difference is max
    plt.axvline(x=ks_threshold, color='blue', linestyle=':', label=f'Max Separation (KS = {ks_stat:.3f})')
    plt.xlim(1.0, 0.0) # Probabilities sorted descending
    plt.title('Kolmogorov-Smirnov (KS) Curve')
    plt.xlabel('Probability Threshold')
    plt.ylabel('Cumulative Distribution Fraction')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'ks_statistic.png'), dpi=300)
    plt.close()
    
    return ks_stat

def train_scorecard_model(X_train, X_test, y_train, y_test, woe_dicts, features):
    """Trains Logistic Regression, plots Performance Curves, and generates Scorecard points."""
    print("Training Scorecard Logistic Regression Model...")
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 1. Plot ROC AUC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # 2. Plot Precision-Recall
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], color='navy', linestyle='--')
    axes[0].set_title('ROC Curve')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend(loc="lower right")
    
    axes[1].plot(recall, precision, color='forestgreen', lw=2, label=f'PR Curve (AP = {pr_auc:.3f})')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].legend(loc="lower left")
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'performance_curves.png'), dpi=300)
    plt.close()
    
    # 3. Calculate KS Statistic
    ks_stat = calculate_ks_statistic(y_test, y_prob)
    
    # 4. Scorecard Scaling Points Calculation
    # Scale parameters: Target score = 600 at Odds = 50:1, PDO = 20
    target_score = 600
    target_odds = 50.0
    pdo = 20
    
    factor = pdo / np.log(2)
    offset = target_score - (factor * np.log(target_odds))
    
    intercept = model.intercept_[0]
    coefs = model.coef_[0]
    
    # Points assignment for each category
    # Scorecard formula points = (WoE * Coef + Intercept/n) * Factor + Offset/n
    n_features = len(features)
    scorecard_points = {}
    
    print("Generating scaled Credit Scorecard points...")
    for idx, feature in enumerate(features):
        feature_coef = coefs[idx]
        feature_woe_dict = woe_dicts[feature]
        scorecard_points[feature] = {}
        
        for category, woe_val in feature_woe_dict.items():
            # Apply points transformation
            pts = (woe_val * feature_coef + intercept / n_features) * factor + (offset / n_features)
            scorecard_points[feature][category] = int(round(pts))
            
    # Save scorecard output report
    with open(os.path.join(OUTPUT_DIR, 'scorecard.txt'), 'w') as f:
        f.write("=== Credit Risk Scorecard Mapping ===\n")
        f.write(f"Scaled parameters: Target 600 Score at 50:1 Odds, Double Odds (PDO) = {pdo}\n")
        f.write(f"Model Calibration Check: ROC-AUC: {roc_auc:.3f}, KS Statistic: {ks_stat:.3f}\n\n")
        
        for feature, categories in scorecard_points.items():
            f.write(f"--- Feature: {feature} ---\n")
            # Sort categories by points ascending
            sorted_cats = sorted(categories.items(), key=lambda item: item[1])
            for cat, pts in sorted_cats:
                f.write(f"  * {cat:30} : {pts:3} points\n")
            f.write("\n")
            
    print("Credit scorecard points saved to outputs/scorecard.txt.")

if __name__ == "__main__":
    df_raw = load_data()
    df_woe, woe_dicts, iv_summary, features, df_clean = process_woe_scorecard(df_raw)
    X_train, X_test, y_train, y_test = plot_iv_and_evaluate(df_woe, iv_summary, features)
    train_scorecard_model(X_train, X_test, y_train, y_test, woe_dicts, features)
    print("Project 4 processing completed successfully!")
