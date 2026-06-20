import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, average_precision_score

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

def generate_network_traffic(num_records=2000):
    """Generates server traffic logs with normal profiles and injected attacks (approx 4%)."""
    np.random.seed(42)
    
    data = []
    for i in range(num_records):
        # Default normal connection profile
        is_attack = np.random.rand() < 0.04
        
        if not is_attack:
            duration = max(0.1, np.random.normal(5.0, 3.0))
            src_bytes = int(np.random.gamma(8, 150))  # ~1200 bytes
            dst_bytes = int(np.random.gamma(15, 300)) # ~4500 bytes
            wrong_fragments = 0
            hot = 0
            failed_logins = 0
            logged_in = 1 if np.random.rand() < 0.9 else 0
            label = "normal"
        else:
            # Attack types: Brute force, Buffer overflow, Port scanning
            attack_type = np.random.choice(["Brute Force", "Buffer Overflow", "Port Scan"])
            
            if attack_type == "Brute Force":
                duration = np.random.uniform(10.0, 180.0)
                src_bytes = np.random.randint(100, 500)
                dst_bytes = np.random.randint(100, 500)
                wrong_fragments = 0
                hot = 0
                failed_logins = np.random.randint(4, 15)
                logged_in = 0
            elif attack_type == "Buffer Overflow":
                duration = np.random.uniform(1.0, 5.0)
                src_bytes = np.random.randint(15000, 60000) # massive payload
                dst_bytes = np.random.randint(1000, 3000)
                wrong_fragments = np.random.choice([0, 1, 3], p=[0.2, 0.5, 0.3])
                hot = np.random.randint(2, 6)
                failed_logins = 0
                logged_in = 1
            else: # Port Scan
                duration = np.random.uniform(0.1, 1.0)
                src_bytes = 0
                dst_bytes = 0
                wrong_fragments = 0
                hot = 0
                failed_logins = 0
                logged_in = 0
                
            label = "anomaly"
            
        data.append([duration, src_bytes, dst_bytes, wrong_fragments, hot, failed_logins, logged_in, label])
        
    cols = ["Duration", "SrcBytes", "DstBytes", "WrongFragments", "Hot", "NumFailedLogins", "LoggedIn", "Label"]
    return pd.DataFrame(data, columns=cols)

def preprocess_and_train_isolation_forest(df):
    """Trains an unsupervised Isolation Forest model to rank anomaly scores."""
    print("Pre-processing logs and training Isolation Forest unsupervised detector...")
    df_model = df.copy()
    
    # Isolation forest doesn't look at labels during training
    X = df_model.drop(columns=["Label"])
    
    # Train test split on labels to evaluate model's zero-day detection capability
    y = df_model["Label"].map({"normal": 0, "anomaly": 1})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    
    # Contamination parameter set to expected rate of outliers (~5%)
    iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iso.fit(X_train)
    
    # Get anomaly scores (lower scores represent more anomalous points)
    # score_samples returns raw scores; decision_function returns shifted scores where negative means anomaly
    y_scores = -iso.decision_function(X_test) # invert so higher score = more anomalous
    
    # Default model predictions: 1 = anomaly, 0 = normal
    y_pred = iso.predict(X_test)
    y_pred = np.where(y_pred == -1, 1, 0)
    
    return iso, X_test, y_test, y_scores, y_pred

def plot_and_save_outputs(y_test, y_scores, y_pred):
    """Generates charts for precision-recall tradeoffs and confusion matrices."""
    # Plot 1: Anomaly Score Distribution
    plt.figure(figsize=(8, 5))
    df_scores = pd.DataFrame({'Score': y_scores, 'Label': y_test.map({0: 'Normal', 1: 'Anomaly'})})
    sns.histplot(x='Score', hue='Label', data=df_scores, kde=True, bins=30, palette='Set2')
    
    # Draw decision boundary (typically 0 for decision_function, which is 0 for inverted score)
    plt.axvline(x=0.0, color='red', linestyle='--', label='Standard Decision Threshold')
    plt.title('Unsupervised Anomaly Score Distributions')
    plt.xlabel('Anomaly Score (Higher is more outlier-like)')
    plt.ylabel('Connection Count')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'anomaly_score_distribution.png'), dpi=300)
    plt.close()
    
    # Plot 2: Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
    pr_auc = average_precision_score(y_test, y_scores)
    
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, color='darkorange', lw=2, label=f'Isolation Forest PR Curve (AP = {pr_auc:.3f})')
    plt.xlabel('Recall (Detection Rate)')
    plt.ylabel('Precision (Significance)')
    plt.title('SOC Alarm Optimization: Precision-Recall Curve')
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_recall_tradeoff.png'), dpi=300)
    plt.close()
    
    # Plot 3: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'])
    plt.title('Intrusion Detection Confusion Matrix')
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'intrusion_confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Classification metrics
    report = classification_report(y_test, y_pred)
    
    # Write text report
    with open(os.path.join(OUTPUT_DIR, 'security_audit_report.txt'), 'w') as f:
        f.write("=== Cybersecurity Analytics: Intrusion Detection Audit ===\n\n")
        f.write("--- Model Evaluation Metrics (Test Set) ---\n")
        f.write(report)
        f.write("\n")
        f.write(f"Average Precision (AP) Score: {pr_auc:.4f}\n\n")
        
        f.write("--- Security Operations Center (SOC) Alert Guidance ---\n")
        f.write("1. Mitigating Alert Fatigue: Standard threshold achieves a balance of precision and recall.\n")
        f.write("   To minimize false alarms (precision), shift the alert threshold higher. To prevent breaches\n")
        f.write("   (recall), lower the alert threshold.\n")
        f.write("2. Unsupervised Zero-Day Detection: The Isolation Forest successfully isolates outlier\n")
        f.write("   connections (brute-force failure loops, buffer payloads) without training on labeled attacks.\n")
        
    print("Cybersecurity reports and plots generated successfully.")

if __name__ == "__main__":
    df = generate_network_traffic()
    model, X_test, y_test, y_scores, y_pred = preprocess_and_train_isolation_forest(df)
    plot_and_save_outputs(y_test, y_scores, y_pred)
    print("Project 15 completed successfully!")
