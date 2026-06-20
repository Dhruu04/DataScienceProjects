import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix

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

def generate_student_records(num_students=1200):
    """Generates realistic student records with engagement and academic features."""
    np.random.seed(42)
    
    majors = ["Computer Science", "Business Administration", "Engineering", "Psychology", "Arts"]
    majors_probs = [0.25, 0.3, 0.2, 0.15, 0.1]
    
    data = []
    for i in range(num_students):
        attendance = round(np.clip(np.random.normal(0.85, 0.10), 0.30, 1.00), 2)
        study_hours = int(np.clip(np.random.normal(12, 5), 1, 40))
        midterm_grade = int(np.clip(np.random.normal(70, 15), 20, 100))
        lms_access = np.random.randint(5, 80)
        parental_support = np.random.choice(["High", "Medium", "Low"], p=[0.3, 0.5, 0.2])
        financial_stress = np.random.choice(["High", "Medium", "Low"], p=[0.2, 0.3, 0.5])
        major = np.random.choice(majors, p=majors_probs)
        high_school_gpa = round(np.clip(np.random.normal(3.0, 0.5), 1.5, 4.0), 2)
        
        # Dropout risk formula (logistic log-odds)
        log_odds = 2.0  # Positive log-odds mean student completes, negative mean dropout
        if attendance < 0.75: log_odds -= 2.2
        if midterm_grade < 55: log_odds -= 1.8
        if study_hours < 6: log_odds -= 0.8
        if financial_stress == "High": log_odds -= 0.6
        if parental_support == "Low": log_odds -= 0.5
        if high_school_gpa < 2.2: log_odds -= 0.8
        
        prob_complete = 1 / (1 + np.exp(-log_odds))
        dropped_out = "Yes" if np.random.rand() > prob_complete else "No"
        
        data.append([
            attendance, study_hours, midterm_grade, lms_access, parental_support,
            financial_stress, major, high_school_gpa, dropped_out
        ])
        
    cols = ["AttendanceRate", "StudyHoursWeekly", "MidtermGrade", "LMSAccessFrequency",
            "ParentalSupport", "FinancialStress", "Major", "HighSchoolGPA", "DroppedOut"]
    return pd.DataFrame(data, columns=cols)

def preprocess_and_train(df):
    """Preprocess data and fit a Decision Tree model to extract rule paths."""
    print("Preprocessing student dataset and fitting Decision Tree classifier...")
    df_model = df.copy()
    
    # Map target
    df_model['DroppedOut'] = df_model['DroppedOut'].map({'Yes': 1, 'No': 0})
    
    cat_cols = df_model.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    df_model = pd.get_dummies(df_model, columns=cat_cols, drop_first=True)
    
    # Convert booleans to ints
    for col in df_model.columns:
        if df_model[col].dtype == 'bool':
            df_model[col] = df_model[col].astype(int)
            
    X = df_model.drop(columns=['DroppedOut'])
    y = df_model['DroppedOut']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # Standard Decision Tree to extract easily-explained early warning rules
    dt = DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=42)
    dt.fit(X_train, y_train)
    
    y_prob = dt.predict_proba(X_test)[:, 1]
    
    return dt, X_train, X_test, y_train, y_test, y_prob

def plot_and_save_outputs(model, df, X_train, y_test, y_prob):
    """Generates charts for student risk metrics."""
    # Plot 1: Attendance vs GPA Scatter
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x='AttendanceRate', y='HighSchoolGPA', hue='DroppedOut', 
        data=df, palette='Set1', alpha=0.7, edgecolor='w', s=50
    )
    plt.title('Student Academic Performance & Attendance Status')
    plt.xlabel('Attendance Rate (%)')
    plt.ylabel('High School GPA')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'gpa_vs_attendance.png'), dpi=300)
    plt.close()
    
    # Plot 2: Dropout Rate by Major
    plt.figure(figsize=(8, 5))
    df_dropout_rate = df.groupby('Major')['DroppedOut'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    sns.barplot(x='Major', y='DroppedOut', data=df_dropout_rate, palette='Set2')
    plt.title('Average Dropout Rate by University Major')
    plt.xlabel('Major')
    plt.ylabel('Dropout Rate (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'risk_by_major.png'), dpi=300)
    plt.close()
    
    # Plot 3: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='crimson', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Student Dropout Early Warning ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curve.png'), dpi=300)
    plt.close()
    
    # Export Tree Rules as text
    tree_rules = export_text(model, feature_names=list(X_train.columns))
    
    # Write report
    with open(os.path.join(OUTPUT_DIR, 'academic_intervention_report.txt'), 'w') as f:
        f.write("=== Academic Analytics: Student Early Warning Report ===\n\n")
        f.write(f"Model Diagnostic AUC: {roc_auc:.3f}\n")
        f.write(f"Cohort Average Attendance Rate: {df['AttendanceRate'].mean()*100:.1f}%\n")
        f.write(f"Cohort Average Midterm Grade   : {df['MidtermGrade'].mean():.1f}/100\n\n")
        
        f.write("--- Extracted Early-Warning Logical Rules (Decision Tree) ---\n")
        f.write(tree_rules)
        f.write("\n")
        f.write("--- Core Strategic Recommendations ---\n")
        f.write("1. Automated Attendance Alerts: Attendance is the earliest indicator of student distress.\n")
        f.write("   Set automated advising notifications when a student's attendance falls below 80%.\n")
        f.write("2. Early Midterm Intervention: Midterm grades below 55% represent the second critical risk gate.\n")
        f.write("   Deploy tutoring cohorts immediately following midterm results to stabilize grades.\n")
        
    print("Academic analytics reports generated.")

if __name__ == "__main__":
    df = generate_student_records()
    model, X_train, X_test, y_train, y_test, y_prob = preprocess_and_train(df)
    plot_and_save_outputs(model, df, X_train, y_test, y_prob)
    print("Project 13 completed successfully!")
