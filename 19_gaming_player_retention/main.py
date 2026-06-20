import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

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

def generate_player_logs(num_players=1000):
    """Generates player telemetry and economy statistics with log-normal session sizes."""
    np.random.seed(42)
    
    cohorts = ["Paid Ads", "Organic Search", "Friend Referral"]
    
    data = []
    for i in range(num_players):
        cohort = np.random.choice(cohorts, p=[0.5, 0.3, 0.2])
        
        # Player type: Whales/Hardcore, Regular, Casual
        p_type = np.random.choice(["Hardcore", "Regular", "Casual"], p=[0.1, 0.6, 0.3])
        
        if p_type == "Hardcore":
            mean_session = 90.0 # minutes
            level = np.random.randint(20, 50)
            gold_earned = np.random.uniform(500, 2500)
            gold_spent = gold_earned * np.random.uniform(0.7, 0.9) # Saves gold (inflation)
            dropout_p = 0.015
        elif p_type == "Regular":
            mean_session = 35.0
            level = np.random.randint(5, 30)
            gold_earned = np.random.uniform(100, 800)
            gold_spent = gold_earned * np.random.uniform(0.85, 0.98)
            dropout_p = 0.05
        else: # Casual
            mean_session = 12.0
            level = np.random.randint(1, 10)
            gold_earned = np.random.uniform(20, 150)
            gold_spent = gold_earned * np.random.uniform(0.95, 1.05)
            dropout_p = 0.18
            
        # Adjust dropout based on marketing cohort (Friend referrals stay longer)
        if cohort == "Friend Referral":
            dropout_p *= 0.6
        elif cohort == "Paid Ads":
            dropout_p *= 1.3
            
        # Simulate active days before churn (Max 60 day window)
        tenure = 1
        active = True
        while tenure < 60 and active:
            if np.random.rand() < dropout_p:
                active = False
                break
            tenure += 1
            
        churned = 1 if tenure < 60 else 0
        
        # Session duration follows log-normal distribution
        session_length = round(np.random.lognormal(np.log(mean_session), 0.3), 1)
        
        gold_balance = max(0.0, gold_earned - gold_spent)
        
        data.append([
            i, cohort, p_type, session_length, level, round(gold_earned, 2), 
            round(gold_balance, 2), tenure, churned
        ])
        
    cols = ["PlayerID", "Cohort", "Persona", "AvgSessionLength", "LevelAchieved", 
            "TotalGoldEarned", "CurrentGoldBalance", "ActiveDays", "Churned"]
    return pd.DataFrame(data, columns=cols)

def calculate_player_survival(df):
    """Calculates custom Kaplan-Meier survival curves grouped by acquisition cohort."""
    cohorts = df['Cohort'].unique()
    curves = {}
    
    for cohort in cohorts:
        cohort_df = df[df['Cohort'] == cohort]
        times = np.sort(cohort_df['ActiveDays'].unique())
        if 0 not in times:
            times = np.insert(times, 0, 0)
            
        survival_prob = 1.0
        survival_curve = [1.0]
        timeline = [0]
        
        n_at_risk = len(cohort_df)
        churn_numeric = cohort_df['Churned'].values
        tenure_values = cohort_df['ActiveDays'].values
        
        for t in times[times > 0]:
            d = np.sum((tenure_values == t) & (churn_numeric == 1))
            c = np.sum((tenure_values == t) & (churn_numeric == 0))
            
            if n_at_risk > 0:
                survival_prob *= (1.0 - (d / n_at_risk))
            else:
                survival_prob = 0.0
                
            survival_curve.append(survival_prob)
            timeline.append(t)
            n_at_risk -= (d + c)
            
        curves[cohort] = (timeline, survival_curve)
        
    return curves

def segment_player_personas(df):
    """Uses K-Means clustering to partition player profiles based on session duration & level."""
    print("Clustering player behavior profiles via K-Means...")
    
    # Scale session length and level achieved
    X = df[['AvgSessionLength', 'LevelAchieved']].copy()
    X_scaled = (X - X.mean()) / X.std()
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Map clusters to profiles
    cluster_means = df.groupby('Cluster')['AvgSessionLength'].mean().sort_values(ascending=False)
    
    mapping = {
        cluster_means.index[0]: "Hardcore / Whales",
        cluster_means.index[1]: "Regular Grinders",
        cluster_means.index[2]: "Casual Explorers"
    }
    df['PredictedPersona'] = df['Cluster'].map(mapping)
    return df

def plot_and_save(df, survival_curves):
    """Generates player retention curves and session duration log-normal histograms."""
    # Plot 1: Kaplan-Meier Survival Curves
    plt.figure(figsize=(9, 6))
    for cohort, (timeline, survival_prob) in survival_curves.items():
        plt.step(timeline, np.array(survival_prob) * 100, where='post', label=f"Cohort: {cohort}", linewidth=2.5)
        
    plt.title('Player Cohort Retention (60-Day Survival Curves)')
    plt.xlabel('Days Active (Tenure)')
    plt.ylabel('Percentage of Players Active (%)')
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'player_survival_curves.png'), dpi=300)
    plt.close()
    
    # Plot 2: Log-normal session length distributions by persona
    plt.figure(figsize=(8, 5))
    sns.histplot(x='AvgSessionLength', hue='PredictedPersona', data=df, kde=True, bins=40, palette='Set1', element='step')
    plt.title('Log-Normal Distribution of Daily Session Lengths')
    plt.xlabel('Average Session Length (Minutes)')
    plt.ylabel('Player Count')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'session_duration_distribution.png'), dpi=300)
    plt.close()
    
    # Analyze gold balance economy (inflation metric: high level players accumulation)
    economy_summary = df.groupby('PredictedPersona').agg({
        'PlayerID': 'count',
        'LevelAchieved': 'mean',
        'TotalGoldEarned': 'mean',
        'CurrentGoldBalance': 'mean'
    }).rename(columns={'PlayerID': 'Count'})
    
    # Save Report
    with open(os.path.join(OUTPUT_DIR, 'liveops_balance_report.txt'), 'w') as f:
        f.write("=== Gaming Analytics: Live-Ops Economy & Retention Report ===\n\n")
        f.write("--- Player Segment Behavioral Analysis ---\n")
        f.write(economy_summary.to_string())
        f.write("\n\n")
        
        f.write("--- Virtual Economy Inflation Index ---\n")
        for persona, row in economy_summary.iterrows():
            inflation_ratio = row['CurrentGoldBalance'] / max(1.0, row['LevelAchieved'])
            f.write(f"- {persona:20} Gold Balance-to-Level Ratio: {inflation_ratio:.2f}\n")
        f.write("\n")
        
        f.write("--- Core Live-Ops Balancing Recommendations ---\n")
        f.write("1. Mitigate Hardcore Gold Inflation: Hardcore players accumulate large virtual gold balances\n")
        f.write("   relative to their level. Introduce high-level 'gold sinks' (e.g. rare cosmetic items, guild fees)\n")
        f.write("   to control virtual currency devaluation.\n")
        f.write("2. Paid Ads Retention Intervention: Survival curves show Paid Ads traffic has a steep dropout\n")
        f.write("   slope in the first 7 days. Redesign early onboarding tutorials to stabilize Day-7 retention.\n")
        
    print("Gaming reports and curves generated successfully.")

if __name__ == "__main__":
    df = generate_player_logs()
    df = segment_player_personas(df)
    survival_curves = calculate_player_survival(df)
    plot_and_save(df, survival_curves)
    print("Project 19 completed successfully!")
