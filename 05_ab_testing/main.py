import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.stats.api as sms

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

def generate_ab_data(num_samples=10000):
    """Generates realistic A/B testing user data with control and treatment differences."""
    np.random.seed(42)
    
    # 50/50 split
    groups = np.random.choice(["Control", "Treatment"], size=num_samples, p=[0.5, 0.5])
    devices = np.random.choice(["Desktop", "Mobile", "Tablet"], size=num_samples, p=[0.5, 0.4, 0.1])
    
    data = []
    for i in range(num_samples):
        group = groups[i]
        device = devices[i]
        user_id = 100000 + i
        
        # Base conversion rates: Control (4.5%), Treatment (5.8%)
        if group == "Control":
            p_conv = 0.045
            mean_duration = 120.0 # seconds
        else:
            p_conv = 0.058 # 1.3% absolute lift
            mean_duration = 135.0 # increased engagement
            
        # Add device-specific variation
        if device == "Mobile":
            p_conv *= 0.9
            mean_duration *= 0.85
        elif device == "Desktop":
            p_conv *= 1.1
            mean_duration *= 1.15
            
        converted = 1 if np.random.rand() < p_conv else 0
        session_duration = max(10.0, np.random.exponential(mean_duration))
        
        data.append([user_id, group, converted, device, round(session_duration, 1)])
        
    cols = ["UserID", "Group", "Converted", "Device", "SessionDuration"]
    return pd.DataFrame(data, columns=cols)

def perform_statistical_tests(df):
    """Executes Z-Test for proportions, Chi-Square, and T-Test on session duration."""
    print("Performing statistical significance testing...")
    
    control = df[df['Group'] == 'Control']
    treatment = df[df['Group'] == 'Treatment']
    
    n_con = len(control)
    n_treat = len(treatment)
    
    conv_con = control['Converted'].sum()
    conv_treat = treatment['Converted'].sum()
    
    p_con = conv_con / n_con
    p_treat = conv_treat / n_treat
    
    # 1. Z-test for proportions
    # Pooled conversion rate
    p_pooled = (conv_con + conv_treat) / (n_con + n_treat)
    se_pooled = np.sqrt(p_pooled * (1 - p_pooled) * (1/n_con + 1/n_treat))
    z_stat = (p_treat - p_con) / se_pooled
    z_p_val = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))
    
    # 2. Chi-Square Test
    contingency_table = pd.crosstab(df['Group'], df['Converted'])
    chi2_stat, chi2_p_val, _, _ = stats.chi2_contingency(contingency_table)
    
    # 3. T-test on Session Duration
    t_stat, t_p_val = stats.ttest_ind(
        control['SessionDuration'], 
        treatment['SessionDuration'], 
        equal_var=False
    )
    
    return {
        'n_con': n_con, 'n_treat': n_treat,
        'conv_con': conv_con, 'conv_treat': conv_treat,
        'p_con': p_con, 'p_treat': p_treat,
        'z_stat': z_stat, 'z_p_val': z_p_val,
        'chi2_stat': chi2_stat, 'chi2_p_val': chi2_p_val,
        't_stat': t_stat, 't_p_val': t_p_val,
        'mean_dur_con': control['SessionDuration'].mean(),
        'mean_dur_treat': treatment['SessionDuration'].mean()
    }

def perform_bootstrap(df, num_rounds=3000):
    """Calculates bootstrap distribution of conversion differences to map confidence intervals."""
    print("Performing Bootstrap resampling...")
    control = df[df['Group'] == 'Control']['Converted'].values
    treatment = df[df['Group'] == 'Treatment']['Converted'].values
    
    n_con = len(control)
    n_treat = len(treatment)
    
    diffs = []
    for _ in range(num_rounds):
        boot_con = np.random.choice(control, size=n_con, replace=True)
        boot_treat = np.random.choice(treatment, size=n_treat, replace=True)
        diffs.append(boot_treat.mean() - boot_con.mean())
        
    diffs = np.array(diffs)
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    
    return diffs, ci_lower, ci_upper

def plot_power_analysis():
    """Generates and saves the Sample Size Power Analysis curve."""
    print("Generating Power Analysis curves...")
    # Power analysis configuration
    effect_size = sms.proportion_effectsize(0.045, 0.055) # 1% absolute MDE
    power_analysis = sms.NormalIndPower()
    
    sample_sizes = np.arange(1000, 25000, 1000)
    powers = [power_analysis.solve_power(effect_size=effect_size, nobs1=n, alpha=0.05, power=None) for n in sample_sizes]
    
    plt.figure(figsize=(8, 5))
    plt.plot(sample_sizes, powers, color='indigo', marker='o', linewidth=2)
    plt.axhline(y=0.8, color='crimson', linestyle='--', label='Target Power (80%)')
    
    # Find sample size corresponding to 80% power
    req_n = power_analysis.solve_power(effect_size=effect_size, nobs1=None, alpha=0.05, power=0.8)
    plt.axvline(x=req_n, color='darkorange', linestyle=':', label=f'Required Sample size: {int(np.ceil(req_n))}/group')
    
    plt.title('Statistical Power vs. Sample Size per Group (for 1% MDE)')
    plt.xlabel('Sample Size per Group')
    plt.ylabel('Power')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'power_analysis.png'), dpi=300)
    plt.close()
    
    return int(np.ceil(req_n))

def plot_results(df, stats_results, boot_diffs, ci_lower, ci_upper):
    """Saves plots for conversion rate comparison and bootstrap distribution."""
    # Plot 1: Conversion rates with 95% CI error bars
    p_con = stats_results['p_con']
    p_treat = stats_results['p_treat']
    
    # CI = z * sqrt(p(1-p)/n)
    ci_con = 1.96 * np.sqrt(p_con * (1 - p_con) / stats_results['n_con'])
    ci_treat = 1.96 * np.sqrt(p_treat * (1 - p_treat) / stats_results['n_treat'])
    
    plt.figure(figsize=(6, 5))
    x_labels = ['Control', 'Treatment']
    y_values = [p_con * 100, p_treat * 100]
    errors = [ci_con * 100, ci_treat * 100]
    
    sns.barplot(x=x_labels, y=y_values, palette='Set2')
    plt.errorbar(x=[0, 1], y=y_values, yerr=errors, fmt='none', c='black', capsize=8, elinewidth=2)
    
    plt.title('Conversion Rates with 95% Confidence Intervals')
    plt.ylabel('Conversion Rate (%)')
    plt.ylim(0, max(y_values) * 1.3)
    
    # Annotate bars
    for idx, val in enumerate(y_values):
        plt.text(idx, val + errors[idx] + 0.2, f"{val:.2f}%", ha='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'conversion_rates.png'), dpi=300)
    plt.close()
    
    # Plot 2: Bootstrap Differences Histogram
    plt.figure(figsize=(9, 5.5))
    sns.histplot(boot_diffs * 100, kde=True, color='purple', bins=40, stat='density')
    plt.axvline(x=0, color='gray', linestyle='--', label='No Effect Line')
    plt.axvline(x=ci_lower * 100, color='red', linestyle=':', label=f'95% CI Lower ({ci_lower*100:.3f}%)')
    plt.axvline(x=ci_upper * 100, color='red', linestyle=':', label=f'95% CI Upper ({ci_upper*100:.3f}%)')
    plt.axvline(x=(p_treat - p_con) * 100, color='green', linestyle='-', label=f'Observed Lift ({(p_treat-p_con)*100:.3f}%)')
    
    plt.title('Bootstrap Distribution of Conversion Rate Lift (%)')
    plt.xlabel('Absolute Lift (%)')
    plt.ylabel('Probability Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'bootstrap_distributions.png'), dpi=300)
    plt.close()

def save_report(stats_results, ci_lower, ci_upper, req_n):
    """Outputs the A/B Testing text report."""
    lift_abs = stats_results['p_treat'] - stats_results['p_con']
    lift_rel = lift_abs / stats_results['p_con']
    
    is_sig = stats_results['z_p_val'] < 0.05
    conclusion = "REJECT the Null Hypothesis. The Treatment group shows statistically significant improvement." if is_sig else "FAIL TO REJECT the Null Hypothesis. No statistically significant difference detected."
    
    with open(os.path.join(OUTPUT_DIR, 'ab_test_report.txt'), 'w') as f:
        f.write("=== A/B Testing & Optimization Significance Report ===\n\n")
        f.write(f"Control Size: {stats_results['n_con']} users, Conversions: {stats_results['conv_con']} ({stats_results['p_con']*100:.3f}%)\n")
        f.write(f"Treatment Size: {stats_results['n_treat']} users, Conversions: {stats_results['conv_treat']} ({stats_results['p_treat']*100:.3f}%)\n\n")
        
        f.write(f"Observed Lift (Absolute): {lift_abs*100:.3f}%\n")
        f.write(f"Observed Lift (Relative): {lift_rel*100:.2f}%\n")
        f.write(f"95% Bootstrap Confidence Interval of Lift: [{ci_lower*100:.3f}%, {ci_upper*100:.3f}%]\n\n")
        
        f.write("--- Hypothesis Testing Statistics ---\n")
        f.write(f"1. Proportion Z-Test (Conversion outcome):\n")
        f.write(f"   - Z-Statistic: {stats_results['z_stat']:.3f}\n")
        f.write(f"   - P-Value: {stats_results['z_p_val']:.6f} {'(Significant)' if stats_results['z_p_val'] < 0.05 else '(Not Significant)'}\n")
        f.write(f"2. Chi-Square Contingency Test:\n")
        f.write(f"   - Chi2-Statistic: {stats_results['chi2_stat']:.3f}\n")
        f.write(f"   - P-Value: {stats_results['chi2_p_val']:.6f}\n")
        f.write(f"3. Independent Welch's T-Test (Engagement Session Duration):\n")
        f.write(f"   - Control Duration: {stats_results['mean_dur_con']:.1f}s, Treatment Duration: {stats_results['mean_dur_treat']:.1f}s\n")
        f.write(f"   - T-Statistic: {stats_results['t_stat']:.3f}\n")
        f.write(f"   - P-Value: {stats_results['t_p_val']:.6f}\n\n")
        
        f.write("--- Power Analysis Parameters ---\n")
        f.write(f"- Minimum Detectable Effect (MDE) set at: 1.0% absolute conversion difference\n")
        f.write(f"- Required Sample size per group (for 80% Power at 5% alpha): {req_n} users\n")
        f.write(f"- Experiment Status: {'Sufficient sample size' if stats_results['n_con'] >= req_n else 'Underpowered sample size'}\n\n")
        
        f.write("--- Final Conclusion & Recommendation ---\n")
        f.write(conclusion)
        
    print("A/B Testing report saved successfully.")

if __name__ == "__main__":
    df = generate_ab_data(12000)
    stats_results = perform_statistical_tests(df)
    boot_diffs, ci_lower, ci_upper = perform_bootstrap(df)
    req_n = plot_power_analysis()
    plot_results(df, stats_results, boot_diffs, ci_lower, ci_upper)
    save_report(stats_results, ci_lower, ci_upper, req_n)
    print("Project 5 processing completed successfully!")
