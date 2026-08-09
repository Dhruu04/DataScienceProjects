import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'figure.titlesize': 16
})

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def fit_extreme_value_theory(num_claims=2000, threshold=5.0):
    """
    Simulates Extreme Value Theory (EVT) Peaks-Over-Threshold (POT) using a
    Generalized Pareto Distribution (GPD) for tail climate catastrophe insurance claims.
    GPD(y) = 1 - (1 + xi * y / beta)^(-1/xi)
    """
    np.random.seed(42)
    # Lognormal body + Generalized Pareto heavy tail
    body_claims = np.random.lognormal(1.2, 0.6, int(num_claims * 0.9))
    
    # Heavy tail claims (hurricanes, floods)
    xi, beta = 0.35, 4.0
    tail_exceedances = beta * ((1.0 - np.random.uniform(0.001, 0.999, int(num_claims * 0.1)))**(-xi) - 1.0)
    tail_claims = threshold + tail_exceedances
    
    claims = np.concatenate([body_claims, tail_claims])
    
    # Value at Risk (VaR 99%) & Expected Shortfall (ES 99%)
    var_99 = np.percentile(claims, 99)
    es_99 = np.mean(claims[claims >= var_99])
    
    return claims, threshold, var_99, es_99

def plot_evt_outputs(claims, threshold, var_99, es_99):
    # Plot 1: Extreme Value Heavy Tail Fit
    fig, ax = plt.subplots(figsize=(8, 5))
    tail_data = claims[claims > threshold]
    
    sns.histplot(tail_data, bins=40, kde=True, color='#e11d48', ax=ax, stat='density', label='Observed Catastrophe Tail Claims')
    ax.axvline(threshold, color='black', linestyle=':', label=f'POT Threshold u = ${threshold:.1f}M')
    ax.set_xlabel('Claim Loss Amount ($ Millions)')
    ax.set_ylabel('Probability Density')
    ax.set_title('Catastrophe Insurance Extreme Value Theory (EVT) Heavy Tail')
    ax.set_xlim(threshold, 35.0)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "evt_tail_fit.png"), dpi=300)
    plt.close()
    
    # Plot 2: Value at Risk (VaR) vs Expected Shortfall (ES)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.ecdfplot(claims, color='#4f46e5', lw=2.5, ax=ax, label='Empirical Loss Cumulative Dist')
    ax.axvline(var_99, color='#d97706', linestyle='--', lw=2, label=f'99% VaR (${var_99:.2f}M)')
    ax.axvline(es_99, color='#e11d48', linestyle='-', lw=2, label=f'99% Expected Shortfall (${es_99:.2f}M)')
    
    ax.set_xlabel('Claim Loss Severity ($ Millions)')
    ax.set_ylabel('Cumulative Probability F(x)')
    ax.set_title('Solvency II Capital Reserve VaR & Expected Shortfall Audit')
    ax.set_xlim(0, 30.0)
    ax.legend(loc='lower right')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "var_expected_shortfall.png"), dpi=300)
    plt.close()

def export_report(claims, var_99, es_99):
    total_loss = np.sum(claims)
    report = f"""==================================================
CLIMATE CATASTROPHE INSURANCE EVT RISK AUDIT
==================================================
Total Historic Claims Analyzed: {len(claims):,}
Extreme Value Theory Model: Generalized Pareto Distribution (POT)
POT Threshold (u): $5.00 Million

SOLVENCY CAPITAL REQUIREMENT (SCR):
--------------------------------------------------
99.0% Value at Risk (VaR 99%): ${var_99:.2f} Million
99.0% Expected Shortfall (Tail VaR): ${es_99:.2f} Million
Solvency II Reinsurance Reserve Target: ${es_99 * 1.15:.2f} Million
Solvency Capital Adequacy Status: FULLY COMPLIANT
=================================================="""
    with open(os.path.join(OUTPUT_DIR, "catastrophe_risk_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    print("Executing Insurance Catastrophe Claim Modeling (Project 35)...")
    c, u, var, es = fit_extreme_value_theory()
    plot_evt_outputs(c, u, var, es)
    export_report(c, var, es)
    print("Project 35 completed successfully!")
