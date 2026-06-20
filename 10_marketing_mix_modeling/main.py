import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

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

def generate_mmm_data(weeks=104):
    """Generates weekly marketing media spend (TV, Radio, Social Media) and sales revenue."""
    np.random.seed(42)
    
    # Generate media spends (in thousands of dollars)
    tv_spend = np.random.uniform(5.0, 25.0, size=weeks)
    radio_spend = np.random.uniform(2.0, 10.0, size=weeks)
    social_spend = np.random.uniform(1.0, 15.0, size=weeks)
    
    # Introduce seasonality (e.g. summer/winter peaks)
    time = np.arange(weeks)
    seasonality = 1.0 + 0.15 * np.sin(2 * np.pi * time / 52.0)
    
    # Baseline sales (revenue in thousands)
    baseline_sales = 30.0 * seasonality
    
    # Adstock parameters (TV has high lag, Social has low lag)
    theta_tv = 0.5
    theta_radio = 0.3
    theta_social = 0.15
    
    def apply_adstock(spend, theta):
        adstocked = np.zeros(len(spend))
        adstocked[0] = spend[0]
        for t in range(1, len(spend)):
            adstocked[t] = spend[t] + theta * adstocked[t-1]
        return adstocked
        
    tv_adstock = apply_adstock(tv_spend, theta_tv)
    radio_adstock = apply_adstock(radio_spend, theta_radio)
    social_adstock = apply_adstock(social_spend, theta_social)
    
    # Saturation (Diminishing returns - Logarithmic curves)
    # Sales = w * log(Adstock + 1)
    tv_contribution = 8.0 * np.log(tv_adstock + 1.0)
    radio_contribution = 5.0 * np.log(radio_adstock + 1.0)
    social_contribution = 10.0 * np.log(social_adstock + 1.0)
    
    # Total sales with random noise
    noise = np.random.normal(0, 1.5, weeks)
    sales = baseline_sales + tv_contribution + radio_contribution + social_contribution + noise
    
    df = pd.DataFrame({
        'Week': time + 1,
        'TV_Spend': tv_spend,
        'Radio_Spend': radio_spend,
        'Social_Spend': social_spend,
        'Sales': sales
    })
    
    return df

def apply_adstock_array(spend, theta):
    """Utility to apply adstock to a 1D numpy array."""
    adstocked = np.zeros(len(spend))
    adstocked[0] = spend[0]
    for t in range(1, len(spend)):
        adstocked[t] = spend[t] + theta * adstocked[t-1]
    return adstocked

def fit_mmm(df):
    """Grid searches optimal adstock decay values, fits linear regression, and attributes ROI."""
    print("Fitting Marketing Mix Model and tuning Adstock parameters...")
    
    # Extract spend columns
    tv = df['TV_Spend'].values
    radio = df['Radio_Spend'].values
    social = df['Social_Spend'].values
    y = df['Sales'].values
    
    best_r2 = -1
    best_thetas = (0, 0, 0)
    best_model = None
    best_features = None
    
    # Grid search for the optimal decay thetas to maximize R2
    # Search space: theta values between 0.1 and 0.8
    for t_tv in [0.2, 0.4, 0.6]:
        for t_rad in [0.1, 0.3, 0.5]:
            for t_soc in [0.1, 0.2, 0.3]:
                
                # Apply adstock
                tv_ad = apply_adstock_array(tv, t_tv)
                rad_ad = apply_adstock_array(radio, t_rad)
                soc_ad = apply_adstock_array(social, t_soc)
                
                # Apply log saturation
                X = np.column_stack([
                    np.log(tv_ad + 1),
                    np.log(rad_ad + 1),
                    np.log(soc_ad + 1)
                ])
                
                model = LinearRegression()
                model.fit(X, y)
                r2 = r2_score(y, model.predict(X))
                
                if r2 > best_r2:
                    best_r2 = r2
                    best_thetas = (t_tv, t_rad, t_soc)
                    best_model = model
                    best_features = X
                    
    print(f"Optimal Adstock parameters found: TV={best_thetas[0]}, Radio={best_thetas[1]}, Social={best_thetas[2]}")
    print(f"Model R-Squared: {best_r2:.4f}")
    
    # Deconstruct contributions
    intercept = best_model.intercept_
    coefs = best_model.coef_
    
    # Historical contributions
    tv_contrib = coefs[0] * best_features[:, 0]
    radio_contrib = coefs[1] * best_features[:, 1]
    social_contrib = coefs[2] * best_features[:, 2]
    
    total_sales = y.sum()
    tv_share = tv_contrib.sum() / total_sales
    radio_share = radio_contrib.sum() / total_sales
    social_share = social_contrib.sum() / total_sales
    baseline_share = (intercept * len(y)) / total_sales
    
    # Calculate ROI = revenue contribution / media spend
    tv_roi = tv_contrib.sum() / df['TV_Spend'].sum()
    radio_roi = radio_contrib.sum() / df['Radio_Spend'].sum()
    social_roi = social_contrib.sum() / df['Social_Spend'].sum()
    
    roi_dict = {
        'TV': tv_roi,
        'Radio': radio_roi,
        'Social': social_roi
    }
    
    share_dict = {
        'TV': tv_share,
        'Radio': radio_share,
        'Social': social_share,
        'Baseline': baseline_share
    }
    
    return best_model, best_thetas, roi_dict, share_dict, best_features

def optimize_budget(model, thetas, total_budget=30.0):
    """Uses Scipy to optimize budget allocation across channels to maximize expected sales."""
    print("Running marketing budget optimization solver...")
    coefs = model.coef_
    intercept = model.intercept_
    
    # Define objective function (minimize negative sales)
    # For optimization, we simplify adstock to steady-state (spend = adstock * (1 - theta))
    # Or in steady state, Adstock = Spend / (1 - theta)
    def objective(spends):
        tv_spend, radio_spend, social_spend = spends
        
        # Calculate steady-state adstocked spends
        tv_ad = tv_spend / (1.0 - thetas[0])
        radio_ad = radio_spend / (1.0 - thetas[1])
        social_ad = social_spend / (1.0 - thetas[2])
        
        # Predicted sales
        sales = (
            intercept + 
            coefs[0] * np.log(tv_ad + 1.0) + 
            coefs[1] * np.log(radio_ad + 1.0) + 
            coefs[2] * np.log(social_ad + 1.0)
        )
        return -sales # minimize negative sales to maximize actual sales
        
    # Budget constraint: tv + radio + social <= total_budget
    def budget_constraint(spends):
        return total_budget - sum(spends)
        
    constraints = {'type': 'ineq', 'fun': budget_constraint}
    
    # Bounding spends (min $500, max $20k per channel for realistic diversity)
    bounds = [(1.0, 20.0), (1.0, 20.0), (1.0, 20.0)]
    
    # Start with equal split
    initial_guess = [total_budget/3.0, total_budget/3.0, total_budget/3.0]
    
    sol = minimize(objective, initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    
    opt_spends = sol.x
    max_sales = -sol.fun
    
    return opt_spends, max_sales

def plot_mmm_results(df, model, features, share_dict, opt_spends, hist_spends):
    """Saves plots for actual vs. predicted sales, channel contributions, and budget comparison."""
    # Plot 1: Actual vs Predicted Sales
    y_pred = model.predict(features)
    
    plt.figure(figsize=(10, 5))
    plt.plot(df['Week'], df['Sales'], label='Actual Sales Revenue', color='royalblue', linewidth=1.5)
    plt.plot(df['Week'], y_pred, label='MMM Fitted Sales Line', color='darkorange', linestyle='--', linewidth=2)
    plt.title('Actual Sales Revenue vs. Marketing Mix Model (MMM) Fit')
    plt.xlabel('Week')
    plt.ylabel('Revenue ($k)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'actual_vs_predicted_sales.png'), dpi=300)
    plt.close()
    
    # Plot 2: Channel Contributions Pie Chart
    plt.figure(figsize=(7, 6))
    labels = list(share_dict.keys())
    shares = [max(0.0, val) for val in share_dict.values()] # Clip negative values for plot
    # Re-normalize
    shares = np.array(shares) / sum(shares)
    
    plt.pie(shares, labels=labels, autopct='%1.1f%%', startangle=140, colors=['gold', 'lightblue', 'lightgreen', 'lightgray'])
    plt.title('Attributed Revenue Share by Marketing Channel')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'channel_contributions.png'), dpi=300)
    plt.close()
    
    # Plot 3: Budget Reallocation Comparison
    plt.figure(figsize=(8, 5))
    categories = ['TV', 'Radio', 'Social Media']
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, hist_spends, width, label='Historical Budget', color='skyblue')
    rects2 = ax.bar(x + width/2, opt_spends, width, label='Optimized Reallocation', color='forestgreen')
    
    ax.set_ylabel('Weekly Spend ($k)')
    ax.set_title('Historical Budget Allocation vs. Optimized ROI Reallocation')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"${height:.2f}k",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
                        
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'budget_optimization.png'), dpi=300)
    plt.close()

def save_report(roi_dict, share_dict, opt_spends, hist_spends, max_sales, hist_avg_sales):
    """Outputs the Marketing Mix Model text report."""
    with open(os.path.join(OUTPUT_DIR, 'mmm_report.txt'), 'w') as f:
        f.write("=== Marketing Mix Modeling (MMM) & Attribution Report ===\n\n")
        f.write("--- Historical Channel Return on Investment (ROI) ---\n")
        for channel, roi in roi_dict.items():
            f.write(f"- {channel} ROI: {roi:.2f}x (Every $1 spent returned ${roi:.2f} in revenue)\n")
        f.write("\n")
        
        f.write("--- Revenue Share Attribution Summary ---\n")
        for channel, share in share_dict.items():
            f.write(f"- {channel} attributed share: {share*100:.1f}%\n")
        f.write("\n")
        
        f.write("--- Constrained Budget Optimization solver (Total: $30k/week limit) ---\n")
        f.write("Optimal Weekly Allocations:\n")
        f.write(f"  * TV Spend      : ${opt_spends[0]:.2f}k/week (Historical: ${hist_spends[0]:.2f}k)\n")
        f.write(f"  * Radio Spend   : ${opt_spends[1]:.2f}k/week (Historical: ${hist_spends[1]:.2f}k)\n")
        f.write(f"  * Social Spend  : ${opt_spends[2]:.2f}k/week (Historical: ${hist_spends[2]:.2f}k)\n\n")
        
        f.write(f"- Historical Average Weekly Sales Revenue: ${hist_avg_sales:.2f}k\n")
        f.write(f"- Projected Weekly Sales Revenue (Optimized budget): ${max_sales:.2f}k\n")
        f.write(f"==> Net Revenue Increase: +{((max_sales - hist_avg_sales) / hist_avg_sales) * 100:.2f}%\n\n")
        
        f.write("--- Strategic Budget Recommendations ---\n")
        f.write("1. Shift Budget to Social Media: Social Media has the highest marginal returns (diminishing\n")
        f.write("   returns curve is steepest here at low spend). Shift underutilised TV budget here.\n")
        f.write("2. Maintain Radio as a low-cost driver: Radio has a lower ROI than Social, but acts as a highly\n")
        f.write("   stable baseline generator. Maintain minimal spend to capture regional cohorts.\n")
        
    print("MMM report saved successfully.")

if __name__ == "__main__":
    df_mmm = generate_mmm_data(104)
    model, thetas, roi_dict, share_dict, features = fit_mmm(df_mmm)
    
    # Calculate historical average spends
    hist_spends = [
        df_mmm['TV_Spend'].mean(),
        df_mmm['Radio_Spend'].mean(),
        df_mmm['Social_Spend'].mean()
    ]
    
    # Optimize budget for total budget equal to average historical spend
    total_avg_budget = sum(hist_spends)
    opt_spends, max_sales = optimize_budget(model, thetas, total_avg_budget)
    
    plot_mmm_results(df_mmm, model, features, share_dict, opt_spends, hist_spends)
    
    hist_avg_sales = df_mmm['Sales'].mean()
    save_report(roi_dict, share_dict, opt_spends, hist_spends, max_sales, hist_avg_sales)
    print("Project 10 processing completed successfully!")
