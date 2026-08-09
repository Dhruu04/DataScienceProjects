import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.sans-serif': 'Inter',
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'figure.titlesize': 16
})

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def jensen_wake_model(u0=12.0, a=0.33, kw=0.075, r1=40.0, x_max=1000):
    """
    Computes Jensen Aerodynamic Wake Deficit model downstream of a wind turbine:
    u(x) = u0 * (1 - (2*a) / (1 + (kw * x / r1))^2)
    """
    x = np.linspace(10, x_max, 200)
    u_x = u0 * (1.0 - (2.0 * a) / (1.0 + (kw * x / r1))**2)
    velocity_deficit = (u0 - u_x) / u0 * 100
    return x, u_x, velocity_deficit

def simulate_wind_farm_grid(num_turbines=4, spacing=200):
    """Simulates cumulative power loss across 4 turbines in a row due to wake deficits."""
    u0 = 12.0
    a = 0.33
    kw = 0.075
    r1 = 40.0
    
    speeds = [u0]
    for i in range(1, num_turbines):
        x = spacing
        u_prev = speeds[-1]
        u_next = u_prev * (1.0 - (2.0 * a) / (1.0 + (kw * x / r1))**2)
        speeds.append(u_next)
        
    # Power is proportional to u^3
    rho_air = 1.225
    area = np.pi * r1**2
    cp = 0.45
    powers_kw = [0.5 * rho_air * area * (s**3) * cp / 1000.0 for s in speeds]
    return speeds, powers_kw

def plot_wind_outputs(x, u_x, velocity_deficit, speeds, powers_kw):
    # Plot 1: Downstream Velocity Recovery Curve
    fig, ax1 = plt.subplots(figsize=(8, 5))
    color = '#0284c7'
    ax1.set_xlabel('Downstream Distance x (meters)')
    ax1.set_ylabel('Wind Speed u(x) [m/s]', color=color, fontweight='bold')
    ax1.plot(x, u_x, color=color, linewidth=2.5, label='Wake Wind Speed (m/s)')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = '#e11d48'
    ax2.set_ylabel('Velocity Deficit (%)', color=color, fontweight='bold')
    ax2.plot(x, velocity_deficit, color=color, linewidth=2.0, linestyle='--', label='Deficit (%)')
    ax2.tick_params(axis='y', labelcolor=color)
    
    ax1.set_title('Jensen Aerodynamic Wind Turbine Wake Deficit Recovery')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "wind_farm_wake_deficits.png"), dpi=300)
    plt.close()
    
    # Plot 2: Turbine Array Power Yield Loss
    fig, ax = plt.subplots(figsize=(8, 5))
    turbines = [f"T{i+1}" for i in range(len(powers_kw))]
    bars = ax.bar(turbines, powers_kw, color=['#4f46e5', '#6366f1', '#818cf8', '#a5b4fc'])
    ax.set_xlabel('Wind Turbine Position in Array')
    ax.set_ylabel('Generated Electrical Power (kW)')
    ax.set_title('Wind Farm Array Power Deficit (P ∝ u³)')
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.0f} kW',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')
                    
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "power_production_comparison.png"), dpi=300)
    plt.close()

def export_report(powers_kw):
    ideal_power = powers_kw[0] * len(powers_kw)
    actual_power = sum(powers_kw)
    efficiency = (actual_power / ideal_power) * 100
    
    report = f"""==================================================
WIND FARM JENSEN WAKE DEFICIT & POWER AUDIT
==================================================
Freestream Wind Velocity (u0): 12.0 m/s
Rotor Radius (r1): 40.0 meters
Wake Decay Constant (kw): 0.075 (Onshore)
Turbine Array Spacing: 200 meters (5D Spacing)

POWER YIELD ANALYSIS:
--------------------------------------------------
Turbine 1 Power (Unwaked): {powers_kw[0]:.1f} kW
Turbine 4 Power (Full Wake): {powers_kw[-1]:.1f} kW
Total Array Output: {actual_power:.1f} kW
Wind Farm Aerodynamic Efficiency: {efficiency:.2f}%
================================="""
    with open(os.path.join(OUTPUT_DIR, "wind_wake_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    print("Executing Wind Turbine Wake Effect Modeling (Project 29)...")
    x, u_x, def_pct = jensen_wake_model()
    spds, pwrs = simulate_wind_farm_grid()
    plot_wind_outputs(x, u_x, def_pct, spds, pwrs)
    export_report(pwrs)
    print("Project 29 completed successfully!")
