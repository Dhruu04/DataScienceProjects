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

def omori_law_decay(k=100.0, c=0.5, p=1.05, days=30):
    """
    Computes Modified Omori Law for aftershock frequency decay:
    n(t) = k / (t + c)^p
    """
    t = np.linspace(0.1, days, 300)
    n_t = k / ((t + c)**p)
    cumulative_aftershocks = np.cumsum(n_t) * (days / 300.0)
    return t, n_t, cumulative_aftershocks

def peak_ground_acceleration_map(grid_size=60, mainshock_mag=7.2):
    """
    Computes Peak Ground Acceleration (PGA in %g) attenuation:
    ln(PGA) = c0 + c1*M - c2*ln(R + c3*exp(c4*M))
    """
    x = np.linspace(-50, 50, grid_size)
    y = np.linspace(-50, 50, grid_size)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2 + 10.0**2)  # Hypocentral distance (km)
    
    # Attenuation parameters
    ln_pga = 0.5 + 0.8 * mainshock_mag - 1.2 * np.log(R + 0.05 * np.exp(0.6 * mainshock_mag))
    pga_g = np.exp(ln_pga) * 10.0  # Convert to %g
    return X, Y, pga_g

def plot_seismic_outputs(t, n_t, cum_aftershocks, X, Y, pga_g):
    # Plot 1: Aftershock Decay Rate
    fig, ax1 = plt.subplots(figsize=(8, 5))
    color = '#e11d48'
    ax1.set_xlabel('Days Post Mainshock Event (t)')
    ax1.set_ylabel('Aftershock Rate n(t) [events/day]', color=color, fontweight='bold')
    ax1.plot(t, n_t, color=color, linewidth=2.5, label='Omori Decay Rate')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = '#4f46e5'
    ax2.set_ylabel('Cumulative Aftershock Count', color=color, fontweight='bold')
    ax2.plot(t, cum_aftershocks, color=color, linewidth=2.0, linestyle='--', label='Cumulative Count')
    ax2.tick_params(axis='y', labelcolor=color)
    
    ax1.set_title('Modified Omori Law Seismic Aftershock Frequency Decay')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "aftershock_decay_rate.png"), dpi=300)
    plt.close()
    
    # Plot 2: Peak Ground Acceleration Map
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cp = ax.contourf(X, Y, pga_g, levels=20, cmap='magma')
    fig.colorbar(cp, ax=ax, label='Peak Ground Acceleration (%g)')
    ax.scatter(0, 0, color='yellow', marker='*', s=300, edgecolor='black', label='Epicenter (M 7.2)', zorder=5)
    ax.set_title('Earthquake Peak Ground Acceleration (PGA) Attenuation Field')
    ax.set_xlabel('Distance East-West (km)')
    ax.set_ylabel('Distance North-South (km)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "peak_ground_acceleration_map.png"), dpi=300)
    plt.close()

def export_report(cum_aftershocks, pga_max):
    report = f"""==================================================
SEISMIC EARTHQUAKE AFTERSHOCK & HAZARD AUDIT
==================================================
Mainshock Magnitude: 7.2 Mw
Hypocentral Depth: 10.0 km
Omori Decay Parameters: k=100.0, c=0.5, p=1.05

HAZARD EVALUATION:
--------------------------------------------------
Predicted 30-Day Cumulative Aftershocks: {cum_aftershocks[-1]:.0f} events
Peak Ground Acceleration at Epicenter: {pga_max:.2f} %g
Building Structural Damage Threat Level: SEVERE (MMI VIII-IX)
=================================================="""
    with open(os.path.join(OUTPUT_DIR, "seismic_hazard_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    print("Executing Seismic Earthquake Hazard Modeling (Project 30)...")
    t, n_t, cum_events = omori_law_decay()
    X, Y, pga = peak_ground_acceleration_map()
    plot_seismic_outputs(t, n_t, cum_events, X, Y, pga)
    export_report(cum_events, np.max(pga))
    print("Project 30 completed successfully!")
