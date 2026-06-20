import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import seaborn as sns

# Set style for premium plots
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16
})

# Physics constants
R_earth = 6378.137e3  # Earth radius in meters
v_esc = 11.19e3       # Earth escape velocity in m/s
rho_asteroid = 3000.0 # Average asteroid density in kg/m^3
Megaton_TNT = 4.184e15 # Joules in one Megaton of TNT

def calculate_torino_scale(prob, energy_mt):
    """
    Determines the Torino Scale rating (0 to 10) based on collision probability
    and impact kinetic energy in Megatons of TNT.
    """
    if prob < 1e-8:
        return 0
        
    # Standard Torino Scale logic
    if energy_mt < 1.0:
        if prob < 0.01:
            return 0
        else:
            return 1
    elif 1.0 <= energy_mt < 10.0:
        if prob < 1e-4:
            return 0
        elif prob < 0.01:
            return 1
        elif prob < 0.99:
            return 2
        else:
            return 8
    elif 10.0 <= energy_mt < 100.0:
        if prob < 1e-4:
            return 0
        elif prob < 0.01:
            return 1
        elif prob < 0.10:
            return 2
        elif prob < 0.99:
            return 3
        else:
            return 8
    elif 100.0 <= energy_mt < 10000.0:
        if prob < 1e-6:
            return 0
        elif prob < 1e-4:
            return 1
        elif prob < 0.01:
            return 3
        elif prob < 0.99:
            return 4
        else:
            return 9
    else:  # energy_mt >= 10000.0 (Global catastrophe)
        if prob < 1e-6:
            return 0
        elif prob < 1e-4:
            return 1
        elif prob < 0.01:
            return 4
        elif prob < 0.99:
            return 5
        else:
            return 10

def simulate_impact_bplane():
    """
    Simulates a close encounter in the b-plane (target plane).
    Drawn from a multivariate normal distribution of uncertainty coordinates
    due to orbit determination covariance.
    """
    print("[Simulator] Propagating asteroid state vector uncertainties...")
    np.random.seed(42)
    N = 15000  # Number of Monte Carlo runs
    
    # Nominal close approach parameters in the b-plane (in meters)
    # Let's design a close approach with nominal offset (x_mean, y_mean) close to Earth
    # to get a small but non-zero collision probability (~1.2%)
    x_mean = 8500.0 * 1e3   # 8500 km nominal offset in b_x
    y_mean = -5500.0 * 1e3  # -5500 km nominal offset in b_y
    
    # Covariance Matrix: uncertainty in orbit determination
    # sigma_x = 12000 km, sigma_y = 6000 km, correlation rho = -0.6
    sigma_x = 10500.0 * 1e3
    sigma_y = 5200.0 * 1e3
    rho = -0.55
    cov_xy = rho * sigma_x * sigma_y
    
    cov = np.array([
        [sigma_x**2, cov_xy],
        [cov_xy, sigma_y**2]
    ])
    
    # Draw Monte Carlo points
    b_points = np.random.multivariate_normal([x_mean, y_mean], cov, N)
    
    # Asteroid physical characteristics
    diameter = 240.0   # Diameter in meters (Apollo-class asteroid)
    radius = diameter / 2.0
    v_infinity = 14.5 * 1e3  # Relative velocity at infinity in m/s (14.5 km/s)
    
    # Calculate mass: volume * density
    volume = (4.0 / 3.0) * np.pi * radius**3
    mass = volume * rho_asteroid
    
    # Effective collision radius accounting for gravitational focusing:
    # Reff = R_earth * sqrt(1 + (v_esc / v_inf)^2)
    focusing_factor = np.sqrt(1.0 + (v_esc / v_infinity)**2)
    R_eff = R_earth * focusing_factor
    
    # Compute distances to center of Earth (origin in b-plane)
    distances = np.sqrt(b_points[:, 0]**2 + b_points[:, 1]**2)
    
    # Detect impacts
    collisions = distances <= R_eff
    n_collisions = np.sum(collisions)
    prob_impact = n_collisions / N
    
    # Impact Velocity: conservation of energy
    # v_imp = sqrt(v_inf^2 + v_esc^2)
    v_impact = np.sqrt(v_infinity**2 + v_esc**2)
    
    # Kinetic Energy: E = 0.5 * m * v^2
    ke_joules = 0.5 * mass * v_impact**2
    ke_megatons = ke_joules / Megaton_TNT
    
    # Torino Scale rating
    torino_rating = calculate_torino_scale(prob_impact, ke_megatons)
    
    return {
        "N": N,
        "b_points": b_points,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "cov": cov,
        "diameter": diameter,
        "mass": mass,
        "v_infinity": v_infinity,
        "v_impact": v_impact,
        "R_eff": R_eff,
        "distances": distances,
        "collisions": collisions,
        "prob_impact": prob_impact,
        "energy_mt": ke_megatons,
        "torino_rating": torino_rating
    }

def save_and_plot(res, output_dir):
    """
    Saves Monte Carlo collision statistics, Torino score maps, and b-plane scatter plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Output 1: Save Detailed Planetary Defense Report
    report_path = os.path.join(output_dir, "asteroid_collision_report.txt")
    print(f"[Pipeline] Exporting technical report to: {report_path}")
    with open(report_path, "w") as f:
        f.write("=========================================================================\n")
        f.write("             PLANETARY DEFENSE COLLISION RISK ANALYSIS REPORT            \n")
        f.write("=========================================================================\n\n")
        f.write("1. TARGET ASTEROID PHYSICAL PROPERTIES:\n")
        f.write("---------------------------------------\n")
        f.write(f"  Diameter:                   {res['diameter']:.1f} meters\n")
        f.write(f"  Estimated Mass:             {res['mass']:.2e} kg\n")
        f.write(f"  Relative Velocity (v_inf):  {res['v_infinity']/1e3:.2f} km/s\n")
        f.write(f"  Impact Velocity (v_imp):    {res['v_impact']/1e3:.2f} km/s (Gravitational Acceleration)\n")
        f.write(f"  Potential Impact Energy:    {res['energy_mt']:.2f} Megatons of TNT\n\n")
        
        f.write("2. CLOSE APPROACH & COLLISION PROBABILITY:\n")
        f.write("------------------------------------------\n")
        f.write(f"  Nominal Target Position:    ({res['x_mean']/1e3:.1f}, {res['y_mean']/1e3:.1f}) km in b-plane\n")
        f.write(f"  Nominal Miss Distance:      {np.sqrt(res['x_mean']**2 + res['y_mean']**2)/1e3:.2f} km\n")
        f.write(f"  Earth Physical Radius:      {R_earth/1e3:.2f} km\n")
        f.write(f"  Gravitational Focus Factor: {res['R_eff']/R_earth:.3f}x effective cross-section increase\n")
        f.write(f"  Effective Collision Radius: {res['R_eff']/1e3:.2f} km\n")
        f.write(f"  Monte Carlo Runs (N):       {res['N']}\n")
        f.write(f"  Recorded Collisions:        {np.sum(res['collisions'])} hits\n")
        f.write(f"  Collision Probability (Pc): {res['prob_impact']:.5f} ({res['prob_impact']*100.0:.3f}%)\n\n")
        
        f.write("3. HAZARD CLASSIFICATION:\n")
        f.write("-------------------------\n")
        f.write(f"  Torino Scale Rating:        {res['torino_rating']}\n")
        
        # Explain Torino scale rating
        scale_desc = {
            0: "No Hazard (The likelihood of collision is zero, or is so low as to be effectively zero.)",
            1: "Normal (A routine discovery in which a near-Earth pass is predicted that poses no unusual level of danger.)",
            2: "Meriting Attention (A discovery, which may become routine with further observations, of a close but not highly unusual pass.)",
            3: "Attention by Astronomers (A close encounter, with a 1% or greater chance of collision capable of localized destruction.)",
            4: "Attention by Astronomers (A close encounter, with a 1% or greater chance of collision capable of regional devastation.)",
            5: "Threatening (A close encounter posing a serious, but still uncertain threat of regional devastation.)",
            10: "Certain Collision (A collision is certain, capable of causing global climatic catastrophe.)"
        }
        desc = scale_desc.get(res['torino_rating'], "Threatening / Certain Impact")
        f.write(f"  Description:                {desc}\n")
        f.write("  Action Required:            Increase astronomer tracking frequency to refine orbit covariance.\n")
        f.write("=========================================================================\n")

    # Output 2: Plot b-plane scatter plot with uncertainty ellipses
    plt.figure(figsize=(10, 10))
    # Earth effective collision boundary
    earth_eff = plt.Circle((0, 0), res["R_eff"] / 1e3, color="royalblue", alpha=0.3, label="Earth (Effective Collision Cross-section)")
    earth_phys = plt.Circle((0, 0), R_earth / 1e3, edgecolor="navy", facecolor="none", linestyle="--", label="Earth Physical Radius")
    plt.gca().add_patch(earth_eff)
    plt.gca().add_patch(earth_phys)
    
    # Scatter plot of trajectories
    pts = res["b_points"] / 1e3  # convert to km
    plt.scatter(pts[~res["collisions"], 0], pts[~res["collisions"], 1], color="darkgray", s=1, alpha=0.4, label="Safe Trajectories")
    plt.scatter(pts[res["collisions"], 0], pts[res["collisions"], 1], color="crimson", s=3, alpha=0.8, label="Impact Trajectories")
    
    # Plot nominal point
    plt.scatter(res["x_mean"]/1e3, res["y_mean"]/1e3, color="lime", marker="x", s=80, zorder=10, label="Nominal Path Coordinate")
    
    # Add Covariance Ellipses (1-sigma, 2-sigma, 3-sigma)
    cov = res["cov"] / 1e6  # convert to km^2
    w, v = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(v[1, 0], v[0, 0]))
    # Width and height of ellipse are twice the square root of eigenvalues
    for n_sig in [1, 2, 3]:
        ell = Ellipse(xy=(res["x_mean"]/1e3, res["y_mean"]/1e3),
                      width=2 * n_sig * np.sqrt(w[0]),
                      height=2 * n_sig * np.sqrt(w[1]),
                      angle=angle,
                      edgecolor="darkviolet", facecolor="none", lw=1.5, linestyle=":",
                      label=f"{n_sig}-sigma Covariance Ellipse" if n_sig==1 else "")
        plt.gca().add_patch(ell)
        
    plt.axis("equal")
    plt.xlim(-50000, 50000)
    plt.ylim(-50000, 50000)
    plt.title(f"Planetary Defense: Asteroid Close Approach b-plane Uncertainty\nCollision Probability: {res['prob_impact']*100.0:.3f}% (Torino Scale: {res['torino_rating']})")
    plt.xlabel("b_x Coordinate in Target Plane (km)")
    plt.ylabel("b_y Coordinate in Target Plane (km)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "bplane_impact_mapping.png"), dpi=200)
    plt.close()

    # Output 3: Histogram of close-approach distances
    plt.figure(figsize=(10, 5))
    dist_km = res["distances"] / 1e3
    reff_km = res["R_eff"] / 1e3
    
    plt.hist(dist_km, bins=60, color="teal", alpha=0.7, edgecolor="darkcyan")
    plt.axvline(reff_km, color="crimson", lw=2, linestyle="--", label=f"Earth Collision Radius ({reff_km:.1f} km)")
    plt.title("Distribution of Asteroid Close-Approach Miss Distances")
    plt.xlabel("Miss Distance (km)")
    plt.ylabel("Monte Carlo Draw Counts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "miss_distance_distribution.png"), dpi=200)
    plt.close()
    
    # Output 4: Torino Scale Matrix Heatmap
    plt.figure(figsize=(10, 6))
    # Draw Torino scale zones
    # We will map a grid of Energy vs Probability and highlight where this target lies
    energy_grid = np.logspace(-1, 5, 200)
    prob_grid = np.logspace(-9, 0, 200)
    
    X_p, Y_e = np.meshgrid(prob_grid, energy_grid)
    Z_t = np.zeros_like(X_p)
    
    for i in range(len(energy_grid)):
        for j in range(len(prob_grid)):
            Z_t[i, j] = calculate_torino_scale(prob_grid[j], energy_grid[i])
            
    plt.contourf(X_p, Y_e, Z_t, levels=[-0.5, 0.5, 1.5, 4.5, 7.5, 10.5], 
                 colors=["#b4f0b4", "#ffffaa", "#ffcc66", "#ff9966", "#ff4444"])
                 
    # Highlight current asteroid
    plt.scatter(res["prob_impact"], res["energy_mt"], color="navy", edgecolor="white", s=150, zorder=10, label="Target Asteroid")
    
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Collision Probability (Pc)")
    plt.ylabel("Kinetic Impact Energy (Megatons)")
    plt.title(f"Torino Scale Hazard Matrix (Target Classified as Torino Level: {res['torino_rating']})")
    
    # Add text labels on the matrix color categories
    plt.text(1e-8, 1e4, "No Hazard (0)", fontsize=12, color="green", fontweight="bold")
    plt.text(1e-3, 0.2, "Normal (1)", fontsize=12, color="olive", fontweight="bold")
    plt.text(1e-2, 50, "Threatening", fontsize=12, color="darkred", fontweight="bold")
    
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "torino_hazard_matrix.png"), dpi=200)
    plt.close()

    print("[Pipeline] Planetary defense plots and figures saved successfully.")

def main():
    print("=================================================================")
    print("    STARTING PLANETARY DEFENSE ASTEROID COLLISION SOLVER")
    print("=================================================================")
    
    # 1. Simulating b-plane encounters via Monte Carlo
    results = simulate_impact_bplane()
    
    # 2. Saving reports and plots
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    save_and_plot(results, output_dir)
    
    print("\n[SUCCESS] Project 24 Asteroid Collision risk calculation completed.")
    print("=================================================================\n")

if __name__ == "__main__":
    main()
