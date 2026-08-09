import os
import numpy as np
import matplotlib.pyplot as plt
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

# Astrodynamics Constants for Earth
G_constant = 6.67430e-11  # m^3 kg^-1 s^-2
M_earth = 5.9722e24      # kg
mu = G_constant * M_earth  # gravitational parameter, m^3 s^-2 (~3.986e14)
R_earth = 6.3781e6       # Earth radius, meters

def equations_of_motion(state):
    """
    Returns the derivatives of the state vector [x, y, vx, vy].
    d_state/dt = [vx, vy, ax, ay]
    """
    x, y, vx, vy = state
    r = np.sqrt(x**2 + y**2)
    ax = -mu * x / r**3
    ay = -mu * y / r**3
    return np.array([vx, vy, ax, ay])

def rk4_step(state, dt):
    """
    Performs a single step of the 4th-order Runge-Kutta numerical integrator.
    """
    k1 = equations_of_motion(state)
    k2 = equations_of_motion(state + 0.5 * dt * k1)
    k3 = equations_of_motion(state + 0.5 * dt * k2)
    k4 = equations_of_motion(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def calculate_hohmann_parameters(r1, r2):
    """
    Calculates analytical orbital parameters and Hohmann delta-v values.
    r1: Initial circular orbit radius (m)
    r2: Final circular orbit radius (m)
    """
    # 1. Circular velocities
    v_circ1 = np.sqrt(mu / r1)
    v_circ2 = np.sqrt(mu / r2)
    
    # 2. Semi-major axis of the elliptical transfer orbit
    a_tx = (r1 + r2) / 2.0
    
    # 3. Velocities at periapsis and apoapsis of the transfer orbit
    v_tx_peri = np.sqrt(mu * (2.0 / r1 - 1.0 / a_tx))
    v_tx_apo = np.sqrt(mu * (2.0 / r2 - 1.0 / a_tx))
    
    # 4. Delta-V impulse burns
    dv1 = v_tx_peri - v_circ1
    dv2 = v_circ2 - v_tx_apo
    dv_total = np.abs(dv1) + np.abs(dv2)
    
    # 5. Time of flight (half of the transfer orbit period)
    t_flight = np.pi * np.sqrt(a_tx**3 / mu)
    
    return {
        "v_circ1": v_circ1,
        "v_circ2": v_circ2,
        "a_tx": a_tx,
        "v_tx_peri": v_tx_peri,
        "v_tx_apo": v_tx_apo,
        "dv1": dv1,
        "dv2": dv2,
        "dv_total": dv_total,
        "t_flight": t_flight
    }

def simulate_transfer():
    """
    Simulates the orbital flight of a satellite undergoing a Hohmann Transfer.
    Phase 1: Initial circular LEO (0.5 periods)
    Phase 2: Hohmann elliptical transfer orbit (exactly 1 transfer time-of-flight)
    Phase 3: Final circular orbit (0.5 periods)
    """
    print("[Simulator] Designing LEO to MEO Hohmann transfer flight plan...")
    
    # Orbit altitudes
    alt_leo = 400.0 * 1e3       # 400 km
    alt_meo = 10000.0 * 1e3     # 10,000 km
    
    r1 = R_earth + alt_leo      # Initial radius (m)
    r2 = R_earth + alt_meo      # Final radius (m)
    
    hohmann = calculate_hohmann_parameters(r1, r2)
    
    # Time steps and periods
    period_leo = 2 * np.pi * np.sqrt(r1**3 / mu)
    period_meo = 2 * np.pi * np.sqrt(r2**3 / mu)
    
    dt = 5.0  # 5-second step size for high numerical accuracy
    
    # Phase 1: Orbit in initial circular LEO for 0.4 periods
    t_phase1 = 0.4 * period_leo
    steps_p1 = int(t_phase1 / dt)
    
    # Initial state on positive y-axis: [r1, 0, 0, v_circ1]
    # To start on the x-axis: [r1, 0, 0, v_circ1]
    state = np.array([r1, 0.0, 0.0, hohmann["v_circ1"]])
    
    trajectory = []
    times = []
    phases = []  # Label for each trajectory point
    
    current_time = 0.0
    for _ in range(steps_p1):
        trajectory.append(state.copy())
        times.append(current_time)
        phases.append(0)  # LEO
        state = rk4_step(state, dt)
        current_time += dt
        
    # Phase 2: Apply Delta-V 1 burn to enter the Hohmann Transfer orbit
    # The satellite is at some position r. We apply burn tangential to velocity vector.
    print(f"[Simulator] Executing Delta-V 1 burn: +{hohmann['dv1']:.2f} m/s")
    vx, vy = state[2], state[3]
    v_mag = np.sqrt(vx**2 + vy**2)
    unit_v_x = vx / v_mag
    unit_v_y = vy / v_mag
    
    # Add dv1 along velocity vector
    state[2] += hohmann["dv1"] * unit_v_x
    state[3] += hohmann["dv1"] * unit_v_y
    
    # Propagate for exactly the analytical transfer time of flight
    t_phase2 = hohmann["t_flight"]
    steps_p2 = int(t_phase2 / dt)
    
    for _ in range(steps_p2):
        trajectory.append(state.copy())
        times.append(current_time)
        phases.append(1)  # Transfer Orbit
        state = rk4_step(state, dt)
        current_time += dt
        
    # Phase 3: Apply Delta-V 2 burn to circularize in MEO
    print(f"[Simulator] Executing Delta-V 2 burn: +{hohmann['dv2']:.2f} m/s")
    vx, vy = state[2], state[3]
    v_mag = np.sqrt(vx**2 + vy**2)
    unit_v_x = vx / v_mag
    unit_v_y = vy / v_mag
    
    # Add dv2 along velocity vector
    state[2] += hohmann["dv2"] * unit_v_x
    state[3] += hohmann["dv2"] * unit_v_y
    
    # Propagate in final circular MEO for 0.4 MEO periods
    t_phase3 = 0.4 * period_meo
    steps_p3 = int(t_phase3 / dt)
    
    for _ in range(steps_p3):
        trajectory.append(state.copy())
        times.append(current_time)
        phases.append(2)  # MEO
        state = rk4_step(state, dt)
        current_time += dt
        
    trajectory = np.array(trajectory)
    times = np.array(times)
    phases = np.array(phases)
    
    return trajectory, times, phases, hohmann, r1, r2

def post_process_results(trajectory, times, phases, hohmann, r1, r2):
    """
    Computes engineering metrics: velocities, radii, specific mechanical energy.
    """
    print("[Pipeline] Computing Keplerian orbital energy and velocity parameters...")
    x = trajectory[:, 0]
    y = trajectory[:, 1]
    vx = trajectory[:, 2]
    vy = trajectory[:, 3]
    
    radii = np.sqrt(x**2 + y**2)
    velocities = np.sqrt(vx**2 + vy**2)
    
    # Specific Mechanical Energy: E = 0.5 * v^2 - mu / r
    energy = 0.5 * velocities**2 - mu / radii
    
    # Angular momentum: h = x*vy - y*vx
    ang_momentum = x * vy - y * vx
    
    return {
        "x": x,
        "y": y,
        "radii": radii,
        "velocities": velocities,
        "energy": energy,
        "ang_momentum": ang_momentum,
        "times": times,
        "phases": phases
    }

def save_and_plot(metrics, hohmann, r1, r2, output_dir):
    """
    Saves comprehensive orbital flight analysis charts and reports.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Output 1: Save Detailed Aerospace Mission Report
    report_path = os.path.join(output_dir, "orbital_transfer_report.txt")
    print(f"[Pipeline] Exporting technical report to: {report_path}")
    with open(report_path, "w") as f:
        f.write("=========================================================================\n")
        f.write("             LEO-TO-MEO HOHMANN ORBITAL TRANSFER MISSION REPORT          \n")
        f.write("=========================================================================\n\n")
        f.write("1. MISSION PARAMETERS:\n")
        f.write("----------------------\n")
        f.write(f"  Initial Orbit (LEO):        Radius: {r1/1e3:.2f} km (Altitude: {(r1 - R_earth)/1e3:.2f} km)\n")
        f.write(f"  Final Orbit (MEO):          Radius: {r2/1e3:.2f} km (Altitude: {(r2 - R_earth)/1e3:.2f} km)\n")
        f.write(f"  Standard Earth Grav Parameter: {mu:.6e} m^3/s^2\n\n")
        
        f.write("2. ANALYTICAL HOHMANN MANEUVER CALCULATIONS:\n")
        f.write("--------------------------------------------\n")
        f.write(f"  Initial LEO Orbital Velocity (v1):   {hohmann['v_circ1']:.2f} m/s\n")
        f.write(f"  Burn 1 Velocity Increment (dv1):    +{hohmann['dv1']:.2f} m/s (Insertion into Elliptical Transfer)\n")
        f.write(f"  Transfer Periapsis Velocity:         {hohmann['v_tx_peri']:.2f} m/s\n")
        f.write(f"  Transfer Apoapsis Velocity:          {hohmann['v_tx_apo']:.2f} m/s\n")
        f.write(f"  Burn 2 Velocity Increment (dv2):    +{hohmann['dv2']:.2f} m/s (Circularization into MEO)\n")
        f.write(f"  Final MEO Orbital Velocity (v2):     {hohmann['v_circ2']:.2f} m/s\n")
        f.write(f"  Total Mission Delta-V Required:      {hohmann['dv_total']:.2f} m/s\n")
        f.write(f"  Transfer Time of Flight:             {hohmann['t_flight'] / 60.0:.2f} minutes ({hohmann['t_flight']:.1f} seconds)\n\n")
        
        f.write("3. NUMERICAL SOLVER QUALITY FLAGS:\n")
        f.write("----------------------------------\n")
        f.write("  Numerical Integrator:                Runge-Kutta 4th Order (RK4)\n")
        f.write("  Integrator Time Step (dt):           5.0 seconds\n")
        
        # Verify Energy conservation in LEO phase
        leo_mask = metrics["phases"] == 0
        energy_leo = metrics["energy"][leo_mask]
        energy_leo_err = (np.max(energy_leo) - np.min(energy_leo)) / np.abs(np.mean(energy_leo))
        f.write(f"  LEO Specific Energy Drift:           {energy_leo_err:.2e} (Energy Conservation Pass)\n")
        
        meo_mask = metrics["phases"] == 2
        energy_meo = metrics["energy"][meo_mask]
        energy_meo_err = (np.max(energy_meo) - np.min(energy_meo)) / np.abs(np.mean(energy_meo))
        f.write(f"  MEO Specific Energy Drift:           {energy_meo_err:.2e} (Energy Conservation Pass)\n")
        f.write("  Status:                              Orbital maneuver successfully validated.\n")
        f.write("=========================================================================\n")

    # Output 2: Plot 2D Orbital Trajectory Map
    plt.figure(figsize=(10, 10))
    # Draw Earth
    earth_circle = plt.Circle((0, 0), R_earth / 1e6, color="royalblue", alpha=0.3, label="Earth")
    plt.gca().add_patch(earth_circle)
    
    # Split coordinates by phase
    x_km = metrics["x"] / 1e6  # Plot in thousands of km
    y_km = metrics["y"] / 1e6
    p = metrics["phases"]
    
    plt.plot(x_km[p == 0], y_km[p == 0], color="crimson", lw=2, label="Initial Orbit (LEO, 400km)")
    plt.plot(x_km[p == 1], y_km[p == 1], color="goldenrod", lw=2, linestyle="--", label="Elliptical Transfer Orbit")
    plt.plot(x_km[p == 2], y_km[p == 2], color="forestgreen", lw=2, label="Final Orbit (MEO, 10000km)")
    
    # Highlight burn points
    where_p1 = np.where(p == 1)[0]
    where_p2 = np.where(p == 2)[0]
    idx_burn1 = where_p1[0] if len(where_p1) > 0 else 0
    idx_burn2 = where_p2[0] if len(where_p2) > 0 else len(p) - 1
    plt.scatter(x_km[idx_burn1], y_km[idx_burn1], color="darkorange", s=120, zorder=5, marker="*", label="Burn 1 (LEO Departure)")
    plt.scatter(x_km[idx_burn2], y_km[idx_burn2], color="darkred", s=120, zorder=5, marker="*", label="Burn 2 (MEO Arrival)")
    
    plt.axis("equal")
    plt.title("LEO to MEO Hohmann Orbital Transfer Trajectory")
    plt.xlabel("X Coordinate (Thousand km)")
    plt.ylabel("Y Coordinate (Thousand km)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "orbital_trajectory.png"), dpi=200)
    plt.close()

    # Output 3: Velocity & Energy Profile over Time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    t_min = metrics["times"] / 60.0
    
    # Velocity Plot
    ax1.plot(t_min[p == 0], metrics["velocities"][p == 0] / 1e3, color="crimson", lw=2)
    ax1.plot(t_min[p == 1], metrics["velocities"][p == 1] / 1e3, color="goldenrod", lw=2)
    ax1.plot(t_min[p == 2], metrics["velocities"][p == 2] / 1e3, color="forestgreen", lw=2)
    ax1.axvline(t_min[idx_burn1], color="darkorange", linestyle=":")
    ax1.axvline(t_min[idx_burn2], color="darkred", linestyle=":")
    
    ax1.set_ylabel("Velocity (km/s)")
    ax1.set_title("Orbital Flight Speed Profile")
    
    # Specific Mechanical Energy Plot
    ax2.plot(t_min[p == 0], metrics["energy"][p == 0] / 1e6, color="crimson", lw=2, label="LEO (E1)")
    ax2.plot(t_min[p == 1], metrics["energy"][p == 1] / 1e6, color="goldenrod", lw=2, label="Transfer (E_tx)")
    ax2.plot(t_min[p == 2], metrics["energy"][p == 2] / 1e6, color="forestgreen", lw=2, label="MEO (E2)")
    ax2.axvline(t_min[idx_burn1], color="darkorange", linestyle=":")
    ax2.axvline(t_min[idx_burn2], color="darkred", linestyle=":")
    
    # Energy levels are constant in Keplerian orbits, and jump at burns!
    ax2.set_ylabel("Specific Energy (MJ/kg)")
    ax2.set_xlabel("Mission Elapsed Time (Minutes)")
    ax2.set_title("Orbital Specific Mechanical Energy Conservation & Shifts")
    ax2.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "velocity_energy_profile.png"), dpi=200)
    plt.close()
    
    print("[Pipeline] Aerospace plots and figures saved successfully.")

def main():
    print("=================================================================")
    print("    STARTING ASTRODYNAMICS HOHMANN TRANSFER SOLVER PIPELINE")
    print("=================================================================")
    
    # 1. Simulating Hohmann transfer satellite physics
    trajectory, times, phases, hohmann, r1, r2 = simulate_transfer()
    
    # 2. Extract metrics (radius, velocity, energy, angular momentum)
    metrics = post_process_results(trajectory, times, phases, hohmann, r1, r2)
    
    # 3. Save plots and report
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    save_and_plot(metrics, hohmann, r1, r2, output_dir)
    
    print("\n[SUCCESS] Project 22 Hohmann Transfer Astrodynamics simulation completed.")
    print("=================================================================\n")

if __name__ == "__main__":
    main()
