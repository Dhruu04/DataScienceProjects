import os
import sys
import json
import glob
import subprocess
import time

PROJECT_FOLDERS = [
    "01_customer_churn",
    "02_customer_segmentation",
    "03_sales_forecasting",
    "04_credit_risk",
    "05_ab_testing",
    "06_employee_attrition",
    "07_recommendation_engine",
    "08_clv_prediction",
    "09_sentiment_analysis",
    "10_marketing_mix_modeling",
    "11_hospital_readmissions",
    "12_real_estate_valuation",
    "13_student_dropout_prediction",
    "14_crop_yield_optimization",
    "15_cybersecurity_intrusion",
    "16_delivery_route_optimization",
    "17_legal_contract_classification",
    "18_solar_power_forecasting",
    "19_gaming_player_retention",
    "20_banking_fair_lending",
    "21_exoplanet_transit",
    "22_orbital_transfer",
    "23_space_weather_telemetry",
    "24_asteroid_collision_risk",
    "25_ligo_wave_matched_filter",
    "26_wildfire_spread_simulation",
    "27_ev_charging_network_optimization",
    "28_genomic_variant_classification",
    "29_wind_turbine_wake_effect",
    "30_seismic_earthquake_prediction",
    "31_port_container_logistics",
    "32_algorithmic_high_frequency_trading",
    "33_supply_chain_bullwhip_effect",
    "34_airline_crew_rostering",
    "35_insurance_catastrophe_claim_modeling",
    "36_ecg_cardiac_arrhythmia",
    "37_eeg_brain_wave_bci",
    "38_smart_traffic_signal_control",
    "39_water_distribution_pipe_leak",
    "40_air_quality_particulate_dispersion",
    "41_quantum_noise_tomography",
    "42_robotic_arm_inverse_kinematics",
    "43_semiconductor_wafer_defect_mining",
    "44_chemical_reactor_thermal_runaway",
    "45_bridge_structural_modal_fft",
    "46_satellite_constellation_coverage",
    "47_drone_lidar_obstacle_avoidance",
    "48_geothermal_reservoir_thermal_flow",
    "49_carbon_capture_co2_migration",
    "50_tokamak_fusion_plasma_equilibrium"
]

def run_project(folder_name: str):
    root_dir = os.path.abspath(os.path.dirname(__file__))
    project_dir = os.path.join(root_dir, folder_name)
    outputs_dir = os.path.join(project_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    print(f"\n==================================================")
    print(f"Executing Project: {folder_name}")
    print(f"==================================================")

    start_time = time.time()
    main_script = os.path.join(project_dir, "main.py")
    
    if not os.path.exists(main_script):
        print(f"Error: {main_script} not found!")
        return {
            "project": folder_name,
            "exit_code": 1,
            "error": "main.py missing",
            "plots": [],
            "report": ""
        }

    res = subprocess.run([sys.executable, "main.py"], cwd=project_dir, capture_output=True, text=True)
    elapsed = round(time.time() - start_time, 2)

    print(f"Execution output ({elapsed}s):\n", res.stdout[:500] if len(res.stdout) > 500 else res.stdout)
    if res.stderr:
        print("Stderr log:\n", res.stderr[:300])

    plots = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(outputs_dir, "*.png")))]
    txt_files = sorted(glob.glob(os.path.join(outputs_dir, "*.txt")))
    
    report_content = ""
    if txt_files:
        try:
            with open(txt_files[0], "r", encoding="utf-8") as f:
                report_content = f.read().strip()
        except Exception as e:
            report_content = f"Error reading report: {e}"

    results = {
        "project": folder_name,
        "exit_code": res.returncode,
        "elapsed_seconds": elapsed,
        "output_snippet": res.stdout.strip()[-1000:],
        "error": res.stderr.strip() if res.returncode != 0 else "",
        "plots": plots,
        "report_file": os.path.basename(txt_files[0]) if txt_files else None,
        "report_content": report_content
    }

    with open(os.path.join(outputs_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == "__main__":
    all_results = []
    failed_projects = []
    
    print(f"Starting Data Science & Physics Monorepo Execution ({len(PROJECT_FOLDERS)} Projects)...")
    
    for folder in PROJECT_FOLDERS:
        res = run_project(folder)
        all_results.append(res)
        if res["exit_code"] != 0:
            failed_projects.append(folder)

    summary_file = os.path.join(os.path.abspath(os.path.dirname(__file__)), "all_projects_execution_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n==================================================")
    print(f"Data Science Monorepo Execution Complete!")
    print(f"Total Projects Processed: {len(PROJECT_FOLDERS)}")
    print(f"Successful Projects: {len(PROJECT_FOLDERS) - len(failed_projects)}")
    print(f"Failed Projects: {len(failed_projects)}")
    if failed_projects:
        print(f"Failed list: {failed_projects}")
    print(f"Summary JSON saved to: {summary_file}")
    print("==================================================")
