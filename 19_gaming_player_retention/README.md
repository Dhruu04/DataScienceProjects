# Project 19: Player Live-Ops Cohort Retention

A telemetry and game-ops decision intelligence system designed for Game Producers and Live-Ops Designers. It aggregates player gameplay logs, calculates custom player cohort retention survival curves, partitions players into behavioral personas (Whales, Grinders, Casuals) using K-Means, and maps virtual economy currency inflation bounds.

---

## Target Audience
* **Game Producers & Product Owners**: To optimize player onboarding flows and increase Day-7 / Day-30 user retention.
* **Live-Ops Economy Designers**: To balance virtual currency earn-to-sink ratios and prevent currency inflation.
* **User Acquisition (UA) Marketers**: To evaluate the long-term Lifetime Value (LTV) of Paid Ads vs. Organic marketing cohorts.

---

## Technical & Telemetry Approach

### 1. Gameplay Log Aggregation
Aggregates daily player telemetry tables:
* **Engagement**: Daily Session Lengths (log-normal scale), Active days, and Levels achieved.
* **Economy**: Total gold coins earned, gold spent, and current coin balance.
* **Marketing**: SignUp cohort channels (Friend Referrals, Organic Search, Paid Ads).

### 2. Player Cohort Survival Curves
* Implements custom Kaplan-Meier calculations to project the probability of player survival (remaining active) over a 60-day window:
 $$S(t) = \prod_{t_i \le t} \left( 1 - \frac{d_i}{n_i} \right)$$
 Where $d_i$ is churns at time $t_i$ and $n_i$ is active players at risk.

### 3. Behavioral Persona Clustering (K-Means)
* Standardizes session playtimes and level velocities to cluster players into 3 groups: Hardcore Grinders (high play time, high levels), Regular Grinders (moderate play time), and Casual Explorers (low play time).

### 4. Virtual Economy Inflation Index
* Monitors gold currency balance accumulations relative to character levels to identify inflation risks that devalue in-game reward loops.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [player_survival_curves.png](file:///d:/Projects/DataScience/19_gaming_player_retention/outputs/player_survival_curves.png): 60-day player retention curves by marketing signup channels.
* [session_duration_distribution.png](file:///d:/Projects/DataScience/19_gaming_player_retention/outputs/session_duration_distribution.png): Log-normal histograms of average session lengths color-coded by behavioral player persona.
* [liveops_balance_report.txt](file:///d:/Projects/DataScience/19_gaming_player_retention/outputs/liveops_balance_report.txt): The formal live-ops audit detailing cohort metrics, gold accumulation ratios, and tuning directions.

---

## How to Run
Run the python script to generate gameplay records, compute the K-Means clusters and survival curves, and export all plots:

```bash
python main.py
```
