# Project 23: Space Weather Cosmic Ray Anomaly Detector

This project simulates and analyzes high-cadence satellite telemetry to detect cosmic ray radiation anomalies caused by solar storms. It builds a multi-channel simulator that integrates background cosmic ray flux, solar energetic particle (SEP) events, vector magnetic field turbulence, and sensor calibration errors. The data pipeline aggregates the telemetry, runs a robust rolling Median Absolute Deviation (MAD) detector to isolate spikes, and classifies them by cross-correlating radiation flux with magnetometer turbulence.

---

## 1. Physics and Statistical Modeling

### 1.1 Poisson Process for Particle Strikes
Radiation sensor particle counts are modeled as a Poisson process. The probability of registering $k$ particle strikes in an interval $dt$ given an average arrival rate $\lambda$ (particles per interval) is:
$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$
* **Quiet Background**: $\lambda_{\text{quiet}} = 2.5$ strikes.
* **Solar Storm Peak**: $\lambda(t)$ increases significantly according to the solar flare flux profile:
 $$\lambda(t) = \lambda_{\text{quiet}} + A \cdot \gamma(t)$$
 where $A$ is the peak storm intensity, and $\gamma(t)$ is the temporal profile of the flare.

### 1.2 Solar Flare Ingress & Exponential Decay Profile
Solar storms are asymmetric. They feature a rapid shock front arrival (ingress) followed by a gradual decay phase (exponential relaxation):
$$\gamma(t) = \begin{cases} 
 \frac{t - t_0}{\tau_{\text{rise}}} & t_0 \le t < t_0 + \tau_{\text{rise}} \\
 \exp\left(-\frac{t - (t_0 + \tau_{\text{rise}})}{\tau_{\text{decay}}}\right) & t \ge t_0 + \tau_{\text{rise}}
 \end{cases}$$
where $t_0$ is the storm onset time, $\tau_{\text{rise}}$ is the rise duration, and $\tau_{\text{decay}}$ is the exponential relaxation constant.

### 1.3 Magnetic Field Turbulence
Magnetometers measure the vector magnetic field $\mathbf{B} = [B_x, B_y, B_z]^T$ in nanoTesla (nT). A coronal mass ejection (CME) carries a strong magnetic field that interacts with Earth's magnetosphere, inducing geomagnetic storms.
We quantify magnetic turbulence as the magnitude of the standard deviation vector of the field components over a rolling window:
$$\sigma_B = \sqrt{\sigma_{B_x}^2 + \sigma_{B_y}^2 + \sigma_{B_z}^2}$$

### 1.4 Robust Z-Score via Rolling MAD
To detect anomalies without being biased by the intense solar storm events, we use a robust estimator of variance: the **Median Absolute Deviation (MAD)**.
For a rolling window of residuals $x_i = X_i - \text{Median}(X)$, the MAD is:
$$\text{MAD} = \text{Median}(|x_i - \text{Median}(x)|)$$
The robust Z-score is computed as:
$$Z_i = \frac{X_i - \text{Median}(X)}{\text{MAD}}$$
An anomaly is triggered if $Z_i > 5.0$.

---

## 2. Structure of Outputs

All generated analytics are stored in the `outputs/` folder:
* `space_weather_report.txt`: An operations log listing detected anomaly events, duration, peak radiation, correlation coefficients, and final diagnostics.
* `sensor_telemetry_timeline.png`: High-resolution 2-panel chart:
 1. Radiation flux (strikes/min) with highlighted red anomaly markers.
 2. Magnetometer total field strength showing storm-induced turbulence.
* `telemetry_cross_correlation.png`: Scatter plot correlating magnetic turbulence with radiation flux. This shows distinct clusters: quiet state, solar storms (highly correlated), and instrumental error (high radiation, zero magnetic variance).
* `solar_storm_profile.png`: A close-up of a solar flare profile, showing the rapid shock-onset and slow exponential decay.

---

## 3. How to Run
Run the script using Python:
```bash
python main.py
```
Outputs and plots will be generated in the `outputs/` subdirectory.
