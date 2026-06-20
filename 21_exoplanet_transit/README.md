# Project 21: Astrophysics Exoplanet Detection via Transit Photometry

This project simulates stellar transit photometry to detect and characterize exoplanets orbiting distant stars. It builds a high-fidelity light curve simulator including planetary transits, quadratic limb darkening, stellar variability (red noise), instrumental drift, and cosmic ray spikes. It then applies time-series filters, detrends the data, searches for the orbital period using a phase-folding grid search, and derives physical planetary parameters ($R_p$, $a$, $T_{eq}$).

---

## 1. Mathematical and Physical Principles

### 1.1 Keplerian Motion and Transit Geometry
An exoplanet of radius $R_p$ transiting a star of radius $R_*$ blocks a fraction of the starlight. The primary transit depth $\delta$ is approximately proportional to the ratio of their cross-sectional areas:
$$\delta \approx \left(\frac{R_p}{R_*}\right)^2$$

Knowing the stellar radius $R_*$, the exoplanetary radius is calculated as:
$$R_p = R_* \sqrt{\delta}$$

The orbital semi-major axis $a$ is calculated using **Kepler's Third Law**:
$$P^2 = \frac{4\pi^2}{G(M_* + M_p)} a^3 \approx \frac{4\pi^2}{G M_*} a^3$$
$$a = \left(\frac{G M_* P^2}{4\pi^2}\right)^{1/3}$$
where $P$ is the orbital period, $G$ is the gravitational constant, and $M_*$ is the host star's mass.

### 1.2 Quadratic Limb Darkening
Real stars are not uniform disks. Because we see through different optical depths of the stellar atmosphere, stars appear brighter at their centers and darker toward their edges (limb darkening). We model this using a **quadratic limb-darkening profile**:
$$I(\mu) = 1 - u_1(1 - \mu) - u_2(1 - \mu)^2$$
where:
* $\mu = \cos \theta = \sqrt{1 - z^2}$ is the cosine of the angle between the line of sight and the normal to the stellar surface.
* $z$ is the projected distance between the center of the star and the planet in units of $R_*$.
* $u_1, u_2$ are the quadratic limb-darkening coefficients (e.g., $u_1 = 0.4$, $u_2 = 0.25$ for a Sun-like star).

The normalized integrated stellar flux is:
$$F_{\text{norm}} = 1 - \frac{u_1}{3} - \frac{u_2}{6}$$

The flux reduction during the transit is computed by integrating the occulted area weighted by the local intensity ratio $I(z) / F_{\text{norm}}$.

### 1.3 Planetary Equilibrium Temperature ($T_{eq}$)
We calculate the equilibrium temperature of the planet by assuming it balances absorbed stellar radiation with blackbody thermal emission:
$$T_{eq} = T_{\text{eff}} \left(\frac{R_*}{2a}\right)^{1/2} (1 - A)^{1/4}$$
where:
* $T_{\text{eff}}$ is the effective temperature of the host star.
* $A$ is the planetary Bond albedo (assumed to be $0.3$ representing a Neptune/Jupiter cloud cover).

---

## 2. Pipeline Implementation Steps

1. **Simulation**: Generates a 20-day time-series with a 10-minute sampling cadence.
2. **Outlier Filtering**: Performs a rolling median filter and removes cosmic ray spikes exceeding a $4.5 \sigma$ Median Absolute Deviation (MAD) threshold.
3. **Detrending**: Appies a division-based detrending filter using a large-window rolling median ($1.4$ days) to subtract slow instrumental drift and stellar micro-variability.
4. **Period Search**: Sweeps orbital period candidates from 1.0 to 10.0 days. For each period, the light curve is phase-folded and binned. The correct period maximizes the standard deviation (dispersion) of the binned profile.
5. **Transit Characterization**: Fits a transit profile using `scipy.optimize.minimize` to measure the transit depth, duration, and center epoch.
6. **Physical Interpretation**: Calculates semi-major axis, planet radius, equilibrium temperature, and determines if it lies within the habitable zone (liquid water boundary).

---

## 3. Structure of Outputs

All generated reports and visualizations are stored in the `outputs/` folder:
* `transit_analysis_report.txt`: A clean text report summarizing the stellar parameters, exoplanet orbital metrics, and habitable zone classification.
* `lightcurve_cleaning.png`: Plot comparing the raw photometry, the extracted drift trend, and the flat cleaned light curve.
* `period_search_spectrum.png`: Search spectrum showing candidate periods vs. signal power (variance), indicating the detection peak.
* `phase_folded_transit.png`: Phase-folded transit data over the discovered period, showing the individual measurements, the binned average with error bars, and the fitted limb-darkened profile.

---

## 4. How to Run
Run the script using Python:
```bash
python main.py
```
After execution, look in the `outputs/` directory to inspect the generated figures and text reports.
