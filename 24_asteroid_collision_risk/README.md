# Project 24: Planetary Defense Asteroid Collision Monte Carlo

This project implements a Monte Carlo orbital uncertainty propagator to calculate the probability of a near-Earth asteroid (NEA) colliding with Earth. It simulates the covariance profile of orbit determination in the close-approach target plane (b-plane), calculates the effective collision radius of the Earth incorporating **gravitational focusing**, runs a Monte Carlo trajectory sweep ($N=15,000$), computes impact kinetic energy in Megatons of TNT, and assigns a Torino Scale hazard index rating.

---

## 1. Mathematical and Physical Principles

### 1.1 The Target b-plane Coordinate System
In planetary defense, orbital close-approaches are analyzed in the **b-plane** (target plane). This is a plane centered on the Earth and oriented perpendicular to the asteroid's incoming relative velocity vector at infinity $\mathbf{v}_{\infty}$.
The coordinate positions $(b_x, b_y)$ of the close-approach trajectory are subject to Gaussian uncertainties due to observational measurement errors in astrometry. This uncertainty is described by a 2D covariance matrix $\boldsymbol{\Sigma}$:
$$\boldsymbol{\Sigma} = \begin{bmatrix} \sigma_x^2 & \rho \sigma_x \sigma_y \\ \rho \sigma_x \sigma_y & \sigma_y^2 \end{bmatrix}$$
where:
* $\sigma_x, \sigma_y$ are the standard deviations in the $x$ and $y$ axes of the b-plane.
* $\rho$ is the correlation coefficient reflecting observational coupling.

### 1.2 Earth's Gravitational Focusing
The physical cross-sectional radius of the Earth is $R_{\text{earth}} \approx 6,378$ km. However, the Earth's gravity bends the asteroid's path inward, increasing the effective cross-sectional area of collision. This is called **gravitational focusing**.
The effective collisional radius $R_{\text{eff}}$ is defined as:
$$R_{\text{eff}} = R_{\text{earth}} \sqrt{1 + \left(\frac{v_{\text{esc}}}{v_{\infty}}\right)^2}$$
where:
* $v_{\text{esc}} \approx 11.19$ km/s is Earth's escape velocity.
* $v_{\infty}$ is the hyperbolic excess velocity of the asteroid (velocity at infinity).

For a typical velocity $v_{\infty} = 14.5$ km/s, the effective radius increases by approximately $26\%$ ($R_{\text{eff}} \approx 8,054$ km), representing a significant increase in impact probability.

### 1.3 Collision Probability ($P_c$)
By drawing $N$ trajectories from the bivariate Gaussian distribution:
$$\begin{bmatrix} b_x \\ b_y \end{bmatrix} \sim \mathcal{N}\left(\begin{bmatrix} \bar{b}_x \\ \bar{b}_y \end{bmatrix}, \boldsymbol{\Sigma}\right)$$
we calculate the collision probability $P_c$ as the fraction of trajectories whose distance from the origin is less than $R_{\text{eff}}$:
$$P_c = \frac{N_{\text{hits}}}{N}$$
where $r_i = \sqrt{b_{x,i}^2 + b_{y,i}^2} \le R_{\text{eff}}$ represents a hit.

### 1.4 Kinetic Impact Energy & Torino Scale Index
1. **Asteroid Mass**: Computed assuming a spherical shape with average stony-asteroid density $\rho = 3,000\text{ kg/m}^3$:
 $$m = \frac{4}{3} \pi R_{\text{asteroid}}^3 \rho$$
2. **Impact Velocity**: The velocity of the asteroid at contact, accelerated by Earth's gravity:
 $$v_{\text{imp}} = \sqrt{v_{\infty}^2 + v_{\text{esc}}^2}$$
3. **Kinetic Energy**: Converted from Joules to Megatons of TNT ($1\text{ MT} = 4.184 \times 10^{15}\text{ Joules}$):
 $$E_{\text{impact}} = \frac{1}{2} m v_{\text{imp}}^2$$
4. **Torino Scale rating**: An integer from 0 to 10 that indicates impact risk based on the collision probability $P_c$ and the kinetic energy $E_{\text{impact}}$ in Megatons of TNT.

---

## 2. Structure of Outputs

All generated analytics are stored in the `outputs/` folder:
* `asteroid_collision_report.txt`: Operations report documenting the asteroid's mass, relative and impact speeds, nominal miss distance, effective collision cross-section, and Torino Scale classification.
* `bplane_impact_mapping.png`: Target b-plane scatter plot mapping the Earth's physical and effective collision boundaries, Safe vs. Hit trajectories, and 1-sigma, 2-sigma, and 3-sigma uncertainty ellipses.
* `miss_distance_distribution.png`: Histogram showing the distribution of close-approach miss distances relative to Earth's effective gravitational focus radius.
* `torino_hazard_matrix.png`: Heatmap grid of the Torino Scale zones showing where the target asteroid lies relative to different impact threat zones.

---

## 3. How to Run
Run the script using Python:
```bash
python main.py
```
Outputs and plots will be generated in the `outputs/` subdirectory.
