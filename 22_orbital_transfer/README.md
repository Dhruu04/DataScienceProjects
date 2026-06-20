# Project 22: Astrodynamics Hohmann Orbit Transfer Simulator

This project models orbital mechanics under Newton's Law of Gravitation, implementing a 4th-Order Runge-Kutta (RK4) numerical ordinary differential equation (ODE) solver. It simulates a satellite's flight trajectory from Low Earth Orbit (LEO) to Medium Earth Orbit (MEO) via a Hohmann Transfer maneuver, verifying physical constants and specific energy conservation.

---

## 1. Physical and Mathematical Formulations

### 1.1 Newtonian Gravitational Dynamics
The vector equation of motion of a satellite in a two-body gravitational field is:
$$\ddot{\mathbf{r}} = -\frac{\mu}{r^3} \mathbf{r}$$
where:
* $\mathbf{r} = [x, y]^T$ is the satellite's position vector relative to the Earth's center.
* $r = \sqrt{x^2 + y^2}$ is the scalar distance.
* $\mu = G M_{\text{earth}} \approx 3.986004 \times 10^{14} \text{ m}^3\text{s}^{-2}$ is the standard gravitational parameter.

This system is decomposed into a set of four first-order differential equations:
$$\frac{dx}{dt} = v_x, \quad \frac{dy}{dt} = v_y$$
$$\frac{dv_x}{dt} = -\frac{\mu x}{(x^2+y^2)^{3/2}}, \quad \frac{dv_y}{dt} = -\frac{\mu y}{(x^2+y^2)^{3/2}}$$

### 1.2 Runge-Kutta 4th Order (RK4) Numerical Integration
To propagate the orbital state vectors dynamically over time, we use the RK4 integration method with a fixed time step $dt = 5.0$ seconds:
$$\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{dt}{6} (\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$$
where $\mathbf{y} = [x, y, v_x, v_y]^T$ and:
* $\mathbf{k}_1 = \mathbf{f}(t_n, \mathbf{y}_n)$
* $\mathbf{k}_2 = \mathbf{f}(t_n + \frac{dt}{2}, \mathbf{y}_n + \frac{dt}{2}\mathbf{k}_1)$
* $\mathbf{k}_3 = \mathbf{f}(t_n + \frac{dt}{2}, \mathbf{y}_n + \frac{dt}{2}\mathbf{k}_2)$
* $\mathbf{k}_4 = \mathbf{f}(t_n + dt, \mathbf{y}_n + dt\mathbf{k}_3)$

### 1.3 Hohmann Orbital Transfer Burns
A Hohmann transfer is a two-impulse maneuver that transitions a spacecraft between two coplanar circular orbits.
1. **Maneuver 1 (LEO Departure)**: Boost velocity from circular orbit velocity to periapsis velocity of the elliptical transfer orbit:
 $$v_{c1} = \sqrt{\frac{\mu}{r_1}}$$
 $$v_{tx,1} = \sqrt{\mu \left(\frac{2}{r_1} - \frac{1}{a_{tx}}\right)}$$
 $$\Delta v_1 = v_{tx,1} - v_{c1}$$
 where $a_{tx} = \frac{r_1 + r_2}{2}$ is the transfer orbit's semi-major axis.
2. **Maneuver 2 (MEO Arrival)**: Boost velocity from apoapsis velocity of transfer orbit to circular orbit velocity in MEO:
 $$v_{c2} = \sqrt{\frac{\mu}{r_2}}$$
 $$v_{tx,2} = \sqrt{\mu \left(\frac{2}{r_2} - \frac{1}{a_{tx}}\right)}$$
 $$\Delta v_2 = v_{c2} - v_{tx,2}$$
3. **Total Delta-V requirement**:
 $$\Delta v_{\text{total}} = |\Delta v_1| + |\Delta v_2|$$
4. **Transfer Time of Flight**:
 $$t_{\text{flight}} = \pi \sqrt{\frac{a_{tx}^3}{\mu}}$$

### 1.4 Specific Mechanical Energy Conservation
The specific mechanical energy $E$ along any Keplerian orbit is a constant of motion:
$$E = \frac{1}{2}v^2 - \frac{\mu}{r}$$
* For Orbit 1 (LEO): $E_1 = -\frac{\mu}{2r_1}$ (constant)
* For Transfer Orbit: $E_{tx} = -\frac{\mu}{2a_{tx}}$ (constant)
* For Orbit 2 (MEO): $E_2 = -\frac{\mu}{2r_2}$ (constant)
Specific energy remains perfectly constant along each individual orbital trajectory segment but increases instantaneously during the rocket burns ($\Delta v_1$ and $\Delta v_2$).

---

## 2. Structure of Outputs

All analytical outputs are stored in the `outputs/` folder:
* `orbital_transfer_report.txt`: Technical aerospace mission report detailing analytical and numerical delta-v values, energy conservation drift factors, and transfer flight time.
* `orbital_trajectory.png`: A 2D orbit layout mapping Earth, LEO, the transfer ellipse, MEO, and highlighting the precise positions of Burn 1 and Burn 2.
* `velocity_energy_profile.png`: Combined charts showing:
 1. Speed profile showing the delta-v instantaneous burns.
 2. Specific mechanical energy conservation over time, illustrating step changes exactly at burn execution times.

---

## 3. How to Run
Run the script using Python:
```bash
python main.py
```
Check `outputs/` for the generated trajectory charts and structural logs.
