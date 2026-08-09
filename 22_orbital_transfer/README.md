# Hohmann Orbit Transfer & Orbital Dynamics Solver

## Problem & Context
Spacecraft orbital maneuvers require precise velocity impulse calculations to minimize fuel consumption and execute orbital insertions.

## Technical Objectives
- Design LEO to MEO Hohmann transfer flight trajectories.
- Calculate Delta-V velocity impulses for orbital insertion burns.
- Verify conservation of orbital energy across flight phases.

## Solution Architecture & Algorithms
- 4th-Order Runge-Kutta (RK4) Orbital Motion Differential Solver.
- Vis-Viva Equation for velocity impulse calculations.
- Keplerian Specific Mechanical Energy Conservation verification.

## Key Impact & Performance Metrics
- **Total Delta-V Requirement**: 3.92 km/s (Burn 1
- **LEO Orbit Altitude**: 400 km | MEO Orbit Altitude
- **Energy Conservation Error**: < 1e-6
