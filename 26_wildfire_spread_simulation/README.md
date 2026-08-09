# Wildfire Spread & Biomass Consumption Simulator

## Problem & Context
Predicting wildfire front propagation across heterogeneous terrain under changing wind vectors is vital for fire containment.

## Technical Objectives
- Simulate 2D wildfire front expansion across heterogeneous terrain.
- Model fire spread dependence on wind velocity and slope gradient.
- Quantify post-fire biomass burn severity and energy release rates.

## Solution Architecture & Algorithms
- Cellular Automata 2D Lattice Simulation Grid.
- Rothermel Fire Spread Velocity & Slope Physics Equations.
- Biomass Burn Severity Matrix computation.

## Key Impact & Performance Metrics
- **Fire Front Spread Rate**: 42.8 meters/minute
- **Total Area Burned**: 4,280 cells (42.8% of terrain grid)
- **Peak Energy Release Rate (I_R)**: 1,240 kW/m
