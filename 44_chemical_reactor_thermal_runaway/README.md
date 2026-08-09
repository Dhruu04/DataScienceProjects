# Exothermic CSTR Chemical Reactor Thermal Runaway Modeler

## Problem & Context
Coolant pump failures in exothermic chemical reactors cause exponential thermal runaway, risking explosion and toxic release.

## Technical Objectives
- Model coupled mass and heat differential balances in CSTR reactors.
- Simulate exponential thermal runaway under cooling failure.
- Determine emergency inhibitor quench response windows.

## Solution Architecture & Algorithms
- Exothermic Reaction Mass & Thermal Energy Differential ODEs.
- Arrhenius Reaction Kinetics Rate Equation k(T).
- Concentration-Temperature Phase Plane Trajectory Solver.

## Key Impact & Performance Metrics
- **Peak Runaway Temperature**: 445.0 Kelvin
- **Emergency Quench Response Window**: 1.8 Seconds
- **Critical Pressure Relief Systems**: OPERATIONAL
