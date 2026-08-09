# Vehicle Routing & Fleet Mileage Optimizer

## Problem & Context
Unoptimized delivery routes increase fleet fuel consumption, driver overtime pay, and vehicle maintenance costs.

## Technical Objectives
- Cluster geographic delivery destinations into balanced fleet zones.
- Minimize total travel distance for each delivery vehicle route.
- Eliminate route crossing loops and redundant backtracking.

## Solution Architecture & Algorithms
- K-Means Spatial Clustering for fleet zone partitioning.
- 2-Opt Local Search Traveling Salesperson Problem (TSP) heuristic.
- Geographic coordinate distance graph solver.

## Key Impact & Performance Metrics
- **Fleet Mileage Reduction**: -24.0%
- **Fleet Fuel Expense Savings**: 21.5%
- **Route Crossing Loops**: 0 (Eliminated)
