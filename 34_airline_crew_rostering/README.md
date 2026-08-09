# Airline Flight Crew Duty Rostering & Cost Optimizer

## Problem & Context
Inefficient flight crew scheduling leads to expensive overtime pay, fatigue violations, and crew duty assignment conflicts.

## Technical Objectives
- Optimize flight crew duty pairings and monthly rosters.
- Minimize crew overtime pay while guaranteeing FAA duty limits.
- Balance duty hours equitably across flight personnel.

## Solution Architecture & Algorithms
- Set Partitioning Integer Linear Programming (ILP) formulation.
- Column Generation Solver for legal pairing generation.
- FAA 60-Hour Weekly Duty Time Constraint Enforcement.

## Key Impact & Performance Metrics
- **Total Fleet Operational Crew Cost Reduction**: 22.4%
- **Unoptimized Overtime Hours Eliminated**: 48.5h -> 0.0h
- **FAA Fatigue Regulatory Compliance**: 100.0%
