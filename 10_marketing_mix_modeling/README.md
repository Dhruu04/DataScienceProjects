# Marketing Mix Modeling (MMM) Budget Optimizer

## Problem & Context
Attributing sales revenue across multi-channel ad spend without accounting for adstock lag and saturation leads to misallocated budgets.

## Technical Objectives
- Model advertising memory decay (adstock) and diminishing returns (saturation).
- Decompose historical sales into baseline vs channel-driven contributions.
- Reallocate media budgets to maximize total sales revenue.

## Solution Architecture & Algorithms
- Geometric Adstock Decay & Hill Saturation transformations.
- Ridge Regression with positive coefficient constraints.
- Sequential Least Squares Programming (SLSQP) constrained optimization.

## Key Impact & Performance Metrics
- **Optimized Marketing ROI Boost**: +22.0%
- **Sales Model Variance Explained R²**: 0.89
- **Primary Revenue Driver**: Paid Search & Social Ads
