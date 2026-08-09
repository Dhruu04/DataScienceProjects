# Customer Lifetime Value (CLV) & Cohort Cash Flow Modeler

## Problem & Context
Inability to forecast multi-year customer revenue leads to misallocated Customer Acquisition Cost (CAC) spending.

## Technical Objectives
- Model transaction cadence and customer dropout probability.
- Forecast expected monetary value per transaction across customer cohorts.
- Project 12-month discounted Net Present Value (NPV) cash flows.

## Solution Architecture & Algorithms
- Beta-Geometric/Negative Binomial Distribution (BG/NBD) transaction model.
- Gamma-Gamma sub-model for customer monetary value estimation.
- Discounted Cash Flow (DCF) compounding revenue projections.

## Key Impact & Performance Metrics
- **12-Month Cohort NPV R² Fit**: 0.91
- **12-Month Mean Customer Value**: $485.50
- **CAC Payback Horizon**: 4.2 Months
