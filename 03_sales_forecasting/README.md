# Sales Forecasting & Dynamic Inventory Optimization

## Problem & Context
Stockouts cause lost sales revenue while excess inventory inflates holding costs and ties up working capital.

## Technical Objectives
- Forecast 30-day product demand incorporating trend and seasonal cycles.
- Calculate dynamic safety stock buffers under demand variance.
- Optimize Economic Order Quantity (EOQ) replenishment batches.

## Solution Architecture & Algorithms
- Holt-Winters Triple Exponential Smoothing (Additive Level, Trend, Seasonality).
- Dynamic Safety Stock calculation with statistical service level Z-scores.
- Wilson Economic Order Quantity (EOQ) holding vs ordering cost balance.

## Key Impact & Performance Metrics
- **Forecast Mean Absolute Percentage Error (MAPE)**: 6.2%
- **Holding Cost Reduction**: 14.0%
- **Target Service Level Compliance**: 95.0%
