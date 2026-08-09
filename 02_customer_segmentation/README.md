# Customer Segmentation & Behavioral Profiling

## Problem & Context
Generic marketing campaigns yield low conversion rates due to failure to address distinct customer purchasing habits, frequencies, and monetary values.

## Technical Objectives
- Group e-commerce customers into actionable behavioral cohorts.
- Determine the mathematical optimal cluster count without manual bias.
- Dimensionality reduction for visual cluster separation interpretation.

## Solution Architecture & Algorithms
- RFM (Recency, Frequency, Monetary) Feature Engineering.
- K-Means Clustering with Silhouette Score and Elbow Method optimization.
- 2D Principal Component Analysis (PCA) spatial coordinate projection.

## Key Impact & Performance Metrics
- **Optimal Cluster Count**: k=4 (Champions, Loyal, At-Risk, Dormant)
- **Peak Silhouette Score**: 0.48
- **Explained Variance (PC1 + PC2)**: 86.0%
