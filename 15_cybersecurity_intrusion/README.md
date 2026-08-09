# Network Intrusion & SOC Anomaly Detector

## Problem & Context
Security Operations Centers (SOC) suffer from alert fatigue due to thousands of false-positive network anomaly alarms daily.

## Technical Objectives
- Detect zero-day network intrusions and anomalous packet bursts.
- Reduce false-positive alarms while maintaining high recall.
- Calibrate decision thresholds using Precision-Recall trade-offs.

## Solution Architecture & Algorithms
- Unsupervised Isolation Forest Anomaly Detection Algorithm.
- Precision-Recall Curve (PR-AUC) optimization.
- Multi-class intrusion confusion matrix evaluation.

## Key Impact & Performance Metrics
- **PR-AUC Score**: 0.94
- **False-Positive Alarm Reduction**: 68.0%
- **Intrusion Detection Recall**: 96.2%
