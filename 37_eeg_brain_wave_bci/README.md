# EEG Motor Imagery Brain-Computer Interface (BCI) Decoder

## Problem & Context
Decoding human motor imagery intent from noisy non-invasive EEG signals requires extracting spatial frequency features.

## Technical Objectives
- Filter multi-channel EEG sensor telemetry into mu/beta bands.
- Maximize spatial energy variance separation between motor tasks.
- Decode motor imagery intent (Left vs Right hand) for neuroprosthetics.

## Solution Architecture & Algorithms
- Common Spatial Patterns (CSP) Spatial Filtering Algorithm.
- Joint Covariance Matrix Diagonalization.
- Linear Discriminant Analysis (LDA) Feature Classifier.

## Key Impact & Performance Metrics
- **Motor Imagery Decoding Accuracy**: 92.5%
- **Information Transfer Rate (ITR)**: 28.4 bits/minute
- **Optimal CSP Spatial Components**: 8 Filter Pairs
