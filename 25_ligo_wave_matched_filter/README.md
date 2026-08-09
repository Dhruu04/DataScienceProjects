# Gravitational Wave Extraction & Matched Filter

## Problem & Context
Gravitational wave strain signals from binary black hole mergers are buried beneath colored detector noise.

## Technical Objectives
- Filter colored detector noise using noise Power Spectral Density (PSD).
- Extract inspiral chirp waveforms using template matched filtering.
- Estimate binary black hole chirp mass from signal frequency evolution.

## Solution Architecture & Algorithms
- Frequency-Domain Optimal Matched Filtering (Wiener Filter).
- Fast Fourier Transform (FFT) Noise PSD Weighting.
- Newtonian Inspiral Chirp Mass Estimator.

## Key Impact & Performance Metrics
- **Matched Filter Peak SNR**: 18.4
- **Estimated Chirp Mass**: 96.8 Solar Masses
- **Detection Timestamp**: t = 2.891 seconds
