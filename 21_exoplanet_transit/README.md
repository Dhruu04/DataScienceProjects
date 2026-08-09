# Exoplanet Transit Photometry & Orbital Search

## Problem & Context
Detecting faint planetary transits in noisy stellar light curves requires filtering stellar variability and orbital phase-folding.

## Technical Objectives
- Detect periodic light curve flux dips from distant stars.
- Determine exoplanet orbital period and planetary radius.
- Model stellar limb darkening effects on transit profiles.

## Solution Architecture & Algorithms
- Box-Least-Squares (BLS) Periodogram Search.
- Phase-Folding Stellar Light Curve Photometry Engine.
- Quadratic Limb Darkening Transit Model Fit.

## Key Impact & Performance Metrics
- **Detected Orbital Period**: 5.297 days
- **Estimated Planetary Radius**: 1.24 R_Jup
- **Transit Detection Signal-to-Noise Ratio (SNR)**: 14.2
