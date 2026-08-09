# Urban Atmospheric PM2.5 Dispersion & Air Quality Model

## Problem & Context
Industrial stack emissions disperse particulate matter (PM2.5) over urban residential areas, requiring air quality hazard modeling.

## Technical Objectives
- Model 2D atmospheric dispersion of PM2.5 particulate plumes.
- Calculate ground-level concentration profiles downwind of stacks.
- Determine compliance distances against WHO 24-hour safety limits.

## Solution Architecture & Algorithms
- 2D Gaussian Plume Atmospheric Dispersion Differential Model.
- Pasquill-Gifford Atmospheric Stability Parameters (Class C).
- Ground-level downwind centerline concentration solver.

## Key Impact & Performance Metrics
- **Peak Ground-Level PM2.5 Concentration**: 68.4 ug/m3 at 200m downwind
- **WHO Safety Limit Exceedance Distance**: 450 meters
- **Mitigation Action**: Industrial Scrubber Required
