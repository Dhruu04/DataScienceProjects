# Cancer Genomic Variant Pathogenicity Predictor

## Problem & Context
Classifying missense DNA mutations into pathogenic vs benign categories is a critical bottleneck in precision cancer treatments.

## Technical Objectives
- Classify genetic missense variants into pathogenic or benign classes.
- Integrate multi-omic conservation and protein tolerance scores.
- Ensure clinical-grade sensitivity for cancer risk auditing.

## Solution Architecture & Algorithms
- Gradient Boosted Decision Trees (GBDT) Ensemble.
- PhyloP Evolutionary Conservation & PolyPhen-2 Feature Vectoring.
- gnomAD Population Allele Frequency log-transformation.

## Key Impact & Performance Metrics
- **ROC-AUC Score**: 0.942
- **Pathogenic Recall (Sensitivity)**: 92.4%
- **Benign Specificity**: 94.1%
