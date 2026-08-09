# Customer Feedback Sentiment & Topic Extractor

## Problem & Context
Unstructured customer text reviews are difficult to analyze manually at scale, hiding systemic product issues.

## Technical Objectives
- Quantify review text sentiment polarity with negation handling.
- Discover underlying feedback themes without manual labeling.
- Correlate text sentiment scores with numeric star ratings.

## Solution Architecture & Algorithms
- VADER (Valence Aware Dictionary and sEntiment Reasoner) Lexicon.
- Latent Dirichlet Allocation (LDA) Topic Modeling.
- Term Frequency-Inverse Document Frequency (TF-IDF) feature weighting.

## Key Impact & Performance Metrics
- **Extracted Feedback Topics**: 5 Themes (Quality, Shipping, Service, Price, Usability)
- **Sentiment-to-Rating Correlation**: r = 0.78
- **Negation & Emoji Processing Accuracy**: 91.5%
