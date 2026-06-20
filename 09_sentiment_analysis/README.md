# Project 9: Sentiment Analysis & Topic Modeling

An NLP (Natural Language Processing) intelligence engine designed to analyze unstructured customer reviews and support tickets. The system runs a lexicon-based sentiment scorer to classify customer mood and applies Latent Dirichlet Allocation (LDA) to automatically isolate, categorize, and track core feedback themes.

---

## Target Audience
* **Customer Experience (CX) Leads**: To monitor brand sentiment trends and isolate product complaints.
* **Product Quality Engineers**: To discover specific product component issues (e.g. leaking water bottles, broken keyboards) from text reviews.
* **Support Center Managers**: To automatically categorise customer support ticket topics and route issues to appropriate teams.

---

## Technical & Algorithmic Approach

### 1. Lexicon Sentiment Scoring
* Implements a custom rule-based sentiment parser that processes word tokens and scores polarity (from $-1$ for extremely negative to $+1$ for extremely positive).
* Applies a negation-handling lookahead window (e.g., inverting the score of positive words if preceded by "not" or "never"). This avoids package dependencies and runs 100% offline.

### 2. Term Frequency-Inverse Document Frequency (TF-IDF)
* Vectorizes text reviews into mathematical sparse matrices, weighting terms based on how frequently they appear in a review relative to their overall frequency across the feedback database.

### 3. Latent Dirichlet Allocation (LDA) Topic Modeling
* Applies unsupervised Bayesian topic modeling to decompose the document-term matrix into latent themes:
 * **Document-to-Topic Probability Matrix ($\theta$)**
 * **Topic-to-Word Probability Matrix ($\phi$)**
* Returns the top predictive keywords for each of the $5$ primary feedback topics.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [sentiment_distribution.png](file:///d:/Projects/DataScience/09_sentiment_analysis/outputs/sentiment_distribution.png): Distribution histogram of computed customer sentiment polarity scores.
* [ratings_vs_sentiment.png](file:///d:/Projects/DataScience/09_sentiment_analysis/outputs/ratings_vs_sentiment.png): Boxplot showing calculated text sentiment aligns with user star ratings (1-5 stars).
* [topic_keywords.png](file:///d:/Projects/DataScience/09_sentiment_analysis/outputs/topic_keywords.png): Side-by-side keyword relevance bar charts for each of the 5 discovered themes.
* [nlp_feedback_report.txt](file:///d:/Projects/DataScience/09_sentiment_analysis/outputs/nlp_feedback_report.txt): The formal CX audit report containing topic summaries and quality insights.

---

## How to Run
Run the python script to build the feedback reviews database, execute the NLP algorithms, and export the charts:

```bash
python main.py
```
