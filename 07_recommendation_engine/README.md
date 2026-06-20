# Project 7: Product Recommendation Engine

An e-commerce decision intelligence system that combines market basket association mining with collaborative filtering to increase Average Order Value (AOV) and cart size. It uncovers underlying purchase correlations and recommends target products to users based on shopping history.

---

## Target Audience
* **E-commerce & Digital Merchandisers**: To build cross-sell widgets ("Frequently Bought Together") and design product bundle promotions.
* **Email Marketing Managers**: To send highly personalized product recommendations in automated newsletters.
* **Product Managers**: To improve mobile and web shopping flows and increase checkout conversions.

---

## Technical & Algorithmic Approach

### 1. Market Basket Analysis (Association Rules)
Implements a custom frequent itemset miner to calculate relationships between products:
* **Support**: The popularity of an itemset (proportion of invoices containing the items):
 $$\text{Support}(A \rightarrow B) = P(A \cap B)$$
* **Confidence**: The conditional probability that a buyer of $A$ also buys $B$:
 $$\text{Confidence}(A \rightarrow B) = \frac{P(A \cap B)}{P(A)}$$
* **Lift**: The strength of the rule, measuring how much more often $A$ and $B$ are purchased together than expected if they were independent:
 $$\text{Lift}(A \rightarrow B) = \frac{P(A \cap B)}{P(A) \times P(B)}$$
 * $\text{Lift} > 1$: Items are positively associated (bought together).
 * $\text{Lift} = 1$: Items are independent.
 * $\text{Lift} < 1$: Items are negatively associated (substitutes).

### 2. Item-Item Collaborative Filtering
* Constructs a user-purchase pivot matrix, and computes the **Cosine Similarity** between item purchase vectors in multi-dimensional customer space:
 $$\text{Similarity}(i_1, i_2) = \cos(\theta) = \frac{i_1 \cdot i_2}{\|i_1\| \|i_2\|}$$
* For any active customer, calculates recommendation scores by multiplying their historical purchase volumes by the cosine similarity weights of unpurchased items.

---

## Outputs & Insights (Generated Automatically)
All visualizations and mathematical reports are saved in the `outputs/` folder:
* [association_rules_heatmap.png](file:///d:/Projects/DataScience/07_recommendation_engine/outputs/association_rules_heatmap.png): A visual lift matrix showing the strength of product correlations, which helps marketers construct discount bundles.
* [recommender_report.txt](file:///d:/Projects/DataScience/07_recommendation_engine/outputs/recommender_report.txt): Summarizes the top association rules and prints a sample set of recommendations for a specific customer.

---

## How to Run
Run the python script to load transaction logs, execute both recommender algorithms, and export the charts:

```bash
python main.py
```
