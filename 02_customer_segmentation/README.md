# Project 2: Customer Segmentation & RFM Analysis

A mathematical customer segmentation system that takes transactional sales history and classifies customers based on Recency, Frequency, and Monetary (RFM) dynamics. It uses unsupervised machine learning to uncover organic shopper groups and translate them into actionable marketing personas.

---

## Target Audience
* **Marketing Directors**: To design targeted campaigns and reduce promotional waste.
* **Customer Relationship Management (CRM) Managers**: To customize email flows and loyalty point schemes based on user spend categories.
* **Product Owners**: To understand high-value user behaviors and optimize product feature development.

---

## Technical Approach
1. **Transactional Aggregation**: Summarizes row-level item transactions into Customer-level dimensions:
 * **Recency**: How many days since the customer last purchased.
 * **Frequency**: How many unique orders the customer placed.
 * **Monetary**: How much total revenue the customer generated.
2. **Log-Transform & Standard Scaling**: Prepares highly skewed retail data for clustering algorithms, converting raw metrics into normal distributions.
3. **Clustering Diagnostics**: Calculates SSE (inertia) and Silhouette Scores across multiple cluster values ($K \in [2, 9]$) to systematically find the mathematical "elbow".
4. **K-Means Clustering**: Assigns customers to four distinct shopper segments.
5. **Principal Component Analysis (PCA)**: Projects multidimensional RFM metrics onto 2D space to verify segment separation and variance.

---

## Outputs & Insights (Generated Automatically)
All visual assets and segment metrics are exported to the `outputs/` folder:
* [rfm_distributions.png](file:///d:/Projects/DataScience/02_customer_segmentation/outputs/rfm_distributions.png): Shows raw metric distributions, illustrating why scaling is required.
* [elbow_silhouette.png](file:///d:/Projects/DataScience/02_customer_segmentation/outputs/elbow_silhouette.png): Illustrates the mathematical diagnostics (SSE Elbow vs. Silhouette Score curve) used to choose the optimal cluster size of $K=4$.
* [pca_clusters.png](file:///d:/Projects/DataScience/02_customer_segmentation/outputs/pca_clusters.png): Visual scatter plot of the clusters in 2D space, demonstrating high spatial separation.
* [rfm_profiles.png](file:///d:/Projects/DataScience/02_customer_segmentation/outputs/rfm_profiles.png): Side-by-side bar chart comparison of the average Recency, Frequency, and Monetary scores across all four segments.
* [customer_segments_summary.txt](file:///d:/Projects/DataScience/02_customer_segmentation/outputs/customer_segments_summary.txt): A business summary listing the segment sizes, exact averages, and direct action plans.

---

## Shopper Personas & CRM Action Plans
* **Champions** (Bought very recently, buy frequently, spend the most):
 * *CRM Plan*: Early access to new products, referral rewards, loyalty tier programs.
* **Loyalists** (Regular buyers, buy moderately recently, solid spending):
 * *CRM Plan*: Cross-sell/Upsell campaigns, volume discounts, customer feedback surveys.
* ️ **At-Risk Customers** (Haven't bought in a while, moderate total spend):
 * *CRM Plan*: Re-engagement emails, high-discount win-back coupon bundles.
* **Lost / Dormant** (Long-term inactive, low frequency, low spend):
 * *CRM Plan*: Low-cost retargeting ads or automated anniversary discounts. Otherwise, minimize direct outreach costs.

---

## How to Run
Run the Python script to fetch the retail transactions, run the K-Means clustering, and output all reports and plots:

```bash
python main.py
```
