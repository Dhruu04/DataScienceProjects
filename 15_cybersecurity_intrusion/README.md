# Project 15: Cybersecurity Intrusion & Anomaly Detector

An unsupervised threat intelligence system designed for Security Operations Centers (SOC) and CISOs. It trains an **Isolation Forest** model to detect network anomalies and potential zero-day exploits without using labeled training data, and uses Precision-Recall threshold analysis to optimize alert triggers and reduce alert fatigue.

---

## Target Audience
* **Chief Information Security Officers (CISOs)**: To audit corporate network security health and prevent zero-day attacks.
* **Security Operations Center (SOC) Managers**: To customize network alert rules and minimize false positive alert fatigue.
* **IT Infrastructure Engineers**: To identify abnormal server traffic patterns and resource spikes.

---

## Technical & Mathematical Approach

### 1. Unsupervised Anomaly Detection (Isolation Forest)
* Standard classifiers require labeled examples of past attacks. Isolation Forest solves this by isolating outliers from normal data points.
* Constructs multiple isolation trees ($iTrees$). The number of splits needed to isolate an outlier is significantly smaller than for normal data.
* The anomaly score $s(x, n)$ for a sample $x$ is defined as:
 $$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$
 Where $E(h(x))$ is the average path length across trees, and $c(n)$ is the average path length of an unsuccessful search in a binary search tree of $n$ nodes.
 * $s \rightarrow 1$: Highly anomalous (short paths)
 * $s \rightarrow 0$: Normal (long paths)

### 2. Alert Threshold Optimization
* Evaluates anomaly scores against true labels using a **Precision-Recall Curve**.
* Standard accuracy metrics fail due to extreme class imbalance ($\sim 4\%$ anomalies). We optimize F1-score and average precision to find the optimal trade-off between missing attacks (recall) vs. wasting analyst time on false alarms (precision).

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [anomaly_score_distribution.png](file:///d:/Projects/DataScience/15_cybersecurity_intrusion/outputs/anomaly_score_distribution.png): Distribution of anomaly scores for normal vs. attack traffic, displaying decision bounds.
* [precision_recall_tradeoff.png](file:///d:/Projects/DataScience/15_cybersecurity_intrusion/outputs/precision_recall_tradeoff.png): Precision-Recall tradeoff curve for alert tuning.
* [intrusion_confusion_matrix.png](file:///d:/Projects/DataScience/15_cybersecurity_intrusion/outputs/intrusion_confusion_matrix.png): Heatmap confusion matrix of network classifications.
* [security_audit_report.txt](file:///d:/Projects/DataScience/15_cybersecurity_intrusion/outputs/security_audit_report.txt): The formal SOC security audit report detailing recall statistics and tuning guidelines.

---

## How to Run
Run the python script to generate connection logs, fit the unsupervised Isolation Forest, and export the charts:

```bash
python main.py
```
