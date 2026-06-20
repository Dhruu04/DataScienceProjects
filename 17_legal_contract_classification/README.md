# Project 17: Contract Document Classifier & Clause Extractor

An NLP (Natural Language Processing) legal technology engine designed for corporate legal departments and contract auditors. It trains a **TF-IDF + Logistic Regression** text classifier to automatically categorize agreements (NDAs, SLAs, Leases, and Employment Contracts) and runs a semantic pattern-matcher to flag high-risk liability and indemnification clauses.

---

## Target Audience
* **Corporate Counsel & Legal Operations**: To automate contract classification and speed up contract reviews.
* **Procurement Managers**: To audit incoming Service Level Agreements and verify liability caps.
* **Risk Compliance Officers**: To scan historic contracts and flag hidden liabilities (e.g., unlimited indemnifications).

---

## Technical & NLP Approach

### 1. Document Classification (TF-IDF + Logistic Regression)
* Vectorizes raw contract texts using **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert text features into word importance vectors.
* Trains a multi-class **Logistic Regression** model. Term frequencies represent the probabilistic classification boundaries between NDAs ("proprietary", "disclosed"), SLAs ("uptime", "credits"), Leases ("landlord", "rent"), and Employment ("probationary", "salary").

### 2. High-Risk Clause Extraction
* Applies keyword-based heuristic scanners to extract and score contract risks:
 * **Unlimited Liability**: Checks for clauses modifying standard liability caps (e.g. `unlimited liability`).
 * **Broad Indemnity**: Identifies unilateral hold-harmless agreements.
 * **Aggressive Non-Competes**: Flags multi-year or global geographic restrictions.
 * **Jury Trial Waivers**: Highlights dispute resolution waivers.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [contract_classification_matrix.png](file:///d:/Projects/DataScience/17_legal_contract_classification/outputs/contract_classification_matrix.png): Heatmap confusion matrix showing contract category prediction accuracy.
* [risk_clauses_distribution.png](file:///d:/Projects/DataScience/17_legal_contract_classification/outputs/risk_clauses_distribution.png): Bar chart detailing the count of high-risk clauses found across document types.
* [legal_audit_report.txt](file:///d:/Projects/DataScience/17_legal_contract_classification/outputs/legal_audit_report.txt): The formal legal tech audit report summarizing model accuracy, flag rates, and highlighted risk text excerpts.

---

## How to Run
Run the python script to generate contract records, execute the classification model, scan for risk clauses, and export all plots:

```bash
python main.py
```
