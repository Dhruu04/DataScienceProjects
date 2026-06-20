# Project 13: Student Dropout Risk & Engagement Analytics

An academic decision intelligence and early-warning warning system designed for universities and EdTech platforms. It fits an interpretable Decision Tree Classifier on student logs, extracts logical risk rules, and outlines cohort safety nets based on engagement and performance.

---

## Target Audience
* **Academic Advisors & Registrars**: To prioritize advising outreach and schedule interventions.
* **University Deans & Policy Makers**: To identify curricula friction points (e.g. high-risk majors) and allocate funding for tutoring programs.
* **EdTech Product Owners**: To build in-app user retention flags and customize learning paths.

---

## Technical & Pedagogical Approach

### 1. Feature Representation
Aggregates student records containing academic indicators:
* **Continuous Engagement**: Weekly Study Hours, LMS Access logs, and Attendance rates.
* **Academic Performance**: Midterm exam scores and High School GPAs.
* **Socioeconomic Variables**: Parental support levels and Financial stress indicators.

### 2. Decision Tree Rule Extraction
* Unlike deep learning black-box models, a **Decision Tree Classifier** is trained to maximize interpretability.
* Uses Gini impurity or Information Gain (Entropy) splits to identify the exact thresholds driving student dropouts:
 $$\text{Gini} = 1 - \sum_{i=1}^{C} p_i^2$$
* Exports the raw tree decisions as text rule blocks (e.g., `AttendanceRate < 0.75` $\rightarrow$ `MidtermGrade < 55.0` $\rightarrow$ `High Risk`). This makes it easy for advisors to write matching SQL filters.

---

## Outputs & Insights (Generated Automatically)
All outputs are exported to the `outputs/` folder:
* [gpa_vs_attendance.png](file:///d:/Projects/DataScience/13_student_dropout_prediction/outputs/gpa_vs_attendance.png): Scatter plot mapping GPA vs. attendance, colored by student outcome.
* [risk_by_major.png](file:///d:/Projects/DataScience/13_student_dropout_prediction/outputs/risk_by_major.png): Bar chart comparing dropout rates across different majors.
* [roc_curve.png](file:///d:/Projects/DataScience/13_student_dropout_prediction/outputs/roc_curve.png): ROC-AUC curve demonstrating early-warning accuracy.
* [academic_intervention_report.txt](file:///d:/Projects/DataScience/13_student_dropout_prediction/outputs/academic_intervention_report.txt): Summarizes cohort statistics, performance evaluation, and tree decision rules.

---

## How to Run
Run the python script to generate student logs, fit the Decision Tree, and export all visual assets:

```bash
python main.py
```
