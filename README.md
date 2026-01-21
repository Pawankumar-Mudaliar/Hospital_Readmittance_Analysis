To build a machine learning model that predicts whether a patient will be readmitted to the hospital within 30 days using demographic, diagnostic, and hospital utilization data, enabling healthcare providers to identify high-risk patients and reduce readmission rates.

# Hospital Readmission Analysis

## Objective
Predict whether a patient will be readmitted to the hospital within 30 days using demographic, diagnostic, and hospital utilization data. This enables healthcare providers to identify high-risk patients and reduce readmission rates.

## Key Findings from EDA

### Age Analysis
- Patient distribution peaks at 70–80 years, then decreases
- Readmission rates are very low for patients 0–20 years
- Sudden spike at 20–30 years likely due to small sample size
- Most adult age groups show stable readmission rates (~10–12%)

### Lab Procedures vs Readmission
- No significant difference in lab procedures between readmitted and non-readmitted patients
- **Insight:** Lab procedure count is not a strong predictor of readmission

### Feature Correlation
- Medications ↔ Time in Hospital (positive correlation)
- Medications ↔ Procedures (positive correlation)
- Medications ↔ Diagnoses (positive correlation)
- Encounter ID is only an identifier → dropped from modeling
- **Insight:** Patient complexity (medications, procedures, diagnoses) captures important information

---

## Getting Started

### Prerequisites
- Python 3.8+
- Git
- pip

### 1) Clone the Repository
\`\`\`bash
git clone https://github.com/<your-username>/Hospital_Readmission_Analysis.git
cd Hospital_Readmission_Analysis
\`\`\`

### 2) Set Up Virtual Environment (Windows)
\`\`\`bash
python -m venv .venv
.\.venv\Scripts\activate
\`\`\`

**Optional:** If you prefer no venv, skip activation and install globally (not recommended).

### 3) Install Dependencies
\`\`\`bash
pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

### 4) Prepare Data
Place `diabetes.csv` in the `Data/` folder as expected by the notebook.

### 5) Run the Analysis
\`\`\`bash
jupyter notebook notebooks/01_data_exploration.ipynb
\`\`\`
Run all cells to reproduce the analysis, visualizations, and model comparisons.

---

## Models Evaluated

| Model                             | Approach |
|-------                            |----------|
| Logistic Regression               | Baseline linear model |
| Decision Tree                     | Tree-based classifier |
| Random Forest                     | Ensemble of decision trees |
| Logistic Regression (Weighted)    | Class weight = 'balanced' |
| Decision Tree (Weighted)          | Class weight = 'balanced' |
| Random Forest (Weighted)          | Class weight = 'balanced_subsample' |
| Logistic Regression (SMOTE)       | Synthetic oversampling |
| Decision Tree (SMOTE)             | Synthetic oversampling |
| Random Forest (SMOTE)             | Synthetic oversampling |

---

## Key Outputs

✅ **Confusion Matrices & Classification Reports** – Precision, recall, F1-score for each model  
✅ **ROC Curves** – AUC comparison for weighted models  
✅ **Precision-Recall Curves** – Average Precision (AP) for all 9 models  
✅ **Feature Importance** – Top features from Random Forest variants  
✅ **Model Leaderboard** – Bar chart comparing avg_precision, roc_auc, f1, recall, precision, accuracy  

---

## Expected Results

- **Best Average Precision:** Typically Weighted or SMOTE Random Forest
- **ROC-AUC:** Compare Weighted Logistic vs Weighted Random Forest
- **Leaderboard:** Shows all models ranked by multiple metrics
- **Class Imbalance Handling:** SMOTE and class weighting both reduce bias

---

## Reproducibility Tips

- Keep `random_state=42` for consistent results
- Address class imbalance (class_weight or SMOTE)
- Adjust decision thresholds for precision–recall trade-offs
- Monitor for data leakage during train–test split

---

## Project Structure
\`\`\`
Hospital_Readmission_Analysis/
├── Data/
│   └── diabetes.csv
├── notebooks/
│   └── 01_data_exploration.ipynb
├── README.md
└── requirements.txt
\`\`\`

---

## Future Improvements

- Hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
- Cross-validation for more robust evaluation
- Feature engineering (e.g., interaction terms)
- Deployment as a web API (Flask/FastAPI)
- Explainability analysis (SHAP, LIME)

---

## Author
Pawan Kumar

## License
MIT

My EDA insights

As age increases number of patients also increases and reaches peak 
around 70-80 followed by 60-70,50-60,80-90 

lesser number of readmission in younger years of 0-20 years
and sudden spike in readmission in 20-30 years it can be due to less number of data in that range
and the error bar is also high conforming the spequealation
the rest age gap shows a average readmission of 10 to 12 

So there is not much of a difference in the graph between readmission and lab procedure because in both remittance and non remittance the graph is equal and that's what we can see
So it denies the claims that as the lab procedures increase the readmission rate also increases so it denies it That's the conclusion from this graph

So the so in feature correlation we can see as a number of mitigation increase the number of time a patient spends 
in a hospital is also increased similarly we can say the number of procedure also increase as the number of medication 
increase there are similar feature relationship we can see also that is as the number of medication increases the number of
diagnosis also increases as one of the features that or correlation that we have seen also as the number of diagnosis increase the and 
counter ID also increase by looking at this feature correlation I don't think there is much of a difference because encounter ID is basically the 
idea that is used to identify patient right so it doesn't affect that much into the outcome as much as I can assume also OK I have said that and that's it that's what I can from it



AI polished EDA insights based on mine 

Age Analysis

Patient distribution increases with age, peaking around 70–80 years, followed by 60–70, 50–60, and 80–90.
Readmission rates are very low in younger patients (0–20 years).
A sudden spike in 20–30 years readmission may be due to low sample size in that range; error bars are high, supporting this speculation.
For most other age groups, readmission averages 10–12%, showing relatively stable risk across mid-aged and older patients.
Insight: Age alone shows some trend in readmission, but there is no dramatic difference across most adult age groups. Younger patients are less at risk, but small sample size in 20–30 years can distort patterns.

Lab Procedures vs Readmission

Comparing readmitted vs non-readmitted patients by number of lab procedures shows no significant difference.
Contrary to some claims, more lab procedures do not appear to increase readmission risk.
Insight: Lab procedure count alone is not a predictive feature for readmission. This is important because it prevents us from making incorrect assumptions when selecting features for ML.

Feature Correlation

Number of medications vs time in hospital → positively correlated
Number of procedures vs number of medications → positively correlated
Number of diagnoses vs number of medications → positively correlated
Number of diagnoses vs encounter ID → slightly correlated
Observations:
Some features (like medications, procedures, diagnoses, and time in hospital) are interrelated, suggesting these may capture overlapping information about patient complexity.
Encounter ID is only an identifier; it does not affect outcomes and can be dropped from modeling.
Insight: Feature correlation helps identify redundant features and ensures we don’t use identifiers (like encounter ID) as predictors. It also shows that patient complexity (medications, procedures, diagnoses) may be important predictors.

General Observations

Data imbalance exists — readmitted patients (<30 days) are fewer than non-readmitted patients.
Features like lab procedures may not contribute significantly to prediction.
Features like medications, number of procedures, diagnoses, and hospital stay duration are correlated and potentially useful.
Outliers and small sample sizes in certain age groups should be considered during preprocessing.