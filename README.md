
# Breast Cancer Diagnosis: End-to-End Healthcare Data Analysis

**Domain:** Healthcare  |  **Task:** Binary classification (malignant vs. benign)  
**Dataset:** Breast Cancer Wisconsin (Diagnostic): 569 patient records, 30 numeric features computed from digitized images of fine-needle aspirate (FNA) biopsies of breast masses. (UCI ML Repository; distributed with scikit-learn.)

## 1. Problem statement
Can we accurately classify a tumour as malignant or benign from cell-nucleus measurements, and which measurements drive the decision? In a screening context, **missing a malignant case (false negative) is far costlier than a false alarm**, so recall on the malignant class is tracked alongside accuracy.

## 2. Project structure
```
├── data/breast_cancer.csv        # dataset exported as CSV
├── src/analysis.py               # full pipeline: EDA -> modelling -> evaluation -> interpretation
├── reports/metrics.json          # final numeric results
├── reports/figures/              # all visualizations (7 PNGs)
├── requirements.txt
└── README.md
```
**Run it:** `pip install -r requirements.txt && python src/analysis.py`

## 3. Methodology
1. **Data audit:** 569 rows, 30 features, 0 missing values, 0 duplicates. Classes: 357 benign (62.7%), 212 malignant (37.3%): moderately imbalanced.
2. **EDA:** class balance, per-class distributions, feature-vs-outcome correlation, multicollinearity heatmap.
3. **Modelling:** stratified 80/20 train/test split (seed 42). Three models compared with 5-fold stratified CV on the training set: Logistic Regression, RBF-SVM (both with standard scaling in a pipeline) and Random Forest.
4. **Tuning:** grid search over SVM `C` and `gamma`, optimizing F1.
5. **Evaluation:** held-out test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix.
6. **Interpretation:** permutation importance (SVM) and Random Forest importances.

Scaling is inside the CV pipeline, so there is no data leakage from the test fold.

## 4. Results
| Model (5-fold CV, train set) | Accuracy | Recall (malignant) |
|---|---|---|
| Logistic Regression | 0.974 | 0.953 |
| SVM (RBF) | 0.971 | 0.947 |
| Random Forest | 0.960 | 0.935 |

**Final tuned SVM (C=10, gamma='scale') on the 114-patient test set**

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.974 | 1.000 | 0.929 | 0.963 | 0.993 |

Out of 42 malignant cases in the test set, 39 were detected and 3 were missed; no benign case was wrongly flagged.

## 5. Key findings
- **Size and shape features separate the classes best.** Worst-case perimeter, area, radius and concave points are the strongest predictors; malignant nuclei are larger and have more irregular contours.
- **Simple models are competitive.** Regularized logistic regression matched the tuned SVM in CV and beat the Random Forest, which suggests the classes are nearly linearly separable after scaling.
- **Heavy multicollinearity:** radius, perimeter and area correlate at ~0.99, so individual importance scores are shared among them and should not be over-interpreted.
- **Recall is the weak point.** The model is perfectly precise on the test set but still misses ~7% of malignant cases.

## 6. Limitations and next steps
- Small dataset (569) from one source; the test set has only 42 malignant cases, so metrics have wide confidence intervals.
- Tuned for F1, not recall; in practice, lower the decision threshold or tune for recall to reduce false negatives.
- Next steps: threshold optimization, calibration curves, repeated CV with confidence intervals, external validation, and SHAP explanations.
- This is an educational project, **not a clinical tool.**

## 7. Figures
| | |
|---|---|
| ![](reports/figures/01_class_distribution.png) | ![](reports/figures/02_feature_distributions.png) |
| ![](reports/figures/03_target_correlation.png) | ![](reports/figures/04_correlation_heatmap.png) |
| ![](reports/figures/05_model_comparison.png) | ![](reports/figures/06_evaluation.png) |
| ![](reports/figures/07_feature_importance.png) | |
