"""
End-to-end analysis: Breast Cancer Wisconsin (Diagnostic) dataset.
Domain: Healthcare | Task: binary classification (malignant vs benign)

Run:  python src/analysis.py
Outputs: data/breast_cancer.csv, reports/figures/*.png, reports/metrics.json
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid", context="notebook")
GREEN, RED = "#4C9F70", "#D1495B"

# ---------------------------------------------------------------- 1. LOAD
raw = load_breast_cancer(as_frame=True)
df = raw.frame.copy()
# In sklearn: target 0 = malignant, 1 = benign. Recode to a clearer label.
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
df["is_malignant"] = (df["target"] == 0).astype(int)
df = df.drop(columns="target")
df.to_csv(ROOT / "data" / "breast_cancer.csv", index=False)
features = list(raw.feature_names)
X, y = df[features], df["is_malignant"]

# ---------------------------------------------------------------- 2. EDA
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicates:", int(df.duplicated().sum()))
print(df["diagnosis"].value_counts())

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x="diagnosis", order=["Benign", "Malignant"],
              hue="diagnosis", palette={"Benign": GREEN, "Malignant": RED},
              legend=False, ax=ax)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_title("Class distribution"); ax.set_xlabel(""); ax.set_ylabel("Patients")
fig.tight_layout(); fig.savefig(FIG / "01_class_distribution.png", dpi=150); plt.close(fig)

mean_feats = ["mean radius", "mean texture", "mean perimeter", "mean area",
              "mean concavity", "mean concave points"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, f in zip(axes.ravel(), mean_feats):
    sns.kdeplot(data=df, x=f, hue="diagnosis", fill=True, common_norm=False,
                palette={"Benign": GREEN, "Malignant": RED}, ax=ax)
    ax.set_title(f)
fig.suptitle("Feature distributions by diagnosis", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "02_feature_distributions.png", dpi=150); plt.close(fig)

corr_target = X.corrwith(y).sort_values()
fig, ax = plt.subplots(figsize=(7, 9))
ax.barh(corr_target.index, corr_target.values,
        color=[RED if v > 0 else GREEN for v in corr_target])
ax.set_title("Correlation of each feature with malignancy"); ax.set_xlabel("Pearson r")
fig.tight_layout(); fig.savefig(FIG / "03_target_correlation.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(X[[c for c in features if c.startswith("mean")]].corr(),
            annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation heatmap: mean features (radius/perimeter/area overlap)")
fig.tight_layout(); fig.savefig(FIG / "04_correlation_heatmap.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 3. MODEL
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

models = {
    "Logistic Regression": Pipeline([("sc", StandardScaler()),
                                     ("m", LogisticRegression(max_iter=5000))]),
    "SVM (RBF)": Pipeline([("sc", StandardScaler()),
                           ("m", SVC(probability=True, random_state=SEED))]),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}
cv_rows = []
for name, m in models.items():
    cv_rows.append({
        "model": name,
        "cv_accuracy": cross_val_score(m, X_tr, y_tr, cv=cv, scoring="accuracy").mean(),
        "cv_recall": cross_val_score(m, X_tr, y_tr, cv=cv, scoring="recall").mean()})
cv_df = pd.DataFrame(cv_rows).set_index("model").round(4)
print("\n5-fold CV (train set):\n", cv_df)

fig, ax = plt.subplots(figsize=(7, 4))
cv_df.plot.bar(ax=ax, color=["#3D5A80", "#EE6C4D"], rot=0)
ax.set_ylim(0.9, 1.0); ax.set_title("Cross-validated model comparison"); ax.set_ylabel("Score")
fig.tight_layout(); fig.savefig(FIG / "05_model_comparison.png", dpi=150); plt.close(fig)

grid = GridSearchCV(
    models["SVM (RBF)"],
    {"m__C": [0.1, 1, 10, 100], "m__gamma": ["scale", 0.01, 0.001]},
    cv=cv, scoring="f1", n_jobs=-1)
grid.fit(X_tr, y_tr)
best = grid.best_estimator_
print("\nBest SVM params:", grid.best_params_, "| CV F1:", round(grid.best_score_, 4))

# ---------------------------------------------------------------- 4. EVALUATE
pred = best.predict(X_te)
proba = best.predict_proba(X_te)[:, 1]
metrics = {
    "dataset_rows": int(df.shape[0]),
    "n_features": len(features),
    "best_params": grid.best_params_,
    "test_accuracy": round(accuracy_score(y_te, pred), 4),
    "test_precision": round(precision_score(y_te, pred), 4),
    "test_recall": round(recall_score(y_te, pred), 4),
    "test_f1": round(f1_score(y_te, pred), 4),
    "test_roc_auc": round(roc_auc_score(y_te, proba), 4),
    "cv_comparison": cv_df.to_dict(orient="index"),
}
print(json.dumps(metrics, indent=2))
(ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_te, pred, display_labels=["Benign", "Malignant"], cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion matrix (test set)"); axes[0].grid(False)
RocCurveDisplay.from_predictions(y_te, proba, ax=axes[1], name="Tuned SVM")
axes[1].plot([0, 1], [0, 1], "k--", alpha=.4); axes[1].set_title("ROC curve (test set)")
fig.tight_layout(); fig.savefig(FIG / "06_evaluation.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 5. INTERPRET
rf = RandomForestClassifier(n_estimators=500, random_state=SEED).fit(X_tr, y_tr)
perm = permutation_importance(best, X_te, y_te, n_repeats=30,
                              random_state=SEED, scoring="recall")
imp = pd.Series(perm.importances_mean, index=features).sort_values().tail(10)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp.plot.barh(ax=axes[0], color="#3D5A80")
axes[0].set_title("Permutation importance (tuned SVM, recall)")
rf_imp = pd.Series(rf.feature_importances_, index=features).sort_values()
rf_imp.tail(10).plot.barh(ax=axes[1], color="#EE6C4D")
axes[1].set_title("Random Forest importance (top 10)")
fig.tight_layout(); fig.savefig(FIG / "07_feature_importance.png", dpi=150); plt.close(fig)
print("\nTop RF features:", list(rf_imp.tail(5).index[::-1]))
print("Done.")
