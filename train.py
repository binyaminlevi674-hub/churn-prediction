"""Train churn models, evaluate them, and save diagnostic plots.

Run:  python train.py
Saves a model-comparison table, ROC curves, a confusion matrix, and the top
predictive features to results/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

from churn import load_clean, split_feature_types, build_models, TARGET


def top_features(pipeline, n: int = 15) -> pd.Series:
    """Pull feature importances (RF) or absolute coefficients (logreg)."""
    pre = pipeline.named_steps["pre"]
    names = pre.get_feature_names_out()
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    else:
        vals = np.abs(clf.coef_[0])
    return pd.Series(vals, index=names).sort_values(ascending=False).head(n)


def main(out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    df = load_clean()
    numeric, categorical = split_feature_types(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0)

    models = build_models(numeric, categorical)
    rows = []
    plt.figure(figsize=(7, 6))

    best_name, best_auc, best_pipe = None, -1.0, None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        auc = roc_auc_score(y_test, proba)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        rows.append({
            "model": name,
            "accuracy": report["accuracy"],
            "precision_churn": report["1"]["precision"],
            "recall_churn": report["1"]["recall"],
            "f1_churn": report["1"]["f1-score"],
            "roc_auc": auc,
        })
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        if auc > best_auc:
            best_name, best_auc, best_pipe = name, auc, pipe

    # ROC plot
    plt.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=120)
    plt.close()

    results = pd.DataFrame(rows).set_index("model").round(3)
    results.to_csv(os.path.join(out_dir, "model_comparison.csv"))
    print("Model comparison (test set):\n")
    print(results.to_string())
    print(f"\nBest model by ROC-AUC: {best_name} ({best_auc:.3f})")

    # Confusion matrix for the best model
    preds = (best_pipe.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["retained", "churned"], cmap="Blues")
    plt.title(f"Confusion matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=120)
    plt.close()

    # Top predictive features for the best model
    feats = top_features(best_pipe)
    plt.figure(figsize=(8, 6))
    feats.iloc[::-1].plot(kind="barh", color="#4f81bd")
    plt.title(f"Top predictive features — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=120)
    plt.close()
    print("\nTop predictive features:")
    print(feats.round(3).to_string())


if __name__ == "__main__":
    main()
