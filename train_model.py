"""
Fake Review Classifier - training script.

What changed vs. the first version:
  * Uses only the features that actually carry signal (the other columns were
    shown by cross-validation to be noise and made the model worse).
  * Log-transforms reviewer_account_age_days (heavily skewed).
  * Averages a logistic regression and a random forest (ensemble).
  * Picks the decision threshold from out-of-fold predictions on the TRAINING
    data only, so the test set stays a clean, honest evaluation.
  * Everything (scaling + model) lives in one pipeline saved to a single file.

Run from the repo root:  python train_model.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from fakereview import FEATURES, SEED, BlendedClassifier, prepare
from sklearn.preprocessing import StandardScaler

DATA_PATH = "assets/synthetic_review_dataset_2000.csv"
MODEL_PATH = "fake_review_model.pkl"
def evaluate(name, y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    print(f"{name:28s} thr={threshold:.2f}  acc={accuracy_score(y_true, pred):.3f}  "
          f"bal_acc={balanced_accuracy_score(y_true, pred):.3f}  "
          f"fake_F1={f1_score(y_true, pred):.3f}  AUC={roc_auc_score(y_true, proba):.3f}")
    return pred


def main():
    df = pd.read_csv(DATA_PATH).drop_duplicates().drop(columns=["review_id"], errors="ignore")
    y = df["fake_review"]
    X = prepare(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # --- Choose decision threshold using training data only ---------------
    model = BlendedClassifier()
    oof = cross_val_predict(
        model, X_train, y_train,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        method="predict_proba",
    )[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    # Balanced accuracy weights both classes equally, so it can't be "gamed"
    # by predicting everything as genuine (84% of the data).
    scores = [balanced_accuracy_score(y_train, oof >= t) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(scores))])

    # --- Fit on all training data, evaluate once on the untouched test set -
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    print("Majority-class accuracy (predict 'genuine' always):",
          round(1 - y_test.mean(), 3))
    print()
    # Original model, for comparison on the same split
    from sklearn.model_selection import train_test_split as tts
    Xo = df.drop(columns=["fake_review"])
    Xo_tr, Xo_te, _, _ = tts(Xo, y, test_size=0.20, random_state=SEED, stratify=y)
    sc = StandardScaler().fit(Xo_tr)
    old = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    old.fit(sc.transform(Xo_tr), y_train)
    evaluate("Original (LR, all features)", y_test,
             old.predict_proba(sc.transform(Xo_te))[:, 1], 0.5)
    pred = evaluate("New (blend, tuned threshold)", y_test, proba, best_threshold)

    print("\nClassification report (new model):")
    print(classification_report(y_test, pred, target_names=["genuine", "fake"]))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, pred))

    # --- Refit on ALL data for the shipped model --------------------------
    final = BlendedClassifier().fit(X, y)
    joblib.dump({"model": final, "threshold": best_threshold,
                 "features": FEATURES}, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH} (threshold={best_threshold:.2f})")


if __name__ == "__main__":
    main()
