"""Shared feature preparation and model class (imported by train_model.py and predict.py)."""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Newer scikit-learn versions warn about LogisticRegression(C=...); the behaviour is unchanged.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

SEED = 42

# Features that carry signal (verified by repeated 5-fold CV).
FEATURES = [
    "verified_purchase",
    "duplicate_text_flag",
    "extreme_posting_pattern",
    "has_media",
    "other_users_interacted",
    "reviewer_account_age_days",
    "review_edit_count",
]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Select and transform features. Used by both training and predict.py."""
    X = df[FEATURES].copy()
    X["reviewer_account_age_days"] = np.log1p(X["reviewer_account_age_days"])
    return X


class BlendedClassifier(BaseEstimator, ClassifierMixin):
    """Average of a scaled logistic regression and a random forest."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.lr_ = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)
        ).fit(X, y)
        self.rf_ = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=20, random_state=SEED, n_jobs=-1
        ).fit(X, y)
        return self

    def predict_proba(self, X):
        # Rank-free simple average of the two probability estimates.
        p = (self.lr_.predict_proba(X)[:, 1] + self.rf_.predict_proba(X)[:, 1]) / 2
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
