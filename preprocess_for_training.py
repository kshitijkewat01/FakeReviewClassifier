"""
Fake Review Classifier - data preparation
This script prepares the dataset for machine-learning training.
It deliberately does NOT train a model yet.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load the dataset
df = pd.read_csv("assets/synthetic_review_dataset_2000.csv")

print("Original dataset shape:", df.shape)

# 2. Remove exact duplicate rows (none were found in the supplied dataset,
# but this check is useful if the file changes later)
df = df.drop_duplicates()

# 3. Remove the review_id column
# It is an identifier, not a meaningful signal for whether a review is fake.
df = df.drop(columns=["review_id"], errors="ignore")

# 4. Handle missing values
# All columns in the supplied file were complete. These safeguards handle
# missing values if you add/change data later.
numeric_columns = df.select_dtypes(include="number").columns
categorical_columns = df.select_dtypes(exclude="number").columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

for column in categorical_columns:
    if df[column].isna().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# 5. Separate the answer (target) from the input features
# fake_review: 0 = genuine, 1 = fake
X = df.drop(columns=["fake_review"])
y = df["fake_review"]

# 6. Split BEFORE fitting preprocessing tools.
# Stratify keeps the genuine/fake proportion similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Scale numeric features.
# Fit the scaler ONLY on training data to avoid data leakage.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training features:", X_train_scaled.shape)
print("Testing features:", X_test_scaled.shape)
print("\nData preparation complete.")
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
print("\nFake-review proportion in full data:", round(y.mean(), 3))
print("Fake-review proportion in training data:", round(y_train.mean(), 3))
print("Fake-review proportion in testing data:", round(y_test.mean(), 3))

# ============================================================
# TRAINING STARTS HERE
# Next, choose a model, call model.fit(X_train_scaled, y_train),
# predict with X_test_scaled, and evaluate against y_test.
# ============================================================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 1. Create the model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

# 2. Train the model
model.fit(X_train_scaled, y_train)

# 3. Make predictions
y_pred = model.predict(X_test_scaled)

# 4. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

model.fit(X_train_scaled, y_train)


from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))


import joblib

# Save model and scaler together
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "feature_names": X_train.columns.tolist()
    },
    "fake_review_model.pkl"
)

print("Model saved successfully!")