import joblib
import pandas as pd

from fakereview import prepare, BlendedClassifier  # noqa: F401  (needed to unpickle)

saved = joblib.load("fake_review_model.pkl")
model = saved["model"]
threshold = saved["threshold"]

# Enter information about a new review (extra columns are ignored)
new_review = {
    "review_age_days": 2,
    "review_length_words": 50,
    "review_length_characters": 300,
    "reviewer_account_age_days": 60,
    "reviewer_total_reviews": 15,
    "reviewer_comment_count": 2,
    "review_edit_count": 0,
    "has_media": 1,
    "has_attachment": 1,
    "other_users_interacted": 0,
    "helpful_votes": 0,
    "business_owner_reply_count": 0,
    "verified_purchase": 0,
    "rating": 4,
    "duplicate_text_flag": 0,
    "extreme_posting_pattern": 1,
}

X = prepare(pd.DataFrame([new_review]))
fake_probability = model.predict_proba(X)[0, 1]

print("Prediction:", "FAKE REVIEW" if fake_probability >= threshold else "GENUINE REVIEW")
print("Fake score:", round(fake_probability * 100, 2), "%  (flagged as fake at >=", round(threshold * 100), "%)")
