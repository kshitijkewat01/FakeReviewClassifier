
import joblib
import pandas as pd

# Load the trained model
saved = joblib.load("fake_review_model.pkl")

model = saved["model"]
scaler = saved["scaler"]
feature_names = saved["feature_names"]

# Enter information about a new review
new_review = {
    "review_age_days": 2,
    "review_length_words": 50,
    "review_length_characters": 60,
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
    "extreme_posting_pattern": 1
}

# Convert input into a DataFrame
input_df = pd.DataFrame([new_review])

# Ensure features are in the correct order
input_df = input_df[feature_names]

# Apply the same scaling used during training
input_scaled = scaler.transform(input_df)

# Predict
prediction = model.predict(input_scaled)[0]

# Get prediction probability
probability = model.predict_proba(input_scaled)[0]

if prediction == 1:
    print("Prediction: FAKE REVIEW")
else:
    print("Prediction: GENUINE REVIEW")

print("Genuine probability:", round(probability[0] * 100, 2), "%")
print("Fake probability:", round(probability[1] * 100, 2), "%")
