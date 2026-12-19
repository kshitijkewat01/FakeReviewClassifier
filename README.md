# Fake Review Classifier

A small machine-learning project that predicts whether an online review is **fake or genuine** using metadata about the review and the reviewer (for example: is it a verified purchase, was the text duplicated, how old is the reviewer's account).

It is trained on a synthetic dataset of 2,000 reviews (about 16% fake) and uses a blend of **logistic regression** and a **random forest** built with scikit-learn.

> **Note:** this model looks at review *metadata*, not the review text itself, and it is trained on synthetic data. Treat it as a learning/demo project, not a production fraud detector. See [Limitations](#limitations).

## Project structure

```
FakeReviewClassifier/
├── assets/
│   └── synthetic_review_dataset_2000.csv   # training data
├── packages/
│   └── requirements.txt                    # Python dependencies
├── fakereview.py                           # shared feature prep + model class
├── train_model.py                          # trains and evaluates the model
├── predict.py                              # classifies a new review
├── fake_review_model.pkl                   # trained model (created by train_model.py)
└── README.md
```

## Requirements

- Python 3.9 or newer
- `pip` (comes with Python)
- Git (only needed to download the project)

## Setup (Windows, macOS, Linux)

**1. Download the project**

```bash
git clone https://github.com/kshitijkewat01/FakeReviewClassifier.git
cd FakeReviewClassifier
```

**2. Create a virtual environment** (keeps the dependencies separate from the rest of your computer)

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**3. Install the dependencies**

```bash
pip install -r packages/requirements.txt
```

## Usage

Run all commands from the project's root folder (the one containing `train_model.py`).

### Train the model

```bash
python train_model.py
```

This loads the dataset, trains the model, prints accuracy and a classification report on a held-out test set, and saves the result to `fake_review_model.pkl`.

### Predict on a new review

Open `predict.py`, edit the values in the `new_review` dictionary, then run:

```bash
python predict.py
```

Example output:

```
Prediction: FAKE REVIEW
Fake score: 36.31 %  (flagged as fake at >= 18 %)
```

The input fields are:

| Field | Meaning |
|---|---|
| `review_age_days` | How old the review is |
| `review_length_words` / `review_length_characters` | Size of the review text |
| `reviewer_account_age_days` | How old the reviewer's account is |
| `reviewer_total_reviews` | Number of reviews the reviewer has written |
| `reviewer_comment_count` | Number of comments the reviewer has written |
| `review_edit_count` | Times the review was edited |
| `has_media` / `has_attachment` | 1 if the review has photos/video or an attachment, else 0 |
| `other_users_interacted` | 1 if other users interacted with the review, else 0 |
| `helpful_votes` | Helpful votes the review received |
| `business_owner_reply_count` | Replies from the business owner |
| `verified_purchase` | 1 if the purchase was verified, else 0 |
| `rating` | Star rating (1-5) |
| `duplicate_text_flag` | 1 if the text duplicates another review, else 0 |
| `extreme_posting_pattern` | 1 if the reviewer shows an extreme posting pattern, else 0 |

Only some of these influence the prediction (see below); the rest are accepted but ignored.

## How it works

1. **Features:** the model uses 7 features that were found to carry real signal: `verified_purchase`, `duplicate_text_flag`, `extreme_posting_pattern`, `has_media`, `other_users_interacted`, `reviewer_account_age_days` (log-transformed) and `review_edit_count`. The other columns behaved like noise and made results worse.
2. **Model:** the fake-probability is the average of a logistic regression and a random forest.
3. **Threshold:** because only ~16% of reviews are fake, the cut-off for calling a review fake is tuned (using cross-validation on the training data only) instead of using the default 50%. This is why you'll see a threshold such as 18%.
4. **Evaluation:** 80/20 stratified train/test split; the test set is used only once for the final report.

## Results

Using repeated 5-fold cross-validation on the 2,000-review dataset:

| Metric | Value |
|---|---|
| Accuracy | ~66% |
| Balanced accuracy | ~67% |
| Fake-class F1 | ~0.40 |
| ROC AUC | ~0.71 |

For reference, always answering "genuine" scores 84% accuracy but catches zero fake reviews, which is why balanced accuracy and F1 are reported.

## Limitations

- The dataset is **synthetic** and its labels are noisy, so accuracy is capped at roughly 0.70 AUC no matter which model is used. Better data, not a better algorithm, is what would improve it.
- The model never reads the review text. Real-world fake-review detection depends heavily on text, so adding text features (for example TF-IDF) on a real labeled dataset would be the best next step.
- Predictions are probabilities, not proof. Don't use them to accuse a real person or business.

## Troubleshooting

- **`FileNotFoundError: fake_review_model.pkl`** - run `python train_model.py` first, and run commands from the project's root folder.
- **Warnings or errors when loading the model** - the `.pkl` file is tied to the scikit-learn version it was created with. Re-run `python train_model.py` on your machine to regenerate it.
- **`python` not found** - on macOS/Linux use `python3`; on Windows install Python from python.org and tick "Add Python to PATH".
