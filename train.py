"""
Training script for Toxic Comment Classification model.
Loads the Jigsaw dataset, trains a multi-label classifier, and saves the model.
"""

import pandas as pd
import numpy as np
import re
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from scipy.special import expit  # Sigmoid function for probability calibration
import warnings

warnings.filterwarnings('ignore')

# Define paths
DATA_DIR = Path('data')
MODEL_DIR = Path('model')
TRAIN_FILE = DATA_DIR / 'train.csv'
MODEL_FILE = MODEL_DIR / 'model.pkl'
VECTORIZER_FILE = MODEL_DIR / 'vectorizer.pkl'

# Create directories if they don't exist
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# Labels to classify
LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']


def clean_text(text):
    """Clean and preprocess text."""
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove special characters but keep spaces and alphanumeric
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # Strip whitespace
    text = text.strip()

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text


def load_and_prepare_data():
    """Load and prepare training data."""
    print(f"Loading data from {TRAIN_FILE}...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {TRAIN_FILE}.\n"
            f"Please download train.csv from: "
            f"https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data"
        )

    df = pd.read_csv(TRAIN_FILE)
    print(f"Loaded {len(df)} samples")

    # Remove rows with missing comment_text
    df = df.dropna(subset=['comment_text'])
    print(f"After removing NaN: {len(df)} samples")

    # Clean text
    print("Cleaning text...")
    df['comment_text'] = df['comment_text'].apply(clean_text)

    # Remove empty comments
    df = df[df['comment_text'].str.len() > 0]
    print(f"After removing empty comments: {len(df)} samples")

    # Prepare features and labels
    X = df['comment_text']
    y = df[LABELS]

    return X, y, df


def train_model(X, y):
    """Train the multi-label classification model."""
    print("\nTraining model...")

    # TF-IDF Vectorization
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        strip_accents='unicode',
        lowercase=True,
        analyzer='word',
        token_pattern=r'\w{1,}'
    )
    X_vec = vectorizer.fit_transform(X)
    print(f"Vectorizer created with {X_vec.shape[1]} features")

    # Multi-label classifier
    print("Training MultiOutputClassifier with LinearSVC...")
    # Use probability=False because LinearSVC doesn't support predict_proba natively
    # But it does support decision_function which we'll use for confidence scores
    base_svm = LinearSVC(max_iter=2000, random_state=42, verbose=0, dual='auto')

    # Use MultiOutputClassifier for multi-label classification
    clf = MultiOutputClassifier(base_svm, n_jobs=-1)
    clf.fit(X_vec, y)

    return vectorizer, clf, X_vec


def evaluate_model(y_true, y_pred, y_pred_proba):
    """Evaluate the model and print metrics."""
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)

    # Per-label classification report
    print("\nPer-label Classification Report:")
    print("-" * 60)
    for i, label in enumerate(LABELS):
        report = classification_report(
            y_true.iloc[:, i],
            y_pred[:, i],
            output_dict=True,
            zero_division=0
        )
        f1 = report['1']['f1-score'] if '1' in report else 0
        print(f"{label:20} - F1-Score: {f1:.4f}")

    # Per-label ROC-AUC scores
    print("\nPer-label ROC-AUC Scores:")
    print("-" * 60)
    roc_scores = []
    for i, label in enumerate(LABELS):
        # Handle edge cases
        unique_vals = np.unique(y_true.iloc[:, i])
        if len(unique_vals) < 2:
            roc_auc = 0.0
            print(f"{label:20} - ROC-AUC: N/A (only one class in data)")
        else:
            roc_auc = roc_auc_score(y_true.iloc[:, i], y_pred_proba[:, i])
            roc_scores.append(roc_auc)
            print(f"{label:20} - ROC-AUC: {roc_auc:.4f}")

    # Macro averages
    print("\n" + "-" * 60)

    # Macro F1-Score
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"Macro F1-Score: {macro_f1:.4f}")

    # Macro ROC-AUC
    if roc_scores:
        macro_roc_auc = np.mean(roc_scores)
        print(f"Macro ROC-AUC:  {macro_roc_auc:.4f}")

    print("="*60)


def main():
    """Main training pipeline."""
    try:
        # Load and prepare data
        X, y, df = load_and_prepare_data()

        # Train model
        vectorizer, model, X_vec = train_model(X, y)

        # Get predictions for evaluation
        print("\nGenerating predictions for evaluation...")
        y_pred = model.predict(X_vec)

        # Get probability scores from decision_function with sigmoid calibration
        y_pred_proba = np.zeros((X_vec.shape[0], len(LABELS)))
        for i, estimator in enumerate(model.estimators_):
            scores = estimator.decision_function(X_vec)
            y_pred_proba[:, i] = expit(scores)  # Apply sigmoid

        # Evaluate
        evaluate_model(y, y_pred, y_pred_proba)

        # Save model and vectorizer
        print(f"\nSaving vectorizer to {VECTORIZER_FILE}...")
        joblib.dump(vectorizer, VECTORIZER_FILE)

        print(f"Saving model to {MODEL_FILE}...")
        joblib.dump(model, MODEL_FILE)

        print("\n[OK] Training complete! Model and vectorizer saved.")
        print(f"  - Vectorizer: {VECTORIZER_FILE}")
        print(f"  - Model: {MODEL_FILE}")

    except Exception as e:
        print(f"\n[ERROR] Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
