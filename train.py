"""
Movie Genre Classification — Training Script
==============================================
Predicts a movie's genre from its plot summary using TF-IDF text
features and a choice of classic ML classifiers.

Usage:
    python train.py                          # uses data/sample_train.csv, Logistic Regression
    python train.py --data data/train.csv    # use your own (e.g. real Kaggle) dataset
    python train.py --model nb               # Naive Bayes
    python train.py --model svm              # Support Vector Machine
    python train.py --model logreg           # Logistic Regression (default)

Expected CSV columns: 'plot' (text) and 'genre' (label).
If your file uses different column names, pass --text-col / --label-col.
"""

import argparse
import re
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, strip punctuation/numbers/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data(path: str, text_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=[text_col, label_col])
    df[text_col] = df[text_col].apply(clean_text)
    df = df[df[text_col].str.len() > 0]
    return df


def build_model(model_name: str):
    if model_name == "nb":
        return MultinomialNB()
    elif model_name == "svm":
        return LinearSVC()
    elif model_name == "logreg":
        return LogisticRegression(max_iter=1000)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description="Train a movie genre classifier.")
    parser.add_argument("--data", default="data/sample_train.csv", help="Path to training CSV")
    parser.add_argument("--text-col", default="plot", help="Column containing the plot text")
    parser.add_argument("--label-col", default="genre", help="Column containing the genre label")
    parser.add_argument("--model", default="logreg", choices=["logreg", "nb", "svm"],
                         help="Which classifier to train")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data for testing")
    parser.add_argument("--out", default="model/genre_classifier.joblib", help="Where to save the trained model")
    args = parser.parse_args()

    print(f"Loading data from {args.data} ...")
    df = load_data(args.data, args.text_col, args.label_col)
    print(f"Loaded {len(df)} rows across {df[args.label_col].nunique()} genres.")
    print(df[args.label_col].value_counts(), "\n")

    X = df[args.text_col]
    y = df[args.label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y if y.value_counts().min() > 1 else None
    )

    print("Vectorizing text with TF-IDF ...")
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=1,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print(f"Training {args.model} classifier ...")
    clf = build_model(args.model)
    clf.fit(X_train_tfidf, y_train)

    y_pred = clf.predict(X_test_tfidf)

    print("\n=== Evaluation ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion matrix (rows = true, cols = predicted):")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df, "\n")

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": clf, "labels": labels}, args.out)
    print(f"Model saved to {args.out}")


if __name__ == "__main__":
    main()
