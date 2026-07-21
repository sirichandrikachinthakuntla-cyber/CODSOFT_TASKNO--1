"""
Movie Genre Classification — Prediction Script
=================================================
Loads a trained model and predicts the genre of new plot summaries.

Usage:
    python predict.py --text "A detective must catch a serial killer before he strikes again."
    python predict.py --interactive
"""

import argparse
import re
import joblib


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_genre(text: str, bundle: dict):
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    X = vectorizer.transform([clean_text(text)])

    pred = model.predict(X)[0]

    # If the model supports probabilities, show top-3
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        top3 = sorted(zip(model.classes_, probs), key=lambda x: -x[1])[:3]
        return pred, top3
    return pred, None


def main():
    parser = argparse.ArgumentParser(description="Predict a movie's genre from its plot.")
    parser.add_argument("--model", default="model/genre_classifier.joblib", help="Path to trained model")
    parser.add_argument("--text", help="Plot summary text to classify")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive mode")
    args = parser.parse_args()

    bundle = joblib.load(args.model)

    if args.interactive:
        print("Enter a plot summary (or 'quit' to exit):")
        while True:
            text = input("\n> ")
            if text.strip().lower() in ("quit", "exit"):
                break
            pred, top3 = predict_genre(text, bundle)
            print(f"Predicted genre: {pred}")
            if top3:
                print("Top 3 probabilities:")
                for genre, prob in top3:
                    print(f"  {genre}: {prob:.2%}")
    elif args.text:
        pred, top3 = predict_genre(args.text, bundle)
        print(f"Predicted genre: {pred}")
        if top3:
            print("Top 3 probabilities:")
            for genre, prob in top3:
                print(f"  {genre}: {prob:.2%}")
    else:
        print("Provide --text 'your plot summary' or use --interactive")


if __name__ == "__main__":
    main()
