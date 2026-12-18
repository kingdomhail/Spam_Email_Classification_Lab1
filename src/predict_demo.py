from pathlib import Path
import re
import sys

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"
MODEL_PATH = PROJECT_ROOT / "models" / "best_spam_model.pkl"

EXAMPLE_EMAILS = (
    "URGENT! Your mobile number has won $5,000 cash prize. "
    "Call 09061701461 to claim now!",
    "Hi team, please find attached the meeting notes for tomorrow's "
    "Machine Learning lab.",
    "Unrealistic Promises: High financial returns with zero risk or unconditional high-value giveaways.",
    "Suspicious Call-to-Action (CTA): Directing recipients to external unverified links to harvest personal data."
)


def clean_text(text):
    """Apply the same normalization used during model training."""
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_email(email, vectorizer, model):
    cleaned_email = clean_text(email)
    features = vectorizer.transform([cleaned_email])
    prediction = model.predict(features)[0]
    predicted_class_index = list(model.classes_).index(prediction)
    confidence = model.predict_proba(features)[0][predicted_class_index] * 100

    label = "SPAM (Thư rác)" if prediction == 1 else "NOT SPAM (Thư thường)"
    return label, confidence


def print_prediction(email, vectorizer, model):
    label, confidence = predict_email(email, vectorizer, model)
    print(f"Prediction: {label} | Confidence: {confidence:.2f}%")


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    missing_files = [
        path for path in (VECTORIZER_PATH, MODEL_PATH) if not path.is_file()
    ]
    if missing_files:
        for path in missing_files:
            print(f"Required model file not found: {path}")
        print("Run 'python src/train_evaluate.py' first, then try again.")
        return 1

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)

    print("=== Example predictions ===")
    for example in EXAMPLE_EMAILS:
        print(f"\nEmail: {example}")
        print_prediction(example, vectorizer, model)

    print("\n=== Interactive email classification ===")
    while True:
        try:
            email = input("Enter email content (or 'exit'/'quit' to finish): ")
        except EOFError:
            print("\nInput closed. Exiting.")
            break

        if email.strip().lower() in {"exit", "quit"}:
            print("Exiting.")
            break
        if not email.strip():
            continue

        print_prediction(email, vectorizer, model)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
