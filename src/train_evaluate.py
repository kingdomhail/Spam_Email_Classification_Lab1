from pathlib import Path
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "email.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"


def clean_text(text):
    """Normalize text while retaining digits for spam-related signals."""
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_and_split_data():
    data = pd.read_csv(DATA_PATH)
    data = data[data["Category"].isin({"ham", "spam"})].copy()
    data = data.drop_duplicates()
    data["label"] = data["Category"].map({"ham": 0, "spam": 1})

    train_data, test_data = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["label"],
    )
    return train_data, test_data


def plot_confusion_matrices(results):
    fig, axes = plt.subplots(1, len(results), figsize=(18, 5))

    for axis, (model_name, result) in zip(axes, results.items()):
        matrix = confusion_matrix(result["y_test"], result["predictions"], labels=[0, 1])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
            ax=axis,
        )
        axis.set_title(model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")

    fig.tight_layout()
    output_path = OUTPUT_DIR / "confusion_matrices.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix chart: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_data, test_data = load_and_split_data()
    print(f"Clean samples: {len(train_data) + len(test_data)}")
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")

    train_text = train_data["Message"].map(clean_text)
    test_text = test_data["Message"].map(clean_text)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=3000,
    )
    train_features = vectorizer.fit_transform(train_text)
    test_features = vectorizer.transform(test_text)
    y_train = train_data["label"]
    y_test = test_data["label"]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Linear SVM": SVC(
            kernel="linear",
            probability=True,
            random_state=42,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
    }

    results = {}
    metric_rows = []
    for model_name, model in models.items():
        model.fit(train_features, y_train)
        predictions = model.predict(test_features)
        results[model_name] = {
            "model": model,
            "predictions": predictions,
            "y_test": y_test,
        }

        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, predictions, pos_label=1, zero_division=0
                ),
            }
        )

        print(f"\n=== Classification Report: {model_name} ===")
        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Ham", "Spam"],
                zero_division=0,
            )
        )

    metrics = pd.DataFrame(metric_rows).set_index("Model")
    print("\n=== Model Comparison (Spam class metrics) ===")
    print(metrics.to_string(float_format=lambda value: f"{value:.4f}"))

    plot_confusion_matrices(results)

    best_model_name = metrics["F1-score"].idxmax()
    best_f1 = metrics.loc[best_model_name, "F1-score"]
    best_model = results[best_model_name]["model"]
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    model_path = MODEL_DIR / "best_spam_model.pkl"
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(best_model, model_path)

    print(f"\nBest model: {best_model_name} (F1-score: {best_f1:.4f})")
    print(f"Saved TF-IDF vectorizer: {vectorizer_path}")
    print(f"Saved best model: {model_path}")


if __name__ == "__main__":
    main()
