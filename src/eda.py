from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "email.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def print_class_distribution(name, data):
    counts = data["label"].value_counts().sort_index()
    percentages = data["label"].value_counts(normalize=True).sort_index() * 100
    print(f"\n{name}: shape={data.shape}")
    for label in (0, 1):
        class_name = "ham" if label == 0 else "spam"
        count = int(counts.get(label, 0))
        percentage = float(percentages.get(label, 0.0))
        print(f"  {class_name}: {count} records ({percentage:.2f}%)")


def add_auxiliary_features(train_data):
    train = train_data.copy()
    messages = train["Message"].fillna("").astype(str)
    train["char_len"] = messages.str.len()
    train["digit_count"] = messages.str.count(r"\d")
    return train


def plot_univariate(train_data):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    class_counts = train_data["label"].value_counts().sort_index()
    axes[0].bar(
        ["ham", "spam"],
        [class_counts.get(0, 0), class_counts.get(1, 0)],
        color=["steelblue", "tomato"],
        edgecolor="black",
    )
    axes[0].set_title("Train Class Distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Number of Records")

    sns.histplot(train_data["char_len"], kde=True, ax=axes[1], color="steelblue")
    axes[1].set_title("Email Character Length Distribution")
    axes[1].set_xlabel("Character Length")
    axes[1].set_ylabel("Frequency")

    sns.boxplot(y=train_data["char_len"], ax=axes[2], color="lightsteelblue")
    axes[2].set_title("Character Length Outliers")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Character Length")

    fig.tight_layout()
    univariate_path = OUTPUT_DIR / "eda_univariate.png"
    fig.savefig(univariate_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved univariate EDA chart: {univariate_path}")


def top_spam_keywords(train_data, top_n=10):
    spam_messages = train_data.loc[train_data["label"] == 1, "Message"]
    words = []
    extra_stop_words = {
        "call",
        "text",
        "txt",
        "reply",
        "mobile",
        "free",
        "claim",
        "now",
        "won",
        "com",
        "www",
        "http",
    }
    stop_words = set(ENGLISH_STOP_WORDS) | extra_stop_words

    for message in spam_messages.fillna("").astype(str):
        words.extend(
            word
            for word in re.findall(r"[A-Za-z]+", message.lower())
            if len(word) >= 3 and word not in stop_words
        )

    return pd.Series(words).value_counts().head(top_n).sort_values(ascending=True)


def plot_bivariate(train_data):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.boxplot(
        data=train_data,
        x="label",
        y="char_len",
        ax=axes[0],
        hue="label",
        palette={0: "steelblue", 1: "tomato"},
        legend=False,
    )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["ham", "spam"])
    axes[0].set_title("Character Length by Class")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Character Length")
    char_upper = train_data["char_len"].quantile(0.99)
    axes[0].set_ylim(0, max(char_upper, 1))

    sns.boxplot(
        data=train_data,
        x="label",
        y="digit_count",
        ax=axes[1],
        hue="label",
        palette={0: "steelblue", 1: "tomato"},
        legend=False,
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["ham", "spam"])
    axes[1].set_title("Digit Count by Class")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Digit Count")
    digit_upper = train_data["digit_count"].quantile(0.99)
    axes[1].set_ylim(0, max(digit_upper, 1))

    keyword_counts = top_spam_keywords(train_data)
    if keyword_counts.empty:
        axes[2].text(
            0.5,
            0.5,
            "No spam keywords available",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
    else:
        axes[2].barh(keyword_counts.index, keyword_counts.values, color="tomato")
        axes[2].set_xlabel("Frequency")
    axes[2].set_title("Top 10 Spam Keywords")
    axes[2].set_ylabel("Keyword")

    fig.tight_layout()
    bivariate_path = OUTPUT_DIR / "eda_bivariate.png"
    fig.savefig(bivariate_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved bivariate EDA chart: {bivariate_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Schema Audit (Initial Data) ===")
    df = pd.read_csv(DATA_PATH)
    print(f"Shape: {df.shape}")
    print("\nColumn data types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    print(f"\nDuplicate records: {df.duplicated().sum()}")
    print("\nCategory frequency (all values):")
    print(df["Category"].value_counts(dropna=False))

    print("\n=== Cleaning ===")
    valid_labels = {"ham", "spam"}
    cleaned = df[df["Category"].isin(valid_labels)].copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["label"] = cleaned["Category"].map({"ham": 0, "spam": 1})
    print(f"Clean valid sample count: {len(cleaned)}")

    train_data, test_data = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["label"],
    )

    print("\n=== Stratified Split ===")
    print_class_distribution("Training set", train_data)
    print_class_distribution("Test set", test_data)
    print("\nTest set is locked: no test data will be used for EDA.")

    train_data = add_auxiliary_features(train_data)

    plot_univariate(train_data)
    plot_bivariate(train_data)

    print("\nEDA completed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
