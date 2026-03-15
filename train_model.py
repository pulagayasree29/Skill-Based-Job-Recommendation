import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "jobs.csv"
MODEL_PATH = BASE_DIR / "rf_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
DF_PATH = BASE_DIR / "df.pkl"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Handle missing values
    df["Job_Title"] = df["Job_Title"].fillna("").astype(str)
    df["Skills"] = df["Skills"].fillna("").astype(str)
    df["Job_Description"] = df["Job_Description"].fillna("").astype(str)
    df["Category"] = df["Category"].fillna("").astype(str)

    # Basic text cleaning and normalization
    for col in ["Job_Title", "Skills", "Job_Description", "Category"]:
        df[col] = (
            df[col]
            .str.lower()
            .str.replace(r"[^a-z0-9,+./ ]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # Combine relevant text fields
    df["combined_text"] = (
        df["Job_Title"].fillna("")
        + " "
        + df["Skills"].fillna("")
        + " "
        + df["Job_Description"].fillna("")
    ).str.strip()

    return df


def train_and_evaluate(df: pd.DataFrame):
    X = df["combined_text"].values
    y = df["Category"].values

    # For very small demo datasets some classes may have only one sample.
    # In that case, stratified splitting fails, so we fall back to a simple split.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=None
        )

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=200, n_jobs=-1, multi_class="auto"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Linear SVM": LinearSVC(random_state=42),
    }

    results = {}
    best_model_name = None
    best_f1 = -1.0
    best_model = None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=np.unique(y))

        print(f"{name} Accuracy: {acc:.4f}")
        print(f"{name} Precision (weighted): {precision:.4f}")
        print(f"{name} Recall (weighted): {recall:.4f}")
        print(f"{name} F1-score (weighted): {f1:.4f}")
        print("Confusion Matrix (rows=true, cols=pred):")
        print(pd.DataFrame(cm, index=np.unique(y), columns=np.unique(y)))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        results[name] = {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    print("\nModel comparison (weighted F1):")
    for name, metrics in results.items():
        print(f"- {name}: F1 = {metrics['f1']:.4f}")

    print(f"\nBest model: {best_model_name} (F1={best_f1:.4f})")
    return best_model, vectorizer, df, results


def save_artifacts(model, vectorizer, df: pd.DataFrame):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(DF_PATH, "wb") as f:
        pickle.dump(df, f)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")
    print(f"Saved dataframe to {DF_PATH}")


def main():
    print("Loading data...")
    df = load_data()

    print("Preprocessing data...")
    df_processed = preprocess_data(df)

    print("Training and evaluating models...")
    best_model, vectorizer, df_processed, results = train_and_evaluate(df_processed)

    print("Saving artifacts...")
    save_artifacts(best_model, vectorizer, df_processed)


if __name__ == "__main__":
    main()

