from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline


DATA_PATH = Path(__file__).resolve().parent / "dataset_ironia_sarcasmo.xlsx"

# Lista corta de stopwords en espanol para limpiar ruido comun
SPANISH_STOPWORDS = {
    "de",
    "la",
    "que",
    "el",
    "en",
    "y",
    "a",
    "los",
    "del",
    "se",
    "las",
    "por",
    "un",
    "para",
    "con",
    "no",
    "una",
    "su",
    "al",
    "lo",
    "como",
    "mas",
    "pero",
    "sus",
    "le",
    "ya",
    "o",
    "este",
    "si",
    "porque",
    "muy",
    "tambien",
    "me",
    "hasta",
    "hay",
    "donde",
    "han",
    "quien",
    "son",
}


@dataclass
class TrainingResult:
    pipeline: Pipeline
    report: str
    incorrect: int
    accuracy: float
    sample_errors: List[Dict[str, str]]
    test_size: int
    total_records: int
    class_balance: Dict[int, int]


def load_dataset() -> pd.DataFrame:
    """Read the Excel dataset and keep the columns we need."""
    df = pd.read_excel(DATA_PATH)
    df = df.dropna(subset=["texto", "es_ironico"])
    df["texto"] = df["texto"].astype(str)
    df["es_ironico"] = df["es_ironico"].astype(int)
    return df


def train_model(random_state: int = 42) -> TrainingResult:
    """Train and pick the best among several text pipelines using CV."""
    df = load_dataset()
    X = df["texto"]
    y = df["es_ironico"]

    class_balance = y.value_counts().to_dict()

    def make_word_vectorizer(max_features: int, ngram: Tuple[int, int]):
        return TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=list(SPANISH_STOPWORDS),
            ngram_range=ngram,
            max_features=max_features,
            min_df=1,
            max_df=0.98,
        )

    def make_char_vectorizer():
        # Caracteres ayudan a capturar exageraciones y alargues tipicos del sarcasmo
        return TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=True,
            strip_accents="unicode",
            min_df=1,
            max_df=0.999,
            max_features=12000,
        )

    candidate_pipelines = {
        "word_1_2": Pipeline(
            [
                ("tfidf", make_word_vectorizer(7000, (1, 2))),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        C=1.2,
                    ),
                ),
            ]
        ),
        "word_1_3": Pipeline(
            [
                ("tfidf", make_word_vectorizer(8000, (1, 3))),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1400,
                        class_weight="balanced",
                        C=1.5,
                    ),
                ),
            ]
        ),
        "combo_word_char": Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word", make_word_vectorizer(6000, (1, 2))),
                            ("char", make_char_vectorizer()),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1600,
                        class_weight="balanced",
                        C=1.0,
                    ),
                ),
            ]
        ),
    }

    # Cross-validate to pick the most reliable small-data model.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = {}
    for name, pipe in candidate_pipelines.items():
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        scores[name] = cv_scores.mean()

    best_name = max(scores, key=scores.get)
    pipeline = candidate_pipelines[best_name]

    # Fit once on train split to provide a test report.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float((y_pred == y_test).mean())
    incorrect = int((y_pred != y_test).sum())
    report = classification_report(
        y_test, y_pred, target_names=["no_ironico", "ironico"], digits=3
    )

    sample_errors: List[Dict[str, str]] = []
    for text, real, pred in zip(X_test, y_test, y_pred):
        if real != pred and len(sample_errors) < 6:
            sample_errors.append(
                {
                    "texto": text,
                    "etiqueta_real": int(real),
                    "prediccion": int(pred),
                }
            )

    # Retrain on full data to serve predictions with mas ejemplos vistos
    pipeline.fit(X, y)

    return TrainingResult(
        pipeline=pipeline,
        report=f"Mejor config: {best_name} (cv acc {scores[best_name]:.3f})\n{report}",
        incorrect=incorrect,
        accuracy=accuracy,
        sample_errors=sample_errors,
        test_size=len(y_test),
        total_records=len(df),
        class_balance=class_balance,
    )


def predict_text(pipeline: Pipeline, text: str) -> Dict[str, float]:
    """Return label and probability for a single message."""
    if not text or not text.strip():
        raise ValueError("El texto no puede estar vacio.")

    proba = pipeline.predict_proba([text])[0]
    # index 1 corresponds to class '1' (ironic)
    return {
        "es_ironico": int(proba[1] >= 0.5),
        "prob_no_ironico": float(proba[0]),
        "prob_ironico": float(proba[1]),
    }
