"""Import and evaluate the public vehicle-claims fraud benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


LABEL_COLUMN = "FraudFound"
POLICY_COLUMN = "PolicyNumber"
REPRESENTATIVE_COLUMN = "RepNumber"


def read_carclaims(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the Kaggle carclaims CSV and normalize its Yes/No target to 1/0."""
    claims = pd.read_csv(path, dtype={POLICY_COLUMN: "string", REPRESENTATIVE_COLUMN: "string"})
    required = {LABEL_COLUMN, POLICY_COLUMN, REPRESENTATIVE_COLUMN}
    missing = required.difference(claims.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    if claims.empty:
        raise ValueError("CSV contains no claim records.")

    labels = claims[LABEL_COLUMN].astype("string").str.strip().str.lower()
    label_map = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
    }
    normalized = labels.map(label_map)
    if normalized.isna().any():
        unexpected = sorted(labels[normalized.isna()].dropna().unique().tolist())
        raise ValueError(f"Unsupported {LABEL_COLUMN} values: {unexpected}")
    if claims[POLICY_COLUMN].isna().any() or claims[REPRESENTATIVE_COLUMN].isna().any():
        raise ValueError(f"{POLICY_COLUMN} and {REPRESENTATIVE_COLUMN} must not be empty.")
    if claims[POLICY_COLUMN].duplicated().any():
        raise ValueError(f"{POLICY_COLUMN} must uniquely identify claim records.")

    return claims, normalized.astype("int8").rename("is_fraud")


def evaluate_carclaims(
    claims: pd.DataFrame, labels: pd.Series, seed: int = 42
) -> tuple[pd.DataFrame, dict]:
    """Train and evaluate a categorical/numeric baseline without using policy IDs."""
    if labels.nunique() != 2 or labels.value_counts().min() < 2:
        raise ValueError("At least two examples of each fraud class are required.")

    features = claims.drop(columns=[LABEL_COLUMN, POLICY_COLUMN])
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in features.columns if column not in numeric_columns]
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_columns),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    train_indices, test_indices = train_test_split(
        claims.index,
        test_size=0.25,
        random_state=seed,
        stratify=labels,
    )
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(features.loc[train_indices], labels.loc[train_indices])
    probabilities = model.predict_proba(features.loc[test_indices])[:, 1]
    predicted = (probabilities >= 0.5).astype("int8")
    actual = labels.loc[test_indices]

    predictions = pd.DataFrame(
        {
            "claim_id": claims.loc[test_indices, POLICY_COLUMN].astype(str).to_numpy(),
            "is_fraud": actual.to_numpy(),
            "fraud_probability": probabilities,
            "predicted_fraud": predicted,
        }
    ).sort_values("fraud_probability", ascending=False)
    metrics = {
        "dataset": "carclaims public vehicle insurance benchmark",
        "records": int(len(claims)),
        "fraud_labels": int(labels.sum()),
        "fraud_prevalence": float(labels.mean()),
        "excluded_identifier": POLICY_COLUMN,
        "test_records": int(len(test_indices)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "average_precision": float(average_precision_score(actual, probabilities)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["not_fraud", "fraud"],
            output_dict=True,
            zero_division=0,
        ),
        "note": (
            "Metrics are from a random stratified holdout of this public benchmark. "
            "They do not establish production performance or verified real-world labels."
        ),
    }
    return predictions, metrics


def representative_summary(claims: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Summarize labeled outcomes by the dataset's representative identifier."""
    summary = pd.DataFrame(
        {
            "representative_id": claims[REPRESENTATIVE_COLUMN].astype(str),
            "is_fraud": labels.to_numpy(),
        }
    ).groupby("representative_id", as_index=False).agg(
        claims=("is_fraud", "size"),
        fraudulent_claims=("is_fraud", "sum"),
    )
    summary["fraud_rate"] = summary["fraudulent_claims"] / summary["claims"]
    return summary.sort_values(
        ["fraudulent_claims", "fraud_rate", "claims"],
        ascending=False,
    )


def run_benchmark(csv_path: Path, output_dir: Path, seed: int) -> dict:
    """Evaluate the supplied benchmark CSV and persist its report artifacts."""
    claims, labels = read_carclaims(csv_path)
    predictions, metrics = evaluate_carclaims(claims, labels, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    representative_summary(claims, labels).to_csv(
        output_dir / "representatives.csv", index=False
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
