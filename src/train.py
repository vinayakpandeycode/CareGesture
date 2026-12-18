from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import FEATURE_COLUMNS, GESTURES

METADATA_COLUMNS = ["participant_id", "session_id", "gesture"]


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    errors = []
    missing = [column for column in METADATA_COLUMNS if column not in frame.columns]
    missing.extend(column for column in FEATURE_COLUMNS if column not in frame.columns)
    if missing:
        return [f"Missing required columns: {', '.join(missing)}"]
    if frame.empty:
        return ["Dataset has no collected samples."]

    labels = frame["gesture"].astype(str)
    unknown = sorted(set(labels) - set(GESTURES))
    if unknown:
        errors.append(f"Unknown gesture labels: {', '.join(unknown)}")
    missing_labels = sorted(set(GESTURES) - set(labels))
    if missing_labels:
        errors.append(
            "Missing required gesture classes: " + ", ".join(missing_labels)
        )
    if labels.nunique() < 2:
        errors.append("At least two gesture classes are required for training.")

    participants = frame["participant_id"].fillna("").astype(str).str.strip()
    sessions = frame["session_id"].fillna("").astype(str).str.strip()
    if (participants == "").any() or (sessions == "").any():
        errors.append("Participant and session IDs must be present on every row.")
    groups = participants + "::" + sessions
    if groups.nunique() < 2:
        errors.append("At least two distinct participant/session groups are required.")
    for label in labels.unique():
        label_groups = groups[labels == label].nunique()
        if label_groups < 2:
            errors.append(
                f"Gesture '{label}' must have samples in at least two groups "
                "for held-out evaluation."
            )

    features = frame[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        errors.append("Feature columns contain missing or non-numeric values.")
    elif not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        errors.append("Feature columns contain infinite values.")
    return errors


def _unique_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    candidate = path.with_name(f"{path.stem}-{timestamp}{path.suffix}")
    while candidate.exists():
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        candidate = path.with_name(f"{path.stem}-{timestamp}{path.suffix}")
    return candidate


def _split_with_all_labels(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    expected_labels = set(labels)
    for seed in range(50):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=seed,
        )
        train_indices, test_indices = next(
            splitter.split(features, labels, groups=groups)
        )
        train_counts = pd.Series(labels[train_indices]).value_counts()
        if (
            set(labels[train_indices]) == expected_labels
            and set(labels[test_indices]) == expected_labels
            and all(train_counts.get(label, 0) >= 2 for label in expected_labels)
        ):
            return train_indices, test_indices
    raise ValueError(
        "Could not create a participant/session split containing every gesture "
        "in both training and evaluation. Collect more varied samples across groups."
    )


def train(data_csv: str, model_path: str, report_path: str) -> dict[str, Any]:
    frame = pd.read_csv(data_csv)
    errors = validate_dataset(frame)
    if errors:
        raise ValueError("Dataset is not ready:\n- " + "\n- ".join(errors))

    features = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    labels = frame["gesture"].astype(str).to_numpy()
    groups = (
        frame["participant_id"].astype(str)
        + "::"
        + frame["session_id"].astype(str)
    ).to_numpy()
    train_indices, test_indices = _split_with_all_labels(features, labels, groups)

    models = {
        "knn": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=min(5, len(train_indices))),
        ),
        "svm": CalibratedClassifierCV(
            make_pipeline(StandardScaler(), SVC(C=2.0)),
            method="sigmoid",
            cv=2,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
        ),
    }

    results: dict[str, Any] = {}
    trained_models = {}
    evaluation_labels = sorted(set(labels))
    for name, model in models.items():
        model.fit(features[train_indices], labels[train_indices])
        predictions = model.predict(features[test_indices])
        precision, recall, f1, support = precision_recall_fscore_support(
            labels[test_indices],
            predictions,
            labels=evaluation_labels,
            zero_division=0,
        )
        trained_models[name] = model
        results[name] = {
            "accuracy": float(
                accuracy_score(labels[test_indices], predictions)
            ),
            "precision": dict(zip(evaluation_labels, precision.tolist())),
            "recall": dict(zip(evaluation_labels, recall.tolist())),
            "f1": dict(zip(evaluation_labels, f1.tolist())),
            "support": dict(zip(evaluation_labels, support.tolist())),
            "confusion_matrix": confusion_matrix(
                labels[test_indices],
                predictions,
                labels=evaluation_labels,
            ).tolist(),
            "labels": evaluation_labels,
            "classification_report": classification_report(
                labels[test_indices],
                predictions,
                labels=evaluation_labels,
                zero_division=0,
            ),
        }

    best_name = max(results, key=lambda name: results[name]["accuracy"])
    saved_model = clone(trained_models[best_name])
    saved_model.fit(features, labels)
    model_file = _unique_output_path(Path(model_path))
    report_file = _unique_output_path(Path(report_path))
    model_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with model_file.open("xb") as output:
        pickle.dump(
            {
                "model": saved_model,
                "feature_columns": FEATURE_COLUMNS,
                "gesture_labels": evaluation_labels,
            },
            output,
        )
    with report_file.open("x", encoding="utf-8") as output:
        json.dump(
            {"comparison": results, "selected_model": best_name},
            output,
            indent=2,
        )
    return {
        "comparison": results,
        "selected_model": best_name,
        "model_path": str(model_file),
        "report_path": str(report_file),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CareGesture classifiers")
    parser.add_argument("--data", default="data/gesture_samples.csv")
    parser.add_argument("--model", default="models/caregesture.pkl")
    parser.add_argument("--report", default="models/evaluation.json")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.model, args.report), indent=2))
