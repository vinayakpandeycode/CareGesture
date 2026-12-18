from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, GESTURES


class ModelLoadError(ValueError):
    """A model artifact is missing, invalid, or incompatible with live features."""


@dataclass(frozen=True)
class ModelBundle:
    estimator: Any
    labels: tuple[str, ...]
    feature_columns: tuple[str, ...]
    path: Path


@dataclass(frozen=True)
class ModelLoadResult:
    bundle: ModelBundle | None
    error: str | None = None


def find_latest_model(model_dir: str | Path) -> Path | None:
    directory = Path(model_dir).resolve()
    if not directory.is_dir():
        return None

    candidates = [
        path
        for pattern in ("caregesture*.pkl", "caregesture*.joblib")
        for path in directory.glob(pattern)
        if path.is_file() and path.resolve().parent == directory
    ]
    if not candidates:
        return None
    try:
        return max(candidates, key=lambda path: path.stat().st_mtime_ns)
    except OSError as error:
        raise ModelLoadError(f"Unable to inspect model files in {directory}: {error}") from error


def _validate_pipeline(estimator: Any) -> None:
    input_size = getattr(estimator, "n_features_in_", None)
    if input_size != len(FEATURE_COLUMNS):
        raise ModelLoadError(
            f"Model expects {input_size!r} features; live landmarks provide "
            f"{len(FEATURE_COLUMNS)}."
        )
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ModelLoadError("Model must support predict_proba for confidence filtering.")
    if not hasattr(estimator, "classes_"):
        raise ModelLoadError("Model is not fitted; classes_ is missing.")

    pipelines = []
    if isinstance(estimator, Pipeline):
        pipelines.append(estimator)
    calibrated = getattr(estimator, "calibrated_classifiers_", ())
    for fitted_classifier in calibrated:
        fitted_estimator = getattr(fitted_classifier, "estimator", None)
        if isinstance(fitted_estimator, Pipeline):
            pipelines.append(fitted_estimator)

    for pipeline in pipelines:
        if getattr(pipeline, "n_features_in_", None) != len(FEATURE_COLUMNS):
            raise ModelLoadError("Preprocessing pipeline has an incompatible input size.")
        for step in pipeline.named_steps.values():
            if isinstance(step, StandardScaler):
                mean = getattr(step, "mean_", None)
                scale = getattr(step, "scale_", None)
                if (
                    mean is None
                    or scale is None
                    or np.shape(mean) != (len(FEATURE_COLUMNS),)
                    or np.shape(scale) != (len(FEATURE_COLUMNS),)
                ):
                    raise ModelLoadError(
                        "The model's StandardScaler is missing fitted 63-feature "
                        "preprocessing values."
                    )


def load_model_file(
    model_path: str | Path,
    model_dir: str | Path,
) -> ModelBundle:
    directory = Path(model_dir).resolve()
    path = Path(model_path).resolve()
    if path.parent != directory:
        raise ModelLoadError("Model path must be a CareGesture artifact in the models folder.")
    if path.suffix.lower() not in {".pkl", ".joblib"}:
        raise ModelLoadError("Unsupported model file. Use a .pkl or .joblib artifact.")
    if not path.is_file():
        raise ModelLoadError(f"Model file does not exist: {path}")

    try:
        if path.suffix.lower() == ".joblib":
            artifact = joblib.load(path)
        else:
            with path.open("rb") as model_file:
                artifact = pickle.load(model_file)
    except (
        OSError,
        EOFError,
        pickle.PickleError,
        ImportError,
        AttributeError,
        ValueError,
        TypeError,
    ) as error:
        raise ModelLoadError(f"Could not load {path.name}: {error}") from error

    if not isinstance(artifact, dict):
        raise ModelLoadError("Model artifact must be a dictionary created by CareGesture training.")
    estimator = artifact.get("model")
    feature_columns = tuple(artifact.get("feature_columns", ()))
    labels = tuple(str(label) for label in artifact.get("gesture_labels", ()))
    if feature_columns != FEATURE_COLUMNS:
        raise ModelLoadError(
            "Model feature schema does not match the live 63-landmark feature order."
        )
    if set(labels) != set(GESTURES):
        missing = sorted(set(GESTURES) - set(labels))
        unknown = sorted(set(labels) - set(GESTURES))
        details = []
        if missing:
            details.append(f"missing classes: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown classes: {', '.join(unknown)}")
        raise ModelLoadError("Model gesture labels are incompatible (" + "; ".join(details) + ").")

    _validate_pipeline(estimator)
    model_labels = tuple(str(label) for label in estimator.classes_)
    if set(model_labels) != set(GESTURES):
        raise ModelLoadError("Fitted model classes do not match all six gesture labels.")
    return ModelBundle(estimator, model_labels, feature_columns, path)
