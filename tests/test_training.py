import pickle

import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS, GESTURES
from src.model_service import load_model_file
from src.train import train, validate_dataset


def make_dataset():
    rows = []
    rng = np.random.default_rng(42)
    for participant in range(4):
        for gesture_index, gesture in enumerate(GESTURES):
            for _ in range(3):
                features = rng.normal(gesture_index * 3, 0.1, size=63)
                rows.append(
                    {
                        "participant_id": f"participant-{participant}",
                        "session_id": f"session-{participant}",
                        "gesture": gesture,
                        **dict(zip(FEATURE_COLUMNS, features)),
                    }
                )
    return pd.DataFrame(rows)


def test_dataset_validation_rejects_missing_groups_and_bad_features():
    frame = make_dataset()
    frame["participant_id"] = "only-participant"
    frame.loc[:, "session_id"] = "only-session"
    errors = validate_dataset(frame)
    assert any("two distinct participant/session groups" in error for error in errors)
    assert any("at least two groups" in error for error in errors)

    frame = make_dataset()
    frame.loc[0, "f0"] = np.nan
    assert any("missing or non-numeric" in error for error in validate_dataset(frame))

    frame = make_dataset()
    frame = frame[frame["gesture"] != "neutral"]
    assert any("Missing required gesture classes" in error for error in validate_dataset(frame))


def test_training_compares_models_and_never_overwrites_artifacts(tmp_path):
    data_path = tmp_path / "samples.csv"
    model_path = tmp_path / "models" / "caregesture.pkl"
    report_path = tmp_path / "models" / "evaluation.json"
    model_path.parent.mkdir()
    model_path.write_bytes(b"keep existing model")
    report_path.write_text("keep existing report", encoding="utf-8")
    make_dataset().to_csv(data_path, index=False)

    result = train(str(data_path), str(model_path), str(report_path))

    assert set(result["comparison"]) == {"knn", "svm", "random_forest"}
    assert model_path.read_bytes() == b"keep existing model"
    assert report_path.read_text(encoding="utf-8") == "keep existing report"
    assert pd.notna(result["selected_model"])
    saved_model_path = tmp_path / result["model_path"]
    assert saved_model_path.is_file()
    assert (tmp_path / result["report_path"]).is_file()
    with saved_model_path.open("rb") as model_file:
        saved_model = pickle.load(model_file)["model"]
    probabilities = saved_model.predict_proba(
        make_dataset()[list(FEATURE_COLUMNS)].iloc[:1].to_numpy(dtype=np.float32)
    )
    assert probabilities.shape == (1, len(GESTURES))
    bundle = load_model_file(saved_model_path, model_path.parent)
    assert set(bundle.labels) == set(GESTURES)
    verified = bundle.estimator.predict_proba(
        make_dataset()[list(FEATURE_COLUMNS)].iloc[:1].to_numpy(dtype=np.float32)
    )
    assert verified.shape == (1, len(GESTURES))


def test_training_rejects_insufficient_grouped_data(tmp_path):
    frame = make_dataset()
    frame["participant_id"] = "only-participant"
    frame["session_id"] = "one-session"
    path = tmp_path / "samples.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="two distinct participant/session groups"):
        train(str(path), str(tmp_path / "model.pkl"), str(tmp_path / "report.json"))
