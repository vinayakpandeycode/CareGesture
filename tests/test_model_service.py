import pickle

import pytest

from src.model_service import ModelLoadError, find_latest_model, load_model_file


def test_missing_model_is_reported_without_creating_an_artifact(tmp_path):
    models_dir = tmp_path / "models"
    assert find_latest_model(models_dir) is None
    assert not models_dir.exists()


def test_invalid_serialization_reports_path_and_reason(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    bad_model = models_dir / "caregesture.pkl"
    bad_model.write_bytes(b"not a pickle")

    with pytest.raises(ModelLoadError, match="Could not load caregesture.pkl"):
        load_model_file(bad_model, models_dir)


def test_model_path_must_stay_inside_models_directory(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    outside_model = tmp_path / "caregesture.pkl"
    with outside_model.open("wb") as file:
        pickle.dump({}, file)

    with pytest.raises(ModelLoadError, match="in the models folder"):
        load_model_file(outside_model, models_dir)
