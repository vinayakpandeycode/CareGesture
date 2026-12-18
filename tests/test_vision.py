import builtins
import importlib

import numpy as np

import src.vision as vision
from src.vision import camera_frame_to_rgb


def test_converts_valid_camera_frames_and_rejects_invalid_frames():
    bgr_frame = np.zeros((8, 12, 3), dtype=np.uint8)
    bgr_frame[0, 0] = [10, 20, 30]
    rgb_frame = camera_frame_to_rgb(bgr_frame)
    assert rgb_frame is not None
    assert rgb_frame.shape == (8, 12, 3)
    assert rgb_frame[0, 0].tolist() == [30, 20, 10]

    assert camera_frame_to_rgb(None) is None
    assert camera_frame_to_rgb(np.zeros((0, 0, 3), dtype=np.uint8)) is None
    assert camera_frame_to_rgb(np.zeros((4, 4, 2), dtype=np.uint8)) is None


def test_rejects_frames_when_opencv_is_unavailable(monkeypatch):
    monkeypatch.setattr(vision, "cv2", None)
    assert camera_frame_to_rgb(np.zeros((4, 4, 3), dtype=np.uint8)) is None


def test_module_import_survives_opencv_shared_library_error(monkeypatch):
    original_import = builtins.__import__

    def fail_opencv_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("libGL.so.1 is unavailable")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as import_patch:
        import_patch.setattr(builtins, "__import__", fail_opencv_import)
        importlib.reload(vision)
        assert callable(vision.camera_frame_to_rgb)
        assert "libGL.so.1" in vision.CV2_IMPORT_ERROR
        assert vision.camera_frame_to_rgb(np.zeros((2, 2, 3), dtype=np.uint8)) is None

    importlib.reload(vision)
