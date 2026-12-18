import numpy as np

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
