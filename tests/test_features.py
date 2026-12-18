import numpy as np

from src.features import normalize_landmarks


class Point:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


def test_normalizes_21_landmarks():
    points = [Point(i / 20, i / 30, i / 40) for i in range(21)]
    result = normalize_landmarks(points)
    assert result is not None
    assert result.shape == (63,)
    assert np.isfinite(result).all()


def test_rejects_wrong_landmark_count():
    points = [Point(0, 0, 0) for _ in range(20)]
    assert normalize_landmarks(points) is None
