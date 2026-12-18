from __future__ import annotations

import numpy as np


GESTURES = ("assistance", "water", "food", "comfort", "discomfort", "neutral")
LANDMARK_FEATURE_COUNT = 63
FEATURE_COLUMNS = tuple(f"f{index}" for index in range(LANDMARK_FEATURE_COUNT))


def normalize_landmarks(landmarks: object) -> np.ndarray | None:
    """Convert 21 hand landmarks into 63 translation/scale-normalized values."""
    points = np.asarray(
        [[landmark.x, landmark.y, landmark.z] for landmark in landmarks],
        dtype=np.float32,
    )
    if points.shape != (21, 3):
        return None

    wrist = points[0].copy()
    centered = points - wrist
    scale = np.linalg.norm(centered[9])
    if not np.isfinite(scale) or scale < 1e-6:
        return None

    return (centered / scale).reshape(-1)
