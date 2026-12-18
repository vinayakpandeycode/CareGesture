from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def camera_frame_to_rgb(frame: Any) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    try:
        if frame.ndim == 2:
            converted = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.ndim == 3 and frame.shape[2] == 3:
            converted = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            converted = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        else:
            return None
    except cv2.error:
        return None
    return np.ascontiguousarray(converted)
