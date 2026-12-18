from __future__ import annotations

import math
import time

from src.features import GESTURES


class StableGestureGate:
    def __init__(
        self,
        confidence_threshold: float = 0.65,
        stable_frames: int = 8,
        duplicate_window_seconds: float = 5.0,
    ) -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        if stable_frames < 1:
            raise ValueError("Stable frame count must be at least one.")
        self.confidence_threshold = confidence_threshold
        self.stable_frames = stable_frames
        self.duplicate_window_seconds = duplicate_window_seconds
        self.candidate: str | None = None
        self.candidate_count = 0
        self.armed = True
        self.last_emitted: dict[str, float] = {}

    def update(
        self,
        gesture: str | None,
        confidence: float | None,
        now: float | None = None,
    ) -> str | None:
        if now is None:
            now = time.monotonic()
        valid = (
            gesture in GESTURES
            and gesture != "neutral"
            and confidence is not None
            and math.isfinite(confidence)
            and confidence >= self.confidence_threshold
        )
        if not valid:
            self.candidate = None
            self.candidate_count = 0
            self.armed = True
            return None

        if not self.armed:
            return None
        if self.candidate == gesture:
            self.candidate_count += 1
        else:
            self.candidate = gesture
            self.candidate_count = 1
        if self.candidate_count < self.stable_frames:
            return None

        self.candidate_count = 0
        self.armed = False
        previous = self.last_emitted.get(gesture, float("-inf"))
        if now - previous < self.duplicate_window_seconds:
            return None
        self.last_emitted[gesture] = now
        return gesture
