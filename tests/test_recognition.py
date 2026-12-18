from src.recognition import StableGestureGate


def test_neutral_low_confidence_and_unknown_never_emit():
    gate = StableGestureGate(stable_frames=2)
    assert gate.update("neutral", 1.0, now=0) is None
    assert gate.update("water", 0.64, now=1) is None
    assert gate.update("unknown", 1.0, now=2) is None


def test_requires_stability_and_suppresses_duplicate_until_cooldown():
    gate = StableGestureGate(stable_frames=2, duplicate_window_seconds=5)
    assert gate.update("water", 0.9, now=0) is None
    assert gate.update("water", 0.9, now=1) == "water"
    assert gate.update("water", 0.9, now=2) is None

    gate.update("neutral", 1.0, now=3)
    assert gate.update("water", 0.9, now=4) is None
    assert gate.update("water", 0.9, now=5) is None

    gate.update("neutral", 1.0, now=6)
    assert gate.update("water", 0.9, now=7) is None
    assert gate.update("water", 0.9, now=8) == "water"
