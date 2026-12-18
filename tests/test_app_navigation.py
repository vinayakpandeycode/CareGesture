import logging

import cv2
import mediapipe as mp
import numpy as np
from streamlit.testing.v1 import AppTest


APP_PATH = "src/app.py"
PAGES = (
    "Dashboard",
    "Patient Monitor",
    "Live Gesture Recognition",
    "Dataset Collection",
    "Model Training",
    "Request History",
    "Settings",
    "About CareGesture",
)


def test_every_navigation_page_renders_without_exceptions():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not app.exception

    for page in PAGES[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[item.message for item in app.exception]}"
        if page == "Live Gesture Recognition":
            assert any(
                "Training Required" in item.value for item in app.warning
            )

    app.sidebar.radio[0].set_value("Patient Monitor").run()
    assert any("Training Required" in item.value for item in app.warning)
    app.button(key="monitor-training-link").click().run()
    assert app.sidebar.radio[0].value == "Model Training"


def test_camera_open_failure_shows_actionable_message(monkeypatch):
    class ClosedCamera:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: ClosedCamera())
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()

    assert any(
        "automatic: isOpened() returned false" in item.value
        and "DirectShow: isOpened() returned false" in item.value
        for item in app.warning
    )


def test_stale_camera_is_released_before_opening_a_new_backend(monkeypatch):
    events = []

    class StaleCamera:
        def isOpened(self):
            return False

        def release(self):
            events.append("release-stale")

    class OldDetector:
        def close(self):
            events.append("close-old-detector")

    class OpenCamera:
        def isOpened(self):
            return True

        def getBackendName(self):
            return "MOCK"

        def read(self):
            return False, None

        def release(self):
            events.append("release-new")

    class HandDetector:
        def close(self):
            pass

    def create_camera(*args):
        events.append(("open-new", args))
        return OpenCamera()

    monkeypatch.setattr(cv2, "VideoCapture", create_camera)
    monkeypatch.setattr(mp.solutions.hands, "Hands", lambda **kwargs: HandDetector())

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.session_state["camera_capture"] = StaleCamera()
    app.session_state["hand_detector"] = OldDetector()
    app.session_state["camera_backend"] = "OLD"
    app.button(key="start-patient_monitor").click().run()

    assert events.index("release-stale") < events.index(("open-new", (0,)))
    assert events.index("close-old-detector") < events.index(("open-new", (0,)))
    assert app.session_state["camera_running"] is True
    assert app.session_state["camera_backend"] == "MOCK"


def test_automatic_backend_falls_back_and_logs_frame_read_failure(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="caregesture")

    class Camera:
        def __init__(self, opened):
            self.opened = opened
            self.released = False

        def isOpened(self):
            return self.opened

        def read(self):
            return False, None

        def release(self):
            self.released = True

        def getBackendName(self):
            return "MOCK"

    cameras = [Camera(False), Camera(True)]
    backend_arguments = []

    def create_camera(index, *args):
        backend_arguments.append(args)
        return cameras[len(backend_arguments) - 1]

    class HandDetector:
        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", create_camera)
    monkeypatch.setattr(mp.solutions.hands, "Hands", lambda **kwargs: HandDetector())

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()

    assert backend_arguments == [(), (cv2.CAP_DSHOW,)]
    assert cameras[0].released is True
    assert cameras[1].released is False
    assert any("Camera backend=automatic isOpened()=False" in record.message for record in caplog.records)
    assert any("Camera backend=DirectShow isOpened()=True" in record.message for record in caplog.records)
    assert any("Camera frame read success=False" in record.message for record in caplog.records)


def test_successful_frame_read_is_logged_once(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="caregesture")

    class OpenCamera:
        def isOpened(self):
            return True

        def getBackendName(self):
            return "MOCK"

        def read(self):
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self):
            pass

    class HandDetector:
        def process(self, frame):
            return type("HandResult", (), {"multi_hand_landmarks": None})()

        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: OpenCamera())
    monkeypatch.setattr(mp.solutions.hands, "Hands", lambda **kwargs: HandDetector())

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()

    success_logs = [
        record.message
        for record in caplog.records
        if "Camera frame read success=True" in record.message
    ]
    assert len(success_logs) == 1
    assert "shape=(8, 8, 3)" in success_logs[0]


def test_mediapipe_initialization_failure_releases_capture_and_shows_reason(monkeypatch):
    class OpenCamera:
        def __init__(self):
            self.released = False

        def isOpened(self):
            return True

        def getBackendName(self):
            return "MOCK"

        def release(self):
            self.released = True

    capture = OpenCamera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)

    def fail_hand_init(**kwargs):
        raise RuntimeError("hand graph initialization failed")

    monkeypatch.setattr(mp.solutions.hands, "Hands", fail_hand_init)

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()

    assert capture.released is True
    assert app.session_state["camera_capture"] is None
    assert app.session_state["camera_running"] is False
    assert any(
        "hand graph initialization failed" in item.value for item in app.warning
    )


def test_camera_start_stop_restart_and_navigation_cleanup(monkeypatch):
    class OpenCamera:
        def __init__(self):
            self.opened = True
            self.released = False

        def isOpened(self):
            return self.opened

        def read(self):
            return False, None

        def release(self):
            self.released = True
            self.opened = False

    class HandDetector:
        def close(self):
            pass

    captures = []

    def create_camera(*args):
        capture = OpenCamera()
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", create_camera)
    monkeypatch.setattr(mp.solutions.hands, "Hands", lambda **kwargs: HandDetector())

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()
    assert app.session_state["camera_running"] is True
    assert len(captures) == 1

    app.session_state["camera_active_patient_monitor"] = False
    app.run()
    app.button(key="start-patient_monitor").click().run()
    assert len(captures) == 1
    assert app.session_state["camera_running"] is True

    app.button(key="stop-patient_monitor").click().run()
    assert captures[0].released is True
    assert app.session_state["camera_capture"] is None
    assert app.session_state["camera_running"] is False

    app.button(key="start-patient_monitor").click().run()
    assert len(captures) == 2
    app.sidebar.radio[0].set_value("Dashboard").run()
    assert captures[1].released is True
    assert app.session_state["camera_capture"] is None
    assert app.session_state["camera_running"] is False


def test_camera_fragment_recovers_from_missing_capture():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.session_state["camera_active_patient_monitor"] = True
    app.session_state["camera_running"] = True
    app.run()

    assert not app.exception
    assert app.session_state["camera_capture"] is None
    assert app.session_state["camera_running"] is False
    assert any(
        "Camera is not running" in item.value for item in app.info
    )


def test_closed_camera_is_released_and_can_be_restarted(monkeypatch):
    class OpenCamera:
        def __init__(self):
            self.opened = True
            self.released = False

        def isOpened(self):
            return self.opened

        def read(self):
            return False, None

        def release(self):
            self.released = True
            self.opened = False

    class HandDetector:
        def close(self):
            pass

    captures = []

    def create_camera(*args):
        capture = OpenCamera()
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", create_camera)
    monkeypatch.setattr(mp.solutions.hands, "Hands", lambda **kwargs: HandDetector())

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.sidebar.radio[0].set_value("Patient Monitor").run()
    app.button(key="start-patient_monitor").click().run()
    captures[0].opened = False
    app.run()

    assert not app.exception
    assert captures[0].released is True
    assert app.session_state["camera_capture"] is None
    assert app.session_state["camera_running"] is False
    assert any("Please restart the camera" in item.value for item in app.warning)

    app.button(key="start-patient_monitor").click().run()
    assert len(captures) == 2
    assert app.session_state["camera_running"] is True
