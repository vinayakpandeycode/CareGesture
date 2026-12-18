import cv2
import mediapipe as mp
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

    assert any("Camera unavailable" in item.value for item in app.warning)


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
