from __future__ import annotations

import logging
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLUMNS, GESTURES, normalize_landmarks
from src.model_service import (
    ModelBundle,
    ModelLoadError,
    ModelLoadResult,
    find_latest_model,
    load_model_file,
)
from src.recognition import StableGestureGate
from src.storage import (
    acknowledge_request,
    add_request,
    delete_request,
    get_daily_activity,
    get_dashboard_stats,
    get_gesture_distribution,
    get_mappings,
    get_status_distribution,
    init_db,
    list_requests,
    save_mappings,
)
from src.vision import camera_frame_to_rgb

LOGGER = logging.getLogger("caregesture")
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "gesture_samples.csv"
DB_PATH = ROOT / "caregesture.db"
PAGE_NAMES = (
    "Dashboard",
    "Patient Monitor",
    "Live Gesture Recognition",
    "Dataset Collection",
    "Model Training",
    "Request History",
    "Settings",
    "About CareGesture",
)

try:
    import cv2
except ImportError as import_error:
    cv2 = None
    CAMERA_IMPORT_ERROR = str(import_error)
else:
    CAMERA_IMPORT_ERROR = ""

try:
    import mediapipe as mp
except ImportError as import_error:
    mp = None
    MEDIAPIPE_IMPORT_ERROR = str(import_error)
else:
    MEDIAPIPE_IMPORT_ERROR = ""


@st.cache_resource(show_spinner=False)
def _cached_model_load(
    model_path: str,
    modified_ns: int,
    file_size: int,
) -> ModelLoadResult:
    try:
        bundle = load_model_file(model_path, MODEL_DIR)
    except ModelLoadError as error:
        LOGGER.error("Saved model is unavailable: %s", error)
        return ModelLoadResult(None, str(error))
    return ModelLoadResult(bundle)


def latest_model_path() -> Path | None:
    return find_latest_model(MODEL_DIR)


def current_model_status() -> tuple[Path | None, ModelLoadResult]:
    try:
        path = latest_model_path()
    except ModelLoadError as error:
        LOGGER.error("Model directory cannot be inspected: %s", error)
        return None, ModelLoadResult(None, str(error))
    if path is None:
        return None, ModelLoadResult(None)
    try:
        details = path.stat()
    except OSError as error:
        message = f"Model file could not be inspected: {error}"
        LOGGER.error("%s (%s)", message, path)
        return path, ModelLoadResult(None, message)
    return path, _cached_model_load(
        str(path),
        details.st_mtime_ns,
        details.st_size,
    )


def vision_setup_error() -> str | None:
    if cv2 is None:
        details = f" Details: {CAMERA_IMPORT_ERROR}" if CAMERA_IMPORT_ERROR else ""
        return (
            "OpenCV is unavailable. Activate the project environment and run "
            "`python -m pip install -r requirements.txt`."
            f"{details}"
        )
    if mp is None:
        return (
            "MediaPipe is not installed. Activate the project environment and run "
            "`python -m pip install -r requirements.txt`."
        )
    if not hasattr(mp, "solutions"):
        return (
            "This MediaPipe version does not include the Hands API. Install the "
            "project's pinned version with `python -m pip install "
            "\"mediapipe>=0.10.14,<0.11\"`."
        )
    return None


def _release_capture(capture: Any, backend: str | None = None) -> None:
    if capture is None:
        return
    try:
        capture.release()
    except cv2.error:
        LOGGER.exception(
            "OpenCV failed while releasing camera backend=%s.",
            backend or "unknown",
        )


def close_camera() -> None:
    owner = st.session_state.get("camera_owner")
    backend = st.session_state.get("camera_backend")
    capture = st.session_state.get("camera_capture")
    detector = st.session_state.get("hand_detector")
    st.session_state.camera_running = False
    st.session_state.camera_active = False
    st.session_state.camera_owner = None
    if owner in ("patient_monitor", "live_gesture_recognition"):
        st.session_state[f"camera_active_{owner}"] = False
    elif owner == "dataset":
        st.session_state.collection_active = False

    if capture is not None:
        LOGGER.info("Releasing camera owner=%s backend=%s", owner, backend)
    _release_capture(capture, backend)
    if detector is not None:
        try:
            detector.close()
        except (RuntimeError, ValueError):
            LOGGER.exception("MediaPipe failed while releasing the hand detector.")
    st.session_state.camera_capture = None
    st.session_state.hand_detector = None
    st.session_state.camera_backend = None
    st.session_state.camera_first_frame_logged = False


def start_camera(owner: str) -> str | None:
    error = vision_setup_error()
    if error:
        return error

    existing_capture = st.session_state.get("camera_capture")
    if existing_capture is not None:
        try:
            existing_is_open = existing_capture.isOpened()
        except cv2.error as error:
            LOGGER.exception(
                "Could not inspect existing camera owner=%s backend=%s.",
                st.session_state.get("camera_owner"),
                st.session_state.get("camera_backend"),
            )
            existing_is_open = False
        if existing_is_open:
            if st.session_state.get("camera_owner") == owner:
                st.session_state.camera_running = True
                return None
            return "The camera is already running on another page. Stop it before restarting."
        LOGGER.warning(
            "Existing camera owner=%s backend=%s isOpened()=False; releasing before restart.",
            st.session_state.get("camera_owner"),
            st.session_state.get("camera_backend"),
        )

    close_camera()

    capture = None
    selected_backend = None
    failures = []
    backends = (("automatic", None), ("DirectShow", cv2.CAP_DSHOW))
    for backend_name, backend in backends:
        candidate = None
        try:
            if backend is None:
                candidate = cv2.VideoCapture(0)
            else:
                candidate = cv2.VideoCapture(0, backend)
            opened = bool(candidate is not None and candidate.isOpened())
        except (cv2.error, OSError) as error:
            LOGGER.exception(
                "Camera initialization failed for backend=%s.",
                backend_name,
            )
            failures.append(f"{backend_name}: {error}")
            _release_capture(candidate, backend_name)
            continue

        LOGGER.info("Camera backend=%s isOpened()=%s", backend_name, opened)
        if opened:
            capture = candidate
            selected_backend = backend_name
            try:
                selected_backend = capture.getBackendName()
            except (AttributeError, cv2.error):
                pass
            break

        failures.append(f"{backend_name}: isOpened() returned false")
        _release_capture(candidate, backend_name)

    if capture is None:
        reason = "; ".join(failures) or "No camera backend returned a capture."
        LOGGER.error("Unable to open webcam: %s", reason)
        return (
            f"Could not open the webcam ({reason}). Check camera permissions and "
            "close other apps using the camera."
        )

    try:
        detector = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
    except (AttributeError, ImportError, RuntimeError, OSError, ValueError, cv2.error) as error:
        _release_capture(capture, selected_backend)
        LOGGER.exception(
            "MediaPipe Hands initialization failed for backend=%s.",
            selected_backend,
        )
        return f"Hand tracking could not start: {error}"

    st.session_state.camera_capture = capture
    st.session_state.hand_detector = detector
    st.session_state.camera_active = True
    st.session_state.camera_running = True
    st.session_state.camera_owner = owner
    st.session_state.camera_backend = selected_backend
    st.session_state.camera_first_frame_logged = False
    st.session_state.camera_error = ""
    st.session_state.gesture_gate = StableGestureGate(
        confidence_threshold=st.session_state.confidence_threshold,
        stable_frames=st.session_state.stable_frames,
    )
    st.session_state.last_inference = {
        "gesture": None,
        "confidence": None,
        "hand_detected": False,
        "request_status": "Waiting for a stable gesture",
    }
    st.session_state.camera_empty_reads = 0
    return None


def request_text_for(gesture: str) -> str:
    return st.session_state.gesture_mappings[gesture]


def save_collected_rows(rows: list[list[Any]]) -> int:
    if not rows:
        return 0
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    columns = ["participant_id", "session_id", "gesture", *FEATURE_COLUMNS]
    if DATA_PATH.exists():
        existing_columns = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
        if existing_columns != columns:
            raise ValueError(
                "The existing dataset has a different schema. It was left unchanged."
            )
    pd.DataFrame(rows, columns=columns).to_csv(
        DATA_PATH,
        mode="a",
        header=not DATA_PATH.exists(),
        index=False,
    )
    return len(rows)


def camera_fragment(owner: str) -> None:
    state_key = f"camera_active_{owner}"
    if not st.session_state.get(state_key, False):
        if st.button("Start camera", type="primary", key=f"start-{owner}"):
            error = start_camera(owner)
            if error:
                st.session_state.camera_error = error
                LOGGER.warning("Camera start failed: %s", error)
            else:
                st.session_state[state_key] = True
                st.rerun()
        if st.session_state.get("camera_error"):
            if st.session_state.camera_error.startswith("Camera is not running."):
                st.info(st.session_state.camera_error)
            else:
                st.warning(st.session_state.camera_error)
        _, model_status = current_model_status()
        if model_status.error:
            st.error(f"Model unavailable: {model_status.error}")
        elif model_status.bundle is None:
            st.info("Training Required. Train a model to enable gesture recognition.")
        return

    camera_stream_fragment(owner)


@st.fragment(run_every=0.25)
def camera_stream_fragment(owner: str) -> None:
    state_key = f"camera_active_{owner}"
    if not st.session_state.get(state_key, False):
        return
    capture = st.session_state.get("camera_capture", None)
    if capture is None:
        message = "Camera is not running. Start the camera to begin monitoring."
        close_camera()
        st.session_state[state_key] = False
        st.session_state.camera_error = message
        st.info(message)
        st.rerun()
        return

    _, model_status = current_model_status()
    model_bundle = model_status.bundle
    if st.button("Stop camera", key=f"stop-{owner}"):
        close_camera()
        st.session_state[state_key] = False
        st.rerun()

    try:
        camera_open = capture.isOpened()
    except cv2.error as error:
        LOGGER.exception("Could not inspect the webcam connection.")
        st.session_state.camera_error = f"Camera connection is unavailable: {error}"
        close_camera()
        st.rerun()
        return
    if not camera_open:
        st.session_state.camera_running = False
        st.session_state.camera_error = (
            "Camera connection is unavailable. Please restart the camera."
        )
        close_camera()
        st.warning(st.session_state.camera_error)
        st.rerun()
        return

    detector = st.session_state.get("hand_detector")
    if detector is None:
        st.session_state.camera_error = (
            "Hand tracking is not initialized. Please restart the camera."
        )
        close_camera()
        st.rerun()
        return
    try:
        success, frame = capture.read()
    except cv2.error as error:
        LOGGER.exception("OpenCV failed while reading webcam frames.")
        st.session_state.camera_error = f"Camera read failed: {error}"
        close_camera()
        st.session_state[state_key] = False
        st.rerun()
        return
    if not success:
        if st.session_state.camera_empty_reads == 0:
            LOGGER.warning(
                "Camera frame read success=False owner=%s backend=%s.",
                owner,
                st.session_state.get("camera_backend"),
            )
        st.session_state.camera_empty_reads += 1
        if st.session_state.camera_empty_reads < 10:
            st.caption(
                "Waiting for the camera to deliver its first frame "
                f"({st.session_state.camera_empty_reads}/10)…"
            )
            return
        LOGGER.warning("Webcam did not return frames after startup.")
        st.session_state.camera_error = (
            "The camera opened but returned no frames. Check camera permissions, "
            "the selected camera, and whether another application is using it."
        )
        close_camera()
        st.session_state[state_key] = False
        st.rerun()
        return
    if not st.session_state.camera_first_frame_logged:
        LOGGER.info(
            "Camera frame read success=True owner=%s backend=%s shape=%s.",
            owner,
            st.session_state.get("camera_backend"),
            getattr(frame, "shape", None),
        )
        st.session_state.camera_first_frame_logged = True
    st.session_state.camera_empty_reads = 0

    rgb = camera_frame_to_rgb(frame)
    if rgb is None:
        LOGGER.warning("Webcam returned a frame with an unsupported shape.")
        st.session_state.camera_error = (
            "The camera returned an unsupported image format. Try another camera."
        )
        close_camera()
        st.session_state[state_key] = False
        st.rerun()
        return
    try:
        result = detector.process(rgb)
    except (RuntimeError, ValueError, cv2.error) as error:
        LOGGER.exception("MediaPipe frame processing failed.")
        st.session_state.camera_error = f"Hand tracking stopped: {error}"
        close_camera()
        st.session_state[state_key] = False
        st.rerun()
        return

    hand_detected = bool(result.multi_hand_landmarks)
    gesture = None
    confidence = None
    if hand_detected:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp.solutions.drawing_utils.draw_landmarks(
            rgb,
            hand_landmarks,
            mp.solutions.hands.HAND_CONNECTIONS,
        )
        features = normalize_landmarks(hand_landmarks.landmark)
        if model_bundle and features is not None and features.shape == (len(FEATURE_COLUMNS),):
            model = model_bundle.estimator
            try:
                probabilities = model.predict_proba(features.reshape(1, -1))[0]
            except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                LOGGER.exception("Model inference failed for normalized landmarks.")
                st.session_state.gesture_gate.update("neutral", 0.0)
                st.session_state.last_inference["request_status"] = (
                    f"Model inference failed: {error}"
                )
            else:
                index = int(probabilities.argmax())
                gesture = str(model.classes_[index])
                confidence = float(probabilities[index])
                emitted = st.session_state.gesture_gate.update(gesture, confidence)
                if emitted:
                    try:
                        add_request(
                            DB_PATH,
                            emitted,
                            request_text_for(emitted),
                            confidence,
                        )
                        st.session_state.last_inference["request_status"] = (
                            f"Request sent: {request_text_for(emitted)}"
                        )
                    except (sqlite3.Error, ValueError) as error:
                        LOGGER.exception("Could not save recognized gesture request.")
                        st.session_state.last_inference["request_status"] = (
                            f"Request could not be saved: {error}"
                        )
                elif gesture == "neutral":
                    st.session_state.last_inference["request_status"] = (
                        "Neutral gesture detected. No request was created."
                    )
                elif confidence < st.session_state.confidence_threshold:
                    st.session_state.last_inference["request_status"] = (
                        "Uncertain prediction ignored. Hold a clearer gesture."
                    )
                else:
                    st.session_state.last_inference["request_status"] = (
                        "Gesture detected. Hold it steady to send a request."
                    )
        elif model_bundle is None:
            st.session_state.gesture_gate.update("neutral", 0.0)
        else:
            st.session_state.gesture_gate.update("neutral", 0.0)
            st.session_state.last_inference["request_status"] = (
                "Hand landmarks were incomplete. Adjust the hand position."
            )
    else:
        st.session_state.gesture_gate.update("neutral", 0.0)
        st.session_state.last_inference["request_status"] = (
            "No hand detected. Position the hand in view of the camera."
        )

    st.image(rgb, channels="RGB", width="stretch")
    status_columns = st.columns(3)
    status_columns[0].metric(
        "Camera",
        "Connected" if capture.isOpened() else "Disconnected",
    )
    status_columns[1].metric(
        "Hand detection",
        "Detected" if hand_detected else "No hand",
    )
    if model_bundle and confidence is not None:
        status_columns[2].metric("Recognized gesture", gesture.title())
        st.caption(f"Model confidence: {confidence:.1%}")
    elif model_bundle and hand_detected:
        status_columns[2].metric("Recognized gesture", "Features unavailable")
        st.caption("Landmark features could not be normalized for this frame.")
    elif model_bundle:
        status_columns[2].metric("Recognized gesture", "No hand detected")
        st.caption("Confidence is shown only when a hand is detected and evaluated.")
    elif model_status.error:
        status_columns[2].metric("Recognition model", "Load error")
        st.caption(model_status.error)
    else:
        status_columns[2].metric("Recognition model", "Training Required")
    latest = st.session_state.last_inference
    if latest.get("request_status"):
        st.info(latest["request_status"])
    elif gesture == "neutral":
        st.caption("Neutral gestures do not create caregiver requests.")


def collection_panel(
    participant_id: str,
    session_id: str,
    gesture: str,
    target_samples: int,
) -> None:
    if not st.session_state.get("collection_active", False):
        if st.button("Start collection", type="primary", key="start-collection"):
            error = start_camera("dataset")
            if error:
                st.session_state.camera_error = error
                LOGGER.warning("Dataset camera start failed: %s", error)
            else:
                st.session_state.pending_samples = []
                st.session_state.collection_last_sample = 0.0
                st.session_state.camera_empty_reads = 0
                st.session_state.collection_notice = None
                st.session_state.collection_active = True
                st.rerun()
        if st.session_state.get("camera_error"):
            st.warning(st.session_state.camera_error)
        return
    collection_stream_fragment(participant_id, session_id, gesture, target_samples)


@st.fragment(run_every=0.25)
def collection_stream_fragment(
    participant_id: str,
    session_id: str,
    gesture: str,
    target_samples: int,
) -> None:
    if not st.session_state.get("collection_active", False):
        return
    if st.button("Stop and save samples", key="stop-collection"):
        try:
            saved = save_collected_rows(st.session_state.pending_samples)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            LOGGER.exception("Could not append collected samples.")
            st.session_state.collection_notice = (
                f"Samples were not saved: {error}",
                True,
            )
        else:
            st.session_state.collection_notice = (
                f"Saved {saved} actual landmark samples.",
                False,
            )
        st.session_state.pending_samples = []
        close_camera()
        st.session_state.collection_active = False
        st.rerun()

    capture = st.session_state.get("camera_capture", None)
    if capture is None:
        message = "Camera is not running. Start the camera to continue collecting samples."
        close_camera()
        st.session_state.camera_error = message
        st.session_state.collection_active = False
        st.info(message)
        st.rerun()
        return
    try:
        camera_open = capture.isOpened()
    except cv2.error as error:
        LOGGER.exception("Could not inspect the webcam connection during collection.")
        st.session_state.camera_error = f"Camera connection is unavailable: {error}"
        close_camera()
        st.rerun()
        return
    if not camera_open:
        st.session_state.camera_running = False
        st.session_state.camera_error = (
            "Camera connection is unavailable. Please restart the camera."
        )
        close_camera()
        st.warning(st.session_state.camera_error)
        st.rerun()
        return
    detector = st.session_state.get("hand_detector")
    if detector is None:
        st.session_state.camera_error = (
            "Hand tracking is not initialized. Please restart the camera."
        )
        close_camera()
        st.rerun()
        return
    try:
        success, frame = capture.read()
    except cv2.error as error:
        LOGGER.exception("OpenCV failed while reading dataset frames.")
        st.session_state.camera_error = f"Camera read failed: {error}"
        close_camera()
        st.session_state.collection_active = False
        st.rerun()
        return
    if not success:
        if st.session_state.camera_empty_reads == 0:
            LOGGER.warning(
                "Camera frame read success=False owner=dataset backend=%s.",
                st.session_state.get("camera_backend"),
            )
        st.session_state.camera_empty_reads += 1
        if st.session_state.camera_empty_reads < 10:
            st.caption(
                "Waiting for the camera to deliver its first frame "
                f"({st.session_state.camera_empty_reads}/10)…"
            )
            return
        LOGGER.warning("Dataset webcam did not return frames after startup.")
        st.session_state.camera_error = "The camera opened but returned no frames."
        close_camera()
        st.session_state.collection_active = False
        st.rerun()
        return
    if not st.session_state.camera_first_frame_logged:
        LOGGER.info(
            "Camera frame read success=True owner=dataset backend=%s shape=%s.",
            st.session_state.get("camera_backend"),
            getattr(frame, "shape", None),
        )
        st.session_state.camera_first_frame_logged = True
    st.session_state.camera_empty_reads = 0
    rgb = camera_frame_to_rgb(frame)
    if rgb is None:
        st.session_state.camera_error = (
            "The camera returned an unsupported image format. Try another camera."
        )
        close_camera()
        st.session_state.collection_active = False
        st.rerun()
        return
    try:
        result = detector.process(rgb)
    except (RuntimeError, ValueError, cv2.error) as error:
        LOGGER.exception("MediaPipe collection frame processing failed.")
        st.session_state.camera_error = f"Hand tracking stopped: {error}"
        close_camera()
        st.session_state.collection_active = False
        st.rerun()
        return
    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp.solutions.drawing_utils.draw_landmarks(
            rgb,
            hand_landmarks,
            mp.solutions.hands.HAND_CONNECTIONS,
        )
        features = normalize_landmarks(hand_landmarks.landmark)
        now = time.monotonic()
        if (
            features is not None
            and len(st.session_state.pending_samples) < target_samples
            and now - st.session_state.collection_last_sample >= 0.25
        ):
            st.session_state.pending_samples.append(
                [
                    participant_id,
                    session_id,
                    gesture,
                    *features.tolist(),
                ]
            )
            st.session_state.collection_last_sample = now

    st.image(rgb, channels="RGB", width="stretch")
    collected = len(st.session_state.pending_samples)
    st.progress(min(1.0, collected / target_samples))
    st.caption(
        f"Actual valid samples captured: {collected} of {target_samples}. "
        "No-hand frames are not saved."
    )
    if collected >= target_samples:
        try:
            saved = save_collected_rows(st.session_state.pending_samples)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            LOGGER.exception("Could not append collected samples.")
            st.session_state.collection_notice = (
                f"Samples were not saved: {error}",
                True,
            )
        else:
            st.session_state.collection_notice = (
                f"Target reached. Saved {saved} actual landmark samples.",
                False,
            )
        st.session_state.pending_samples = []
        close_camera()
        st.session_state.collection_active = False
        st.rerun()


def render_stat_cards(stats: dict[str, int]) -> None:
    labels = (
        ("Total requests", stats["total"], "All recorded requests"),
        ("Pending", stats["pending"], "Awaiting acknowledgement"),
        ("Acknowledged", stats["acknowledged"], "Caregiver-confirmed"),
        ("Today", stats["today"], "Requests received today"),
    )
    columns = st.columns(4)
    for column, (label, value, note) in zip(columns, labels):
        column.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">{label}</div>
              <div class="stat-value">{value}</div>
              <div class="stat-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_request_table(rows: list[sqlite3.Row]) -> None:
    if not rows:
        st.info("No requests match these filters.")
        return
    table = pd.DataFrame([dict(row) for row in rows])
    if "source" in table and "confidence" in table:
        table.loc[table["source"] == "manual", "confidence"] = None
    visible = [
        column
        for column in (
            "created_at",
            "request_text",
            "gesture",
            "status",
            "confidence",
            "source",
        )
        if column in table
    ]
    st.dataframe(
        table[visible],
        width="stretch",
        hide_index=True,
        column_config={
            "created_at": st.column_config.TextColumn("Time"),
            "request_text": st.column_config.TextColumn("Request"),
            "gesture": st.column_config.TextColumn("Gesture"),
            "status": st.column_config.TextColumn("Status"),
            "confidence": st.column_config.NumberColumn(
                "Confidence",
                format="%.1%%",
            ),
            "source": st.column_config.TextColumn("Source"),
        },
    )


def add_manual_request(gesture: str) -> None:
    try:
        add_request(
            DB_PATH,
            gesture,
            request_text_for(gesture),
            None,
            source="manual",
        )
    except (sqlite3.Error, ValueError) as error:
        LOGGER.exception("Manual request could not be saved.")
        st.error(f"Request could not be saved: {error}")
    else:
        st.success(f"Request sent: {request_text_for(gesture)}")


def navigate_to(page_name: str) -> None:
    st.session_state.selected_page = page_name


st.set_page_config(
    page_title="CareGesture | Patient communication",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    :root {
      --cg-navy: #14273b;
      --cg-teal: #0f766e;
      --cg-muted: #607286;
      --cg-border: #e3eaf0;
    }
    .stApp { background: #f5f8fa; }
    [data-testid="stSidebar"] {
      background: #ffffff;
      border-right: 1px solid var(--cg-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }
    .brand-mark {
      color: var(--cg-navy);
      font-size: 1.55rem;
      font-weight: 750;
      letter-spacing: -0.04em;
      padding: 0.4rem 0 0.15rem;
    }
    .brand-tagline {
      color: var(--cg-muted);
      font-size: 0.83rem;
      line-height: 1.45;
      margin-bottom: 1.4rem;
    }
    .page-kicker {
      color: var(--cg-teal);
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      margin-bottom: 0.25rem;
    }
    .stat-card {
      background: #ffffff;
      border: 1px solid var(--cg-border);
      border-radius: 14px;
      box-shadow: 0 4px 16px rgba(20, 39, 59, 0.035);
      padding: 1.05rem 1.15rem;
      min-height: 132px;
    }
    .stat-label { color: var(--cg-muted); font-size: 0.88rem; font-weight: 600; }
    .stat-value { color: var(--cg-navy); font-size: 2rem; font-weight: 750; padding: 0.35rem 0; }
    .stat-note { color: var(--cg-muted); font-size: 0.77rem; }
    div[data-testid="stMetric"] {
      background: #ffffff;
      border: 1px solid var(--cg-border);
      border-radius: 12px;
      padding: 0.75rem 1rem;
    }
    div.stButton > button {
      border-radius: 9px;
      font-weight: 600;
      min-height: 2.65rem;
      border-color: var(--cg-border);
    }
    div.stButton > button[kind="primary"] {
      background: var(--cg-teal);
      border-color: var(--cg-teal);
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--cg-border); border-radius: 10px; }
    .system-pill {
      display: inline-block;
      background: #e8f5f2;
      color: #11675f;
      border: 1px solid #cce8e1;
      border-radius: 999px;
      padding: 0.32rem 0.75rem;
      font-size: 0.78rem;
      font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    init_db(DB_PATH)
except sqlite3.Error as error:
    LOGGER.exception("CareGesture database could not be initialized.")
    st.error(f"Database unavailable: {error}")
    st.stop()

if "camera_capture" not in st.session_state:
    st.session_state.camera_capture = None
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False
if "camera_error" not in st.session_state:
    st.session_state.camera_error = None
if "hand_detector" not in st.session_state:
    st.session_state.hand_detector = None
if "camera_owner" not in st.session_state:
    st.session_state.camera_owner = None
if "camera_backend" not in st.session_state:
    st.session_state.camera_backend = None
if "camera_first_frame_logged" not in st.session_state:
    st.session_state.camera_first_frame_logged = False
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "camera_empty_reads" not in st.session_state:
    st.session_state.camera_empty_reads = 0
if "collection_active" not in st.session_state:
    st.session_state.collection_active = False
for camera_owner in ("patient_monitor", "live_gesture_recognition"):
    state_key = f"camera_active_{camera_owner}"
    if state_key not in st.session_state:
        st.session_state[state_key] = False

if "gesture_mappings" not in st.session_state:
    st.session_state.gesture_mappings = get_mappings(DB_PATH)
if "confidence_threshold" not in st.session_state:
    st.session_state.confidence_threshold = 0.65
if "stable_frames" not in st.session_state:
    st.session_state.stable_frames = 8
if "delete_confirmation" not in st.session_state:
    st.session_state.delete_confirmation = None
if "collection_notice" not in st.session_state:
    st.session_state.collection_notice = None
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Dashboard"

with st.sidebar:
    st.markdown('<div class="brand-mark">CareGesture</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-tagline">Giving Patients a Voice Through '
        "AI-Powered Hand Gestures.</div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        PAGE_NAMES,
        key="selected_page",
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Communication support prototype")
    st.caption("Not for emergency or clinical decisions.")

page_camera_owner = {
    "Patient Monitor": "patient_monitor",
    "Live Gesture Recognition": "live_gesture_recognition",
    "Dataset Collection": "dataset",
}.get(page)
if st.session_state.camera_owner and st.session_state.camera_owner != page_camera_owner:
    close_camera()
    st.session_state["camera_active_patient_monitor"] = False
    st.session_state["camera_active_live_gesture_recognition"] = False
    st.session_state.collection_active = False

model_path, model_status = current_model_status()
model_bundle = model_status.bundle
model_error = model_status.error
model_available = model_bundle is not None
header_left, header_status, header_mode, header_refresh = st.columns([4, 1.5, 1.3, 1])
with header_left:
    st.markdown('<div class="page-kicker">Care communication workspace</div>', unsafe_allow_html=True)
    st.title(page)
with header_status:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<span class="system-pill">System ready</span>',
        unsafe_allow_html=True,
    )
with header_mode:
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Demo mode")
with header_refresh:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Refresh", width="stretch"):
        st.rerun()

if page == "Dashboard":
    stats = get_dashboard_stats(DB_PATH)
    render_stat_cards(stats)
    st.markdown("")
    requests = list_requests(DB_PATH, limit=8)
    gesture_distribution = get_gesture_distribution(DB_PATH)
    status_distribution = get_status_distribution(DB_PATH)
    activity = get_daily_activity(DB_PATH)
    chart_left, chart_right = st.columns([1.25, 1])
    with chart_left:
        st.subheader("Request activity")
        if activity:
            activity_frame = pd.DataFrame(
                [dict(row) for row in activity]
            ).set_index("day")
            st.bar_chart(activity_frame, y="total", color="#0f766e")
        else:
            st.info("Activity will appear here as requests are recorded.")
    with chart_right:
        st.subheader("Gesture distribution")
        if gesture_distribution:
            distribution_frame = pd.DataFrame(
                [dict(row) for row in gesture_distribution]
            ).set_index("gesture")
            st.bar_chart(distribution_frame, y="total", color="#55a39a")
        else:
            st.info("No gesture requests have been recorded.")

    bottom_left, bottom_right = st.columns([1.45, 1])
    with bottom_left:
        st.subheader("Recent patient requests")
        render_request_table(requests)
        st.subheader("Recent activity")
        render_request_table(list_requests(DB_PATH, limit=5))
    with bottom_right:
        st.subheader("Request status")
        if status_distribution:
            status_frame = pd.DataFrame(
                [dict(row) for row in status_distribution]
            ).set_index("status")
            st.bar_chart(status_frame, y="total", color="#7395AD")
        else:
            st.info("No request status data yet.")
        st.subheader("System health")
        st.metric("Database", "Connected")
        if model_error:
            st.metric("Recognition model", "Load error")
            st.caption(model_error)
        else:
            st.metric(
                "Recognition model",
                "Available" if model_available else "Training Required",
            )
        if not model_available and not model_error:
            st.button(
                "Open model training",
                on_click=navigate_to,
                args=("Model Training",),
                key="dashboard-training-link",
            )

elif page == "Patient Monitor":
    st.markdown(
        "Monitor camera and hand-detection status, or send a manual request at any time."
    )
    monitor_left, monitor_right = st.columns([1.8, 1])
    with monitor_left:
        if model_error:
            st.error(f"Model unavailable: {model_error}")
        elif not model_available:
            st.warning(
                "Training Required — collect consented examples for all six gestures, "
                "then train and validate a model before recognition is enabled."
            )
            training_actions = st.columns(2)
            training_actions[0].button(
                "Dataset Collection",
                on_click=navigate_to,
                args=("Dataset Collection",),
                key="monitor-dataset-link",
                width="stretch",
            )
            training_actions[1].button(
                "Model Training",
                on_click=navigate_to,
                args=("Model Training",),
                key="monitor-training-link",
                width="stretch",
            )
        camera_fragment("patient_monitor")
    with monitor_right:
        st.subheader("Manual request")
        for gesture in GESTURES[:-1]:
            if st.button(
                request_text_for(gesture),
                key=f"manual-monitor-{gesture}",
                width="stretch",
            ):
                add_manual_request(gesture)
        st.caption("Manual requests remain available when the camera or model is offline.")
        latest_requests = list_requests(DB_PATH, limit=5)
        st.subheader("Latest patient requests")
        render_request_table(latest_requests)

elif page == "Live Gesture Recognition":
    st.markdown(
        "Recognition requires a trained model. Uncertain predictions and neutral "
        "gestures are rejected."
    )
    if model_error:
        st.error(
            "The saved model could not be loaded. Retrain it from Model Training. "
            f"Details: {model_error}"
        )
    elif model_available:
        st.success(f"Model available: {model_path.name}")
    else:
        st.warning("Training Required. Train a validated model before gesture recognition.")
        training_actions = st.columns(2)
        training_actions[0].button(
            "Dataset Collection",
            on_click=navigate_to,
            args=("Dataset Collection",),
            key="live-dataset-link",
            width="stretch",
        )
        training_actions[1].button(
            "Model Training",
            on_click=navigate_to,
            args=("Model Training",),
            key="live-training-link",
            width="stretch",
        )
    camera_fragment("live_gesture_recognition")

elif page == "Dataset Collection":
    st.markdown(
        "Capture consented hand-landmark samples. Only valid detected landmarks are saved."
    )
    st.warning(
        "Use anonymous participant/session IDs. Do not collect patient names or "
        "medical identifiers."
    )
    form_left, form_right = st.columns(2)
    with form_left:
        participant_id = st.text_input("Participant ID", key="dataset-participant")
        session_id = st.text_input("Session ID", key="dataset-session")
    with form_right:
        gesture = st.selectbox("Gesture class", GESTURES, key="dataset-gesture")
        target_samples = st.number_input(
            "Target valid samples",
            min_value=1,
            max_value=500,
            value=30,
            step=5,
        )
    dataset_frame = None
    if DATA_PATH.exists():
        try:
            dataset_frame = pd.read_csv(DATA_PATH)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            LOGGER.exception("Dataset CSV could not be read.")
            st.error(f"Dataset cannot be loaded: {error}")
    if dataset_frame is None:
        st.info("No dataset has been collected yet.")
    else:
        from src.train import validate_dataset

        validation = validate_dataset(dataset_frame)
        metric_columns = st.columns(3)
        metric_columns[0].metric("Total samples", len(dataset_frame))
        metric_columns[1].metric("Gesture classes", dataset_frame["gesture"].nunique())
        metric_columns[2].metric(
            "Participants",
            dataset_frame["participant_id"].nunique(),
        )
        if validation:
            st.warning("Dataset is not yet ready for training:\n\n- " + "\n- ".join(validation))
        else:
            st.success("Dataset structure and grouped evaluation requirements are valid.")
        export = dataset_frame.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export dataset CSV",
            export,
            file_name="caregesture_samples.csv",
            mime="text/csv",
        )
    notice = st.session_state.collection_notice
    if notice:
        message, is_error = notice
        if is_error:
            st.error(message)
        else:
            st.success(message)
        st.session_state.collection_notice = None
    if not participant_id.strip() or not session_id.strip():
        st.caption("Enter both participant and session IDs before starting collection.")
    else:
        collection_panel(
            participant_id.strip(),
            session_id.strip(),
            gesture,
            int(target_samples),
        )

elif page == "Model Training":
    st.markdown(
        "Compare KNN, SVM, and Random Forest on participant/session-held-out data."
    )
    if not DATA_PATH.exists():
        st.info("No dataset found. Collect samples before training.")
    else:
        from src.train import validate_dataset

        try:
            training_frame = pd.read_csv(DATA_PATH)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            LOGGER.exception("Dataset could not be loaded for training.")
            st.error(f"Dataset cannot be loaded: {error}")
            training_frame = None
        if training_frame is not None:
            training_errors = validate_dataset(training_frame)
            st.metric("Collected samples", len(training_frame))
            if training_errors:
                st.warning(
                    "Training is blocked until the dataset is corrected:\n\n- "
                    + "\n- ".join(training_errors)
                )
            else:
                st.success("Dataset checks passed.")
                if st.button(
                    "Train and compare models",
                    type="primary",
                    disabled=bool(training_errors),
                ):
                    from src.train import train

                    progress = st.progress(0, text="Preparing grouped evaluation...")
                    progress.progress(20, text="Training KNN, SVM, and Random Forest...")
                    try:
                        result = train(
                            str(DATA_PATH),
                            str(MODEL_DIR / "caregesture.pkl"),
                            str(MODEL_DIR / "evaluation.json"),
                        )
                    except (ValueError, OSError, pd.errors.ParserError) as error:
                        LOGGER.exception("Model training did not complete.")
                        st.error(f"Training could not complete: {error}")
                    else:
                        progress.progress(100, text="Evaluation and model save complete.")
                        _cached_model_load.clear()
                        st.success(
                            f"Selected {result['selected_model'].replace('_', ' ').title()} "
                            f"for live recognition. Saved without replacing earlier models."
                        )
                        st.caption(f"Model: {result['model_path']}")
                        st.caption(f"Evaluation report: {result['report_path']}")
                        comparison = []
                        for name, metrics in result["comparison"].items():
                            comparison.append(
                                {
                                    "Model": name.replace("_", " ").title(),
                                    "Accuracy": metrics["accuracy"],
                                    "Macro precision": sum(metrics["precision"].values())
                                    / len(metrics["precision"]),
                                    "Macro recall": sum(metrics["recall"].values())
                                    / len(metrics["recall"]),
                                    "Macro F1": sum(metrics["f1"].values())
                                    / len(metrics["f1"]),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(comparison).set_index("Model"),
                            width="stretch",
                        )
                        selected_metrics = result["comparison"][result["selected_model"]]
                        st.subheader("Selected model confusion matrix")
                        st.dataframe(
                            pd.DataFrame(
                                selected_metrics["confusion_matrix"],
                                index=selected_metrics["labels"],
                                columns=selected_metrics["labels"],
                            ),
                            width="stretch",
                        )
            current_model = latest_model_path()
            if current_model:
                st.caption(f"Current saved model: {current_model.name}")
            else:
                st.caption("No trained model has been saved yet.")

elif page == "Request History":
    st.markdown("Search, filter, acknowledge, and remove recorded requests.")
    filters = st.columns([1, 1, 2])
    status_filter = filters[0].selectbox(
        "Status",
        ["All", "Pending", "Acknowledged"],
    )
    gesture_filter = filters[1].selectbox("Gesture", ["All", *GESTURES])
    search = filters[2].text_input("Search requests")
    request_rows = list_requests(
        DB_PATH,
        limit=None,
        status=status_filter,
        gesture=gesture_filter,
        search=search,
    )
    if not request_rows:
        st.info("No requests match the current filters.")
    for row in request_rows:
        with st.container(border=True):
            info, status_col, ack_col, delete_col = st.columns([4, 1.2, 1.4, 1])
            info.markdown(f"**{row['request_text']}**")
            confidence_label = (
                f"Model confidence {row['confidence']:.1%}"
                if row["source"] == "gesture"
                else "Manual request"
            )
            info.caption(
                f"{row['created_at']} · {row['gesture'].title()} · "
                f"{confidence_label}"
            )
            status_col.write(row["status"])
            if row["status"] == "Pending":
                if ack_col.button("Acknowledge", key=f"ack-{row['id']}"):
                    acknowledge_request(DB_PATH, row["id"])
                    st.rerun()
            else:
                ack_col.write("Confirmed")
            if delete_col.button("Delete", key=f"delete-{row['id']}"):
                st.session_state.delete_confirmation = row["id"]
        if st.session_state.delete_confirmation == row["id"]:
            st.warning(f"Delete request “{row['request_text']}”? This cannot be undone.")
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button("Confirm delete", key=f"confirm-delete-{row['id']}"):
                delete_request(DB_PATH, row["id"])
                st.session_state.delete_confirmation = None
                st.rerun()
            if cancel_col.button("Cancel", key=f"cancel-delete-{row['id']}"):
                st.session_state.delete_confirmation = None
                st.rerun()

elif page == "Settings":
    st.markdown("Configure gesture request text and recognition stability.")
    st.subheader("Gesture-to-request mapping")
    with st.form("gesture-mapping-form"):
        edited_mappings = {}
        for gesture in GESTURES:
            edited_mappings[gesture] = st.text_input(
                gesture.title(),
                value=st.session_state.gesture_mappings[gesture],
                key=f"mapping-{gesture}",
            )
        save_mapping_button = st.form_submit_button("Save mappings", type="primary")
    if save_mapping_button:
        try:
            save_mappings(DB_PATH, edited_mappings)
        except (sqlite3.Error, ValueError) as error:
            LOGGER.exception("Gesture mappings could not be saved.")
            st.error(f"Settings were not saved: {error}")
        else:
            st.session_state.gesture_mappings = edited_mappings
            st.success("Gesture mappings saved.")
    st.subheader("Recognition safeguards")
    st.session_state.confidence_threshold = st.slider(
        "Minimum prediction confidence",
        0.50,
        0.99,
        float(st.session_state.confidence_threshold),
        0.01,
    )
    st.session_state.stable_frames = st.slider(
        "Stable frames before sending a request",
        3,
        30,
        int(st.session_state.stable_frames),
    )
    st.caption(
        "Neutral and low-confidence predictions never create requests. Repeated "
        "gestures must pass a neutral reset and duplicate cooldown."
    )

elif page == "About CareGesture":
    st.markdown(
        "### Giving Patients a Voice Through AI-Powered Hand Gestures."
    )
    st.write(
        "CareGesture is an internship prototype for basic patient-to-caregiver "
        "communication. It combines hand-landmark features, a trained classifier, "
        "stable gesture recognition, manual requests, and acknowledged request history."
    )
    st.warning(
        "This prototype is not a medical device and must not be relied on for "
        "emergency alerts, diagnosis, treatment, or clinical decisions."
    )
    st.subheader("Data and privacy")
    st.write(
        "Collect demo samples only with informed consent. Use anonymous participant "
        "and session IDs, avoid patient identifiers, and store derived landmarks "
        "instead of raw video where possible."
    )
    st.subheader("System components")
    st.markdown(
        "- **Vision:** OpenCV and MediaPipe Hands\n"
        "- **Features:** normalized 21-point hand landmarks\n"
        "- **Models:** KNN, SVM, and Random Forest\n"
        "- **Evaluation:** participant/session-grouped holdout\n"
        "- **Requests:** local SQLite history with caregiver acknowledgement"
    )

st.divider()
st.caption(
    "CareGesture is a communication support prototype only. Keep a manual request "
    "option available; do not use for emergency or clinical decisions."
)
