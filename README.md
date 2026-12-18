# CareGesture

Giving Patients a Voice Through AI-Powered Hand Gestures.

CareGesture is an internship prototype for basic patient-to-caregiver communication. It includes a Streamlit dashboard, live hand-landmark inference, consented data collection, grouped model evaluation, manual request entry, and persistent SQLite request history.

> This prototype is not for emergency alerts or clinical decisions.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

The pinned MediaPipe version is intentional: the project uses the legacy MediaPipe Hands `solutions` API, which is not exposed by newer releases.

## Dashboard

The sidebar provides Dashboard, Patient Monitor, Live Gesture Recognition, Dataset Collection, Model Training, Request History, Settings, and About CareGesture.

1. In **Dataset Collection**, use anonymous participant and session IDs, choose a gesture, and collect real webcam landmarks with consent.
2. Capture each gesture across multiple sessions or participants, including neutral samples and varied conditions.
3. In **Model Training**, provide samples from all six gesture classes, validate the CSV, and compare KNN, SVM, and Random Forest using participant/session-grouped holdout data.
4. Start the camera in **Patient Monitor** or **Live Gesture Recognition**. A request requires a stable, sufficiently confident non-neutral gesture.
5. Use **Request History** to search, filter, acknowledge, or delete a request after confirmation. Manual request controls remain available without a trained model.

Dataset samples are appended, not replaced. Each training run writes a new timestamped model and evaluation report, keeping earlier artifacts intact. SQLite settings and request history persist in `caregesture.db`.

If no compatible saved model exists, the monitor reports **Training Required** and links to collection and training. Model artifacts are validated for serialization, six gesture labels, preprocessing state, and the 63-value live feature schema before inference is enabled.

## Evaluation

`src/train.py` fits preprocessing on training data only and reports accuracy, per-class precision, recall, F1, support, and a confusion matrix for all three candidate classifiers. Dataset validation requires numeric 63-value features and each gesture in at least two participant/session groups.

## Tests

```powershell
python -m pytest -q
```

## Project files

- `src/app.py`: navigation, dashboard, webcam workflows, training controls, and request UI
- `src/features.py`: normalized 21-point hand landmarks
- `src/recognition.py`: stability, confidence, neutral, and duplicate safeguards
- `src/train.py`: dataset validation, grouped evaluation, and model comparison
- `src/storage.py`: SQLite request history, aggregates, and configurable mappings
- `data/collection_guide.md`: consented dataset procedure
