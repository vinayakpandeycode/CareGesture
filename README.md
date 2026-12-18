# CareGesture

Giving Patients a Voice Through AI-Powered Hand Gestures.

CareGesture is an internship prototype for basic patient-to-caregiver communication. It includes a Streamlit dashboard, live hand-landmark inference, consented data collection, grouped model evaluation, manual request entry, and persistent SQLite request history.

> This prototype is not for emergency alerts or clinical decisions.

## Setup

Use 64-bit Python 3.11. MediaPipe 0.10.21 does not provide a compatible wheel
for Python 3.14.

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run src/app.py
```

On Linux or macOS with Python 3.11 installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run src/app.py
```

The pinned MediaPipe and OpenCV versions are intentional: the project uses
MediaPipe Hands' `solutions` API and a NumPy 1.x-compatible OpenCV build.
For Streamlit Community Cloud, `packages.txt` installs the Linux `libgl1`
runtime library required by the OpenCV wheel that MediaPipe 0.10.21 depends on.

### Streamlit Community Cloud

In the app's **Advanced settings**, set **Python version** to **3.11** before
deploying. Community Cloud selects the interpreter in its deployment settings;
the dependency file cannot override a Python 3.14 selection. After changing
the setting, save and redeploy the app.

### Local data and model files

The application creates `caregesture.db` locally and writes collected
landmarks to `data/gesture_samples.csv`. Both are intentionally ignored by Git
to avoid uploading local request records or participant data. The project does
not include a trained model by default; collect consented samples and train a
model locally before enabling gesture recognition. Model artifacts under
`models/` are not ignored, so a deliberately included compatible model remains
available to the application. Review and de-identify any dataset or model
before sharing it.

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
