# Beyonce - Beyond Silence

A real-time **sign language recognition system** that reads hand signs from your webcam, shows the recognised word or letter on screen, and can speak it aloud.

It uses **MediaPipe** to find 21 hand landmarks in each video frame, turns them into a normalised feature vector, and classifies the sign with a **Random Forest** model trained on custom-collected data.

## Features

- Live webcam recognition with an on-screen label and confidence percentage
- Desktop app (Tkinter) with camera on/off, mirror toggle, running transcript, copy and speak buttons
- Smoothing over the last 10 frames and a 70% confidence threshold, so the output doesn't flicker
- Text-to-speech of recognised signs (Windows SAPI)
- Tools to record your own signs, retrain the model, and package everything as a Windows `.exe`

## Signs currently included

The bundled dataset has 300 samples for each of 23 classes: 20 letters (`a b c d e f g h i k l o p q r u v w x y`), the words **Hello** and **Good**, and a `none` class for "no sign".

## How it works

1. `hand_landmarker.task` (MediaPipe HandLandmarker) detects one hand and returns 21 landmarks.
2. `extract_features` shifts the landmarks so the wrist is the origin and scales them, giving 63 values (x, y, z for each point) that don't depend on hand position or size.
3. A `RandomForestClassifier` (200 trees) predicts the sign and its probability.
4. Predictions under the confidence threshold are marked "unsure"; the most common label over the last 10 frames is shown.

## Project structure

```
Beyonce-Beyond-Silence/
├── app.py                 # Desktop GUI (Tkinter) - the main app
├── recognition.py         # Minimal OpenCV window version with speech
├── hand_util.py           # HandDetector, landmark drawing, feature extraction
├── collect_data.py        # Record training samples from the webcam
├── train_model.py         # Train and save the classifier
├── remove_data.py         # Helper to delete one label's samples from the CSV
├── BeyoundSilence.spec    # PyInstaller config for building the .exe
├── hand_landmarker.task   # MediaPipe hand landmark model
├── dataset/signs.csv      # Training data (label + 63 features per row)
├── model/sign_model.joblib# Trained classifier
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/Beyonce-Beyond-Silence.git
cd Beyonce-Beyond-Silence

python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

**Notes**

- `collect_data.py`, `hand_util.py`, `recognition.py`, `remove_data.py` and `train_model.py` use the `lazy import` syntax, which needs **Python 3.15 or newer**. `app.py` uses ordinary imports.
- The scripts use Windows-style paths (`dataset\signs.csv`, `model\sign_model.joblib`) and text-to-speech uses Windows SAPI, so the project is currently **Windows-focused**. On other systems speech is silently disabled in `app.py`.
- If loading the model shows a scikit-learn version warning, retrain it with `python train_model.py`.

## Usage

**Run the app**

```bash
python app.py
```

**Run the lightweight camera window** (press `q` to quit)

```bash
python recognition.py
```

**Record your own signs** (click the video window first; `SPACE` starts/pauses recording, `Q` quits)

```bash
python collect_data.py --label hello --samples 300
python collect_data.py --label none --samples 300
```

**Retrain the model**

```bash
python train_model.py
```

This prints samples per sign, test accuracy, a classification report and a confusion matrix, then saves `model/sign_model.joblib`.

**Build a Windows executable**

```bash
pyinstaller BeyoundSilence.spec
```

## Limitations

- Recognises one hand and static signs only; signs that need motion are not supported.
- Trained on data from one collection setup, so accuracy may drop with different lighting, cameras or signers. Collecting more varied data helps.

## License

Released under the [MIT License](LICENSE).
