"""
BEYOUND SILENCE — Sign Language Recognition GUI
Tkinter implementation matching the Figma design.
"""

import sys, os
import tkinter as tk
from tkinter import ttk, font as tkfont
import threading
import time
import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
from collections import deque, Counter
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── resolve base path (works both as script and PyInstaller exe) ──
if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Try to import text-to-speech (Windows SAPI)
try:
    import win32com.client as w
    _speaker = w.Dispatch("SAPI.SpVoice")
    def speak(text):
        _speaker.Speak(text, 1)  # async
except Exception:
    def speak(text):
        pass

# ───────────────────────── colour palette (from Figma) ─────────────────────────
BG_MAIN       = "#F0EDF8"      # light lavender page background
SIDEBAR_BG    = "#FDFBFF"      # sidebar top gradient colour
SIDEBAR_BG2   = "#DCD6F6"      # sidebar bottom gradient colour
ACCENT        = "#6356D9"      # brand purple
ACCENT_LIGHT  = "#EFEDFC"      # selected‑nav / highlight background
DARK_BG       = "#202535"      # camera preview dark canvas
DARK_FG       = "#B7BDD0"      # muted text on dark bg
WHITE         = "#FFFFFF"
CARD_BG       = "#FFFFFF"      # card surface
BORDER        = "#E6E8F0"      # subtle borders
TEXT_PRIMARY  = "#202337"      # heading text
TEXT_SECONDARY= "#74798C"      # caption / label text
TEXT_TERTIARY = "#444A60"
PANEL_BG      = "#F8F8FC"      # translation empty‑state panel
DIVIDER       = "#ECEEF4"
STATUS_ACTIVE = "#22C55E"      # green dot when camera is on
STATUS_WAIT   = "#A3A9BA"      # grey dot when waiting

# ───────────────────────── constants ──────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.7
SMOOTHING_FRAMES     = 10
MODEL_PATH           = os.path.join(BASE_DIR, "model", "sign_model.joblib")
HAND_LANDMARKER_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
CAM_WIDTH, CAM_HEIGHT = 640, 480

# ───────────────────────── Hand detection (inlined from hand_util.py) ─────
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

def draw_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
    for p in points:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)

class HandDetector:
    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmark = vision.HandLandmarker.create_from_options(options)
        self.start_time = time.time()
        self.last_ts = -1

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - self.start_time) * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        result = self.landmark.detect_for_video(mp_image, ts)
        return result.hand_landmarks[0] if result.hand_landmarks else None

    def close(self):
        self.landmark.close()

def extract_features(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts -= pts[0]
    scale = np.abs(pts[:, 0:2]).max()
    if scale > 0:
        pts /= scale
    return pts.flatten()


# ══════════════════════════════════════════════════════════════════════════════
#  Main Application
# ══════════════════════════════════════════════════════════════════════════════
class SignLanguageApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Beyound Silence — Sign Language Translator")
        self.geometry("1280x800")
        self.minsize(1100, 700)
        self.configure(bg=BG_MAIN)

        # ── state ──
        self.camera_on = False
        self.mirror_on = True
        self.cap = None
        self.detector = None
        self.model = None
        self.history = deque(maxlen=SMOOTHING_FRAMES)
        self.last_spoken = ""
        self.word_count = 0
        self.transcript_words = []
        self._running = True

        # ── load model ──
        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as e:
            print(f"[warn] Could not load model: {e}")

        # ── build UI ──
        self._build_sidebar()
        self._build_header()
        self._build_camera_panel()
        self._build_translation_panel()

        # ── bind close ──
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────────────────────── SIDEBAR ──────────────────────────────────
    def _build_sidebar(self):
        self.sidebar = tk.Frame(self, bg=SIDEBAR_BG, width=220)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        # Brand accent bar + title
        top_frame = tk.Frame(self.sidebar, bg=SIDEBAR_BG)
        top_frame.pack(fill=tk.X, padx=20, pady=(25, 0))

        accent_bar = tk.Frame(top_frame, bg=ACCENT, width=6, height=50)
        accent_bar.pack(side=tk.LEFT, padx=(0, 10))

        title_lbl = tk.Label(
            top_frame, text="BEYOUND\nSILENCE", bg=SIDEBAR_BG,
            fg=TEXT_PRIMARY, font=("Arial Black", 18, "bold"),
            justify=tk.LEFT, anchor="w"
        )
        title_lbl.pack(side=tk.LEFT, anchor="nw")

        # Tagline
        tagline = tk.Label(
            self.sidebar,
            text="A little sign. A lot\nof meaning.",
            bg=SIDEBAR_BG, fg=TEXT_SECONDARY,
            font=("Georgia", 12, "italic"), justify=tk.LEFT, anchor="w"
        )
        tagline.pack(fill=tk.X, padx=20, pady=(12, 20))

        # WORKSPACE label
        ws_lbl = tk.Label(
            self.sidebar, text="WORKSPACE", bg=SIDEBAR_BG,
            fg=TEXT_SECONDARY, font=("Arial", 9, "bold"), anchor="w"
        )
        ws_lbl.pack(fill=tk.X, padx=28, pady=(0, 8))

        # Selected nav item
        nav_frame = tk.Frame(self.sidebar, bg=ACCENT_LIGHT, height=42)
        nav_frame.pack(fill=tk.X, padx=12)
        nav_frame.pack_propagate(False)

        cam_icon = tk.Label(nav_frame, text="📷", bg=ACCENT_LIGHT, font=("Segoe UI", 12))
        cam_icon.pack(side=tk.LEFT, padx=(12, 8), pady=8)

        nav_text = tk.Label(
            nav_frame, text="Live translator", bg=ACCENT_LIGHT,
            fg=ACCENT, font=("Segoe UI Semibold", 11)
        )
        nav_text.pack(side=tk.LEFT, pady=8)

        # Spacer
        spacer = tk.Frame(self.sidebar, bg=SIDEBAR_BG)
        spacer.pack(fill=tk.BOTH, expand=True)

        # Footer
        footer = tk.Label(
            self.sidebar, text="BEYOUND SILENCE / VERSION 1.0",
            bg=SIDEBAR_BG, fg=TEXT_SECONDARY, font=("Arial", 7), anchor="w"
        )
        footer.pack(fill=tk.X, padx=24, pady=(0, 16))

        # Right divider
        divider = tk.Frame(self.sidebar, bg=BORDER, width=1)
        divider.place(relx=1.0, rely=0, relheight=1.0, anchor="ne")

    # ──────────────────────────── HEADER ───────────────────────────────────
    def _build_header(self):
        header = tk.Frame(self, bg=BG_MAIN, height=140)
        header.pack(fill=tk.X, padx=30, pady=(20, 0))
        header.pack_propagate(False)

        breadcrumb = tk.Label(
            header, text="WORKSPACE / LIVE TRANSLATOR", bg=BG_MAIN,
            fg=TEXT_SECONDARY, font=("Arial", 8, "bold"), anchor="w"
        )
        breadcrumb.pack(fill=tk.X, pady=(8, 0))

        heading = tk.Label(
            header, text="Let your hands do the talking.",
            bg=BG_MAIN, fg=TEXT_PRIMARY,
            font=("Georgia", 22, "bold"), anchor="w"
        )
        heading.pack(fill=tk.X, pady=(4, 0))

        sub = tk.Label(
            header,
            text="Turn sign language into words, one conversation at a time.",
            bg=BG_MAIN, fg=TEXT_SECONDARY,
            font=("Arial", 11), anchor="w"
        )
        sub.pack(fill=tk.X, pady=(4, 0))

    # ──────────────────────── CAMERA PANEL ─────────────────────────────────
    def _build_camera_panel(self):
        # Wrapper to hold camera + translation side by side
        self.content = tk.Frame(self, bg=BG_MAIN)
        self.content.pack(fill=tk.BOTH, expand=True, padx=30, pady=(10, 20))

        # Camera card
        self.cam_card = tk.Frame(self.content, bg=CARD_BG, highlightbackground=BORDER,
                                 highlightthickness=1, bd=0)
        self.cam_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # Camera card header
        cam_header = tk.Frame(self.cam_card, bg=CARD_BG, height=42)
        cam_header.pack(fill=tk.X, padx=18, pady=(14, 0))
        cam_header.pack_propagate(False)

        tk.Label(
            cam_header, text="CAMERA PREVIEW", bg=CARD_BG,
            fg=TEXT_PRIMARY, font=("Arial", 11, "bold"), anchor="w"
        ).pack(side=tk.LEFT)

        # Status badge
        self.status_frame = tk.Frame(cam_header, bg="#F3F4F8", height=24)
        self.status_frame.pack(side=tk.RIGHT, pady=4)

        self.status_dot = tk.Canvas(self.status_frame, width=8, height=8,
                                     bg="#F3F4F8", highlightthickness=0)
        self.status_dot.pack(side=tk.LEFT, padx=(8, 4), pady=8)
        self.status_dot.create_oval(1, 1, 7, 7, fill=STATUS_WAIT, outline="")

        self.status_label = tk.Label(
            self.status_frame, text="Camera off", bg="#F3F4F8",
            fg=TEXT_SECONDARY, font=("Arial", 9)
        )
        self.status_label.pack(side=tk.LEFT, padx=(0, 10), pady=4)

        # ── Privacy divider + Controls bar ──
        # Packed BEFORE the expanding camera area (side=BOTTOM) so they always
        # keep their full size and are never squeezed by the video.
        tk.Frame(self.cam_card, bg=DIVIDER, height=1).pack(
            side=tk.BOTTOM, fill=tk.X, padx=18)

        ctrl_bar = tk.Frame(self.cam_card, bg=CARD_BG, height=52)
        ctrl_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=(0, 14))
        ctrl_bar.pack_propagate(False)

        # ── Camera canvas (dark area) ──
        # Fixed small requested size + pack_propagate(False): the video image
        # can no longer force this frame to grow; it just fills the leftover space.
        self.cam_canvas_frame = tk.Frame(self.cam_card, bg=DARK_BG, width=200, height=200)
        self.cam_canvas_frame.pack(fill=tk.BOTH, expand=True, padx=14, pady=(10, 10))
        self.cam_canvas_frame.pack_propagate(False)

        self.cam_label = tk.Label(self.cam_canvas_frame, bg=DARK_BG)
        self.cam_label.pack(fill=tk.BOTH, expand=True)

        # Placeholder text (shown when camera is off)
        self.placeholder_frame = tk.Frame(self.cam_label, bg=DARK_BG)
        self.placeholder_frame.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            self.placeholder_frame, text="📹", bg=DARK_BG,
            fg=TEXT_SECONDARY, font=("Segoe UI", 28)
        ).pack(pady=(0, 12))

        tk.Label(
            self.placeholder_frame,
            text="Your next conversation starts here.",
            bg=DARK_BG, fg=WHITE, font=("Arial", 14, "bold")
        ).pack()

        tk.Label(
            self.placeholder_frame,
            text="Enable your camera, then keep your hands in view.",
            bg=DARK_BG, fg=DARK_FG, font=("Arial", 10)
        ).pack(pady=(4, 20))

        tk.Label(
            self.placeholder_frame,
            text="🛡  Your camera stays private. Video is never stored.",
            bg=DARK_BG, fg="#A9B0C5", font=("Arial", 8)
        ).pack()

        # ── Controls (inside ctrl_bar) ──
        # Camera selector (decorative)
        selector = tk.Frame(ctrl_bar, bg=CARD_BG, highlightbackground=BORDER,
                            highlightthickness=1, height=36)
        selector.pack(side=tk.LEFT, pady=8)

        tk.Label(selector, text="📷  Built-in camera  ▾", bg=CARD_BG,
                 fg=TEXT_TERTIARY, font=("Arial", 10)).pack(padx=10, pady=6)

        # Mirror toggle
        mirror_frame = tk.Frame(ctrl_bar, bg=CARD_BG)
        mirror_frame.pack(side=tk.LEFT, padx=20, pady=8)

        tk.Label(mirror_frame, text="🪞", bg=CARD_BG, font=("Segoe UI", 11)).pack(side=tk.LEFT)
        tk.Label(mirror_frame, text="Mirror", bg=CARD_BG, fg=TEXT_SECONDARY,
                 font=("Arial", 10)).pack(side=tk.LEFT, padx=(4, 6))

        self.mirror_var = tk.BooleanVar(value=True)
        self.mirror_btn = tk.Frame(mirror_frame, bg=ACCENT, width=36, height=20,
                                    cursor="hand2")
        self.mirror_btn.pack(side=tk.LEFT)
        self.mirror_btn.pack_propagate(False)
        self.mirror_thumb = tk.Frame(self.mirror_btn, bg=WHITE, width=14, height=14)
        self.mirror_thumb.place(x=19, y=3)
        self.mirror_btn.bind("<Button-1>", self._toggle_mirror)

        # Enable / Disable camera button
        self.cam_btn = tk.Frame(ctrl_bar, bg=ACCENT, height=38, cursor="hand2")
        self.cam_btn.pack(side=tk.RIGHT, pady=7)

        self.cam_btn_text = tk.Label(
            self.cam_btn, text="  📷  Enable camera  ", bg=ACCENT,
            fg=WHITE, font=("Arial", 11, "bold")
        )
        self.cam_btn_text.pack(padx=16, pady=8)
        self.cam_btn.bind("<Button-1>", self._toggle_camera)
        self.cam_btn_text.bind("<Button-1>", self._toggle_camera)

    # ──────────────────────── TRANSLATION PANEL ────────────────────────────
    def _build_translation_panel(self):
        self.trans_card = tk.Frame(self.content, bg=CARD_BG, width=340,
                                   highlightbackground=BORDER, highlightthickness=1, bd=0)
        self.trans_card.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        self.trans_card.pack_propagate(False)

        # Header
        trans_header = tk.Frame(self.trans_card, bg=CARD_BG, height=50)
        trans_header.pack(fill=tk.X, padx=18, pady=(14, 0))
        trans_header.pack_propagate(False)

        tk.Label(
            trans_header, text="LIVE TRANSLATION", bg=CARD_BG,
            fg=TEXT_PRIMARY, font=("Arial", 11, "bold"), anchor="w"
        ).pack(side=tk.LEFT)

        # Waiting indicator
        self.trans_status_frame = tk.Frame(trans_header, bg=CARD_BG)
        self.trans_status_frame.pack(side=tk.RIGHT)

        self.trans_dot = tk.Canvas(self.trans_status_frame, width=8, height=8,
                                    bg=CARD_BG, highlightthickness=0)
        self.trans_dot.pack(side=tk.LEFT, padx=(0, 4))
        self.trans_dot.create_oval(1, 1, 7, 7, fill=STATUS_WAIT, outline="")

        self.trans_status_lbl = tk.Label(
            self.trans_status_frame, text="Waiting", bg=CARD_BG,
            fg=TEXT_SECONDARY, font=("Arial", 9)
        )
        self.trans_status_lbl.pack(side=tk.LEFT)

        # Divider
        tk.Frame(self.trans_card, bg=DIVIDER, height=1).pack(fill=tk.X, pady=(10, 0))

        # Output language
        lang_frame = tk.Frame(self.trans_card, bg=CARD_BG)
        lang_frame.pack(fill=tk.X, padx=18, pady=(10, 0))

        tk.Label(
            lang_frame, text="OUTPUT LANGUAGE", bg=CARD_BG,
            fg=TEXT_SECONDARY, font=("Arial", 7, "bold"), anchor="w"
        ).pack(fill=tk.X)

        lang_row = tk.Frame(lang_frame, bg=CARD_BG)
        lang_row.pack(fill=tk.X, pady=(2, 0))

        tk.Label(
            lang_row, text="English", bg=CARD_BG,
            fg=TEXT_PRIMARY, font=("Arial", 12, "bold"), anchor="w"
        ).pack(side=tk.LEFT)

        type_badge = tk.Frame(lang_row, bg="#F4F4F9")
        type_badge.pack(side=tk.RIGHT)
        tk.Label(type_badge, text="Aa", bg="#F4F4F9", fg=ACCENT,
                 font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=(8, 2), pady=4)
        tk.Label(type_badge, text="Text", bg="#F4F4F9", fg=TEXT_SECONDARY,
                 font=("Arial", 8)).pack(side=tk.LEFT, padx=(0, 8), pady=4)

        # ── Translation output area ──
        self.trans_output = tk.Frame(self.trans_card, bg=PANEL_BG, height=180)
        self.trans_output.pack(fill=tk.X, padx=18, pady=(10, 0))
        self.trans_output.pack_propagate(False)

        # Placeholder (shown when no translation yet)
        self.trans_placeholder = tk.Frame(self.trans_output, bg=PANEL_BG)
        self.trans_placeholder.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            self.trans_placeholder, text="💬", bg=PANEL_BG,
            font=("Segoe UI", 22)
        ).pack(pady=(0, 8))

        tk.Label(
            self.trans_placeholder, text="A space for your words.",
            bg=PANEL_BG, fg=TEXT_TERTIARY, font=("Georgia", 13)
        ).pack()

        tk.Label(
            self.trans_placeholder,
            text="Start your camera and sign a phrase.\nYour translation will appear here.",
            bg=PANEL_BG, fg=TEXT_SECONDARY, font=("Arial", 9), justify=tk.CENTER
        ).pack(pady=(4, 0))

        # Live sign label (shown when camera is on)
        self.sign_label = tk.Label(
            self.trans_output, text="", bg=PANEL_BG,
            fg=ACCENT, font=("Georgia", 20, "bold"), anchor="center"
        )

        self.confidence_label = tk.Label(
            self.trans_output, text="", bg=PANEL_BG,
            fg=TEXT_SECONDARY, font=("Arial", 11), anchor="center"
        )

        # ── Transcript area ──
        # Divider
        tk.Frame(self.trans_card, bg=DIVIDER, height=1).pack(fill=tk.X, padx=18, pady=(10, 0))

        # Word count + actions
        transcript_bar = tk.Frame(self.trans_card, bg=CARD_BG, height=30)
        transcript_bar.pack(fill=tk.X, padx=18, pady=(6, 0))
        transcript_bar.pack_propagate(False)

        self.word_count_lbl = tk.Label(
            transcript_bar, text="0 words", bg=CARD_BG,
            fg=TEXT_SECONDARY, font=("Arial", 9), anchor="w"
        )
        self.word_count_lbl.pack(side=tk.LEFT)

        # Speak button
        speak_btn = tk.Label(
            transcript_bar, text="🔊", bg=CARD_BG,
            font=("Segoe UI", 12), cursor="hand2"
        )
        speak_btn.pack(side=tk.RIGHT, padx=(4, 0))
        speak_btn.bind("<Button-1>", self._speak_transcript)

        # Copy button
        copy_btn = tk.Label(
            transcript_bar, text="📋", bg=CARD_BG,
            font=("Segoe UI", 12), cursor="hand2"
        )
        copy_btn.pack(side=tk.RIGHT, padx=(4, 0))
        copy_btn.bind("<Button-1>", self._copy_transcript)

        # Transcript text area
        self.transcript_text = tk.Text(
            self.trans_card, bg=CARD_BG, fg=TEXT_PRIMARY,
            font=("Arial", 11), wrap=tk.WORD, height=6,
            bd=0, highlightthickness=0, state=tk.DISABLED
        )
        self.transcript_text.pack(fill=tk.BOTH, expand=True, padx=18, pady=(4, 0))

        # Spacer
        spacer = tk.Frame(self.trans_card, bg=CARD_BG)
        spacer.pack(fill=tk.BOTH, expand=True)

        # Footer
        tk.Label(
            self.trans_card,
            text="Your conversation, at your own pace.",
            bg=CARD_BG, fg=TEXT_SECONDARY, font=("Arial", 8)
        ).pack(pady=(0, 14))

    # ══════════════════════════════════════════════════════════════════════
    #  Camera / Recognition logic
    # ══════════════════════════════════════════════════════════════════════
    def _toggle_camera(self, event=None):
        if self.camera_on:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        if not self.cap.isOpened():
            print("[error] Cannot open camera")
            return

        self.detector = HandDetector()
        self.camera_on = True
        self.history.clear()
        self.last_spoken = ""

        # Update UI state
        self.cam_btn_text.config(text="  ⏹  Disable camera  ")
        self.status_label.config(text="Camera on")
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 7, 7, fill=STATUS_ACTIVE, outline="")

        self.trans_status_lbl.config(text="Listening")
        self.trans_dot.delete("all")
        self.trans_dot.create_oval(1, 1, 7, 7, fill=STATUS_ACTIVE, outline="")

        self.placeholder_frame.place_forget()

        # Show live sign labels
        self.trans_placeholder.place_forget()
        self.sign_label.place(relx=0.5, rely=0.38, anchor="center")
        self.confidence_label.place(relx=0.5, rely=0.65, anchor="center")

        # Start frame loop
        self._update_frame()

    def _stop_camera(self):
        self.camera_on = False

        if self.cap:
            self.cap.release()
            self.cap = None
        if self.detector:
            self.detector.close()
            self.detector = None

        # Update UI
        self.cam_btn_text.config(text="  📷  Enable camera  ")
        self.status_label.config(text="Camera off")
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 7, 7, fill=STATUS_WAIT, outline="")

        self.trans_status_lbl.config(text="Waiting")
        self.trans_dot.delete("all")
        self.trans_dot.create_oval(1, 1, 7, 7, fill=STATUS_WAIT, outline="")

        self.placeholder_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Hide sign labels, show placeholder
        self.sign_label.place_forget()
        self.confidence_label.place_forget()
        self.trans_placeholder.place(relx=0.5, rely=0.5, anchor="center")

        # Clear canvas
        self.cam_label.config(image="")

    def _update_frame(self):
        if not self.camera_on or not self.cap:
            return

        ok, frame = self.cap.read()
        if not ok:
            self._stop_camera()
            return

        if self.mirror_on:
            frame = cv2.flip(frame, 1)

        landmarks = None
        if self.detector:
            landmarks = self.detector.detect(frame)

        sign_text = "No Hand"
        confidence = 0.0
        color = (0, 0, 255)  # red for no hand

        if landmarks:

            if self.model is not None:
                features = extract_features(landmarks).reshape(1, -1)
                probs = self.model.predict_proba(features)[0]
                best = probs.argmax()
                label, conf = self.model.classes_[best], probs[best]

                self.history.append(label if conf >= CONFIDENCE_THRESHOLD else "unsure")
                smoothed = Counter(self.history).most_common(1)[0][0]

                sign_text = smoothed
                confidence = conf

                if smoothed not in ("unsure", "none", "No Hand"):
                    color = (0, 255, 0)
                    # Text-to-speech
                    if smoothed != self.last_spoken:
                        threading.Thread(target=speak, args=(smoothed,), daemon=True).start()
                        self.last_spoken = smoothed
                        self._append_word(smoothed)
                else:
                    color = (0, 200, 255)
            else:
                sign_text = "Model not loaded"
                color = (0, 200, 255)
        else:
            self.history.clear()
            self.last_spoken = ""

        # Convert frame to tkinter image, scaled to fit the preview area
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        box_w = self.cam_canvas_frame.winfo_width()
        box_h = self.cam_canvas_frame.winfo_height()
        if box_w > 10 and box_h > 10:
            fh, fw = frame_rgb.shape[:2]
            scale = min(box_w / fw, box_h / fh)
            new_w, new_h = max(1, int(fw * scale)), max(1, int(fh * scale))
            frame_rgb = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        img = Image.fromarray(frame_rgb)

        imgtk = ImageTk.PhotoImage(image=img)
        self.cam_label.imgtk = imgtk
        self.cam_label.config(image=imgtk)

        # Update translation panel
        if sign_text not in ("unsure", "none", "No Hand", "Model not loaded"):
            self.sign_label.config(text=sign_text, fg=ACCENT)
            self.confidence_label.config(text=f"Confidence: {confidence:.0%}")
        elif sign_text == "No Hand":
            self.sign_label.config(text="No hand detected", fg=TEXT_SECONDARY)
            self.confidence_label.config(text="Show your hand to the camera")
        else:
            self.sign_label.config(text=sign_text, fg=TEXT_SECONDARY)
            self.confidence_label.config(text=f"Confidence: {confidence:.0%}")

        # Schedule next frame (~30 fps)
        if self.camera_on:
            self.after(33, self._update_frame)

    def _append_word(self, word):
        """Add a recognised word to the transcript."""
        self.transcript_words.append(word)
        self.word_count = len(self.transcript_words)
        self.word_count_lbl.config(text=f"{self.word_count} words")

        self.transcript_text.config(state=tk.NORMAL)
        self.transcript_text.delete("1.0", tk.END)
        self.transcript_text.insert(tk.END, " ".join(self.transcript_words))
        self.transcript_text.see(tk.END)
        self.transcript_text.config(state=tk.DISABLED)

    # ──────────────── mirror toggle ────────────────
    def _toggle_mirror(self, event=None):
        self.mirror_on = not self.mirror_on
        if self.mirror_on:
            self.mirror_btn.config(bg=ACCENT)
            self.mirror_thumb.place(x=19, y=3)
        else:
            self.mirror_btn.config(bg="#A3A9BA")
            self.mirror_thumb.place(x=3, y=3)

    # ──────────────── copy & speak ─────────────────
    def _copy_transcript(self, event=None):
        text = " ".join(self.transcript_words)
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            # Brief visual feedback
            self.word_count_lbl.config(text="Copied!")
            self.after(1500, lambda: self.word_count_lbl.config(
                text=f"{self.word_count} words"))

    def _speak_transcript(self, event=None):
        text = " ".join(self.transcript_words)
        if text:
            threading.Thread(target=speak, args=(text,), daemon=True).start()

    # ──────────────── cleanup ──────────────────────
    def _on_close(self):
        self._running = False
        self._stop_camera()
        self.destroy()


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = SignLanguageApp()
    app.mainloop()