lazy import time
lazy import cv2
lazy import numpy as np
lazy import mediapipe as mp
lazy from mediapipe.tasks import python
lazy from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm edge
]

def draw_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x*w),int(lm.y*h)) for lm in hand_landmarks]

    for a,b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
    for p in points:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)

class HandDetector:
    def __init__(self):
        options = vision.HandLandmarkerOptions(

            base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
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
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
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
    pts = np.array([[lm.x,lm.y,lm.z] for lm in landmarks], dtype=np.float32)
    pts -= pts[0]
    scale = np.abs(pts[:,0:2]).max()
    if scale > 0:
        pts /= scale
    return pts.flatten()


if __name__ == "__main__":

    detector= HandDetector()
    cam = cv2.VideoCapture(0)

    while (cam.isOpened()):
        ret,frame = cam.read()
        if (not ret):
            break

        frame = cv2.flip(frame, 1)
        
        landmarks = detector.detect(frame)

        if landmarks:
            draw_landmarks(frame,landmarks)

        cv2.imshow("Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    detector.close()