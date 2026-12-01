lazy from collections import deque,Counter
lazy import cv2
lazy import joblib
lazy from hand_util import HandDetector, draw_landmarks, extract_features
lazy import win32com.client as w

speaker = w.Dispatch("Sapi.SpVoice")

CONFIDENCE_THRESHOLD= 0.7
SMOOTHING_FRAMES = 10

model = joblib.load("model\\sign_model.joblib")

detector = HandDetector()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

history = deque(maxlen=SMOOTHING_FRAMES)

last_spoken =""

while cap.isOpened():

    ok,frame = cap.read()

    if not ok:
        break

    frame = cv2.flip(frame,1)

    landmarks = detector.detect(frame)

    if landmarks:
        
        features = extract_features(landmarks).reshape(1,-1)

        probs = model.predict_proba(features)[0]

        best = probs.argmax()

        label,conf = model.classes_[best], probs[best]

        history.append(label if conf >= CONFIDENCE_THRESHOLD else "unsure")

        smoothed = Counter(history).most_common(1)[0][0]

        text = f"{smoothed} {conf:.0%}"

        color = (0, 255, 0) if smoothed not in ("unsure", "none") else (0, 200, 255)

        if smoothed not in ("unsure", "none", "No Hand"):
            if smoothed != last_spoken:
                speaker.speak(smoothed, 1)
                last_spoken = smoothed

    else:
        history.clear()
        last_spoken = ""
        text, color = "No Hand", (0,0,255)

    cv2.putText(frame, text, (10,45), cv2.FONT_HERSHEY_COMPLEX, 1.2, color, 3)

    cv2.imshow("Sign Recognition", frame)


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()