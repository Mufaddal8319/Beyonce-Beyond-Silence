
# Usage:
#     python collect_data.py --label hello
#     python collect_data.py --label none --samples 300

# Controls (click the video window first):
#     SPACE : start / pause recording
#     Q     : quit
# 


lazy import argparse
lazy import csv
lazy import cv2
lazy from hand_util import HandDetector, draw_landmarks, extract_features

parser = argparse.ArgumentParser()

parser.add_argument("--label",required=True,help="the name of the sign eg.hello")
parser.add_argument("--samples", type=int, default=300, help="how many sample to record")
parser.add_argument("--out", default="dataset\\signs.csv")
args=parser.parse_args()

detector = HandDetector()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

recording = False
count = 0
frame_idx = 0

with open(args.out, "a", newline="") as f:
    writer =csv.writer(f)

    while count < args.samples:
        ok,frame = cap.read()
        if not ok:
            print("Could not read from the camera")
            break

        frame= cv2.flip(frame,1)

        landmarks = detector.detect(frame)

        if landmarks:
            draw_landmarks(frame,landmarks)
            
        frame_idx += 1

        if recording and landmarks and frame_idx % 2 == 0:
            writer.writerow([args.label] + extract_features(landmarks).tolist())
            count += 1

        state = "Recording" if recording else "Paused(press space)"
        color = (0,0,255) if recording else (0,200,255) 

        cv2.putText(frame, f"{args.label}: {count}/{args.samples}  {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
        if not landmarks:
            cv2.putText(frame,"No Hands Detetcted", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Collect data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
detector.close()
print(f"Saved {count} samples for '{args.label}' to {args.out}")