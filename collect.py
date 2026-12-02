import cv2, mediapipe as mp, numpy as np, csv, sys

label = sys.argv[1]  # e.g. python collect.py A
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)
rows = []

def features(landmarks):
    pts = np.array([[p.x, p.y, p.z] for p in landmarks])
    pts = pts - pts[0]                       # move wrist to origin
    pts = pts / (np.max(np.abs(pts)) + 1e-6) # scale-invariant
    return pts.flatten().tolist()

while len(rows) < 300:
    ok, frame = cap.read()
    if not ok:
        break
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        rows.append(features(res.multi_hand_landmarks[0].landmark) + [label])
    cv2.putText(frame, f"{label}: {len(rows)}/300", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collect", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release(); cv2.destroyAllWindows()
with open("data.csv", "a", newline="") as f:
    csv.writer(f).writerows(rows)
print(f"Saved {len(rows)} samples for {label}")