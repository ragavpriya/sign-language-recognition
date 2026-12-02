import cv2, mediapipe as mp, numpy as np, joblib

model = joblib.load("sign_model.pkl")
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

def features(landmarks):
    pts = np.array([[p.x, p.y, p.z] for p in landmarks])
    pts = pts - pts[0]
    pts = pts / (np.max(np.abs(pts)) + 1e-6)
    return pts.flatten().reshape(1, -1)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        letter = model.predict(features(lm.landmark))[0]
        cv2.putText(frame, f"Sign: {letter}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imshow("Sign Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release(); cv2.destroyAllWindows()