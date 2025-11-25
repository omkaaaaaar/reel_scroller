import cv2
import mediapipe as mp
import pyautogui
import time

# Mediapipe Setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# Scroll Logic
last_direction = None
cooldown_time = 0.4
last_trigger_time = 0

# Define center box (relative to frame)
BOX_W_RATIO = 0.4
BOX_H_RATIO = 0.45

def get_head_y(landmarks, h, w):
    """Use forehead region (NOT nose) for stable Y detection"""
    indices = [10, 338, 297, 332, 284]    # forehead cluster
    ys = [landmarks[i].y * h for i in indices]
    return sum(ys) / len(ys)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found!")
    exit()

prev_y = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # Draw center detection box
    box_w = int(w * BOX_W_RATIO)
    box_h = int(h * BOX_H_RATIO)
    box_x1 = (w - box_w) // 2
    box_y1 = (h - box_h) // 2
    box_x2 = box_x1 + box_w
    box_y2 = box_y1 + box_h

    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 255), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        face = result.multi_face_landmarks[0]
        lm = face.landmark

        # Calculate average forehead Y
        head_y = get_head_y(lm, h, w)

        # Get face bounding box to check if inside center region
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        fx1, fy1 = min(xs), min(ys)
        fx2, fy2 = max(xs), max(ys)

        face_center_x = int((fx1 + fx2) / 2)
        face_center_y = int((fy1 + fy2) / 2)

        # Draw a face mask (simple bounding box)
        cv2.rectangle(frame, (int(fx1), int(fy1)), (int(fx2), int(fy2)), (255, 0, 0), 2)
        cv2.circle(frame, (face_center_x, face_center_y), 5, (0, 128, 255), -1)

        # Only trigger scroll if face center is inside middle box
        inside_box = box_x1 < face_center_x < box_x2 and box_y1 < face_center_y < box_y2

        if prev_y is not None and inside_box:
            dy = head_y - prev_y

            now = time.time()
            if now - last_trigger_time > cooldown_time:

                if dy > 15:      # Head moving downward
                    pyautogui.press("up")
                    last_trigger_time = now
                    last_direction = "down"

                elif dy < -15:   # Head moving upward
                    pyautogui.press("down")
                    last_trigger_time = now
                    last_direction = "up"

        prev_y = head_y

    cv2.imshow("Head Scroll Control", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
