import cv2
import mediapipe as mp
import numpy as np
import pygame

# ---------- SOUND SETUP ----------
pygame.mixer.init()
pygame.mixer.music.load("sounds/alarm.mp3")
alarm_playing = False

# ---------- MEDIAPIPE SETUP ----------
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

detector = FaceLandmarker.create_from_options(options)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_ratio(landmarks, eye):
    p1 = np.array([landmarks[eye[0]].x, landmarks[eye[0]].y])
    p2 = np.array([landmarks[eye[1]].x, landmarks[eye[1]].y])
    p3 = np.array([landmarks[eye[2]].x, landmarks[eye[2]].y])
    p4 = np.array([landmarks[eye[3]].x, landmarks[eye[3]].y])
    p5 = np.array([landmarks[eye[4]].x, landmarks[eye[4]].y])
    p6 = np.array([landmarks[eye[5]].x, landmarks[eye[5]].y])

    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    return vertical / (2.0 * horizontal)

cap = cv2.VideoCapture(0)
sleep_frames = 0
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect_for_video(mp_image, frame_id)
    frame_id += 1

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        left = eye_ratio(landmarks, LEFT_EYE)
        right = eye_ratio(landmarks, RIGHT_EYE)
        ear = (left + right) / 2

        if ear < 0.20:
            sleep_frames += 1
        else:
            sleep_frames = 0
            pygame.mixer.music.stop()
            alarm_playing = False

        if sleep_frames > 15:
            cv2.putText(frame, "WAKE UP!", (50,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)

            if not alarm_playing:
                pygame.mixer.music.play()
                alarm_playing = True

    cv2.imshow("Sleep Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
