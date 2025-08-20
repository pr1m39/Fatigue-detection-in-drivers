import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist
from threading import Thread
import imutils
import playsound
import time
from datetime import datetime
import pygame

pygame.init()
pygame.mixer.init()

def log_alarm(event):
    """Logs alarm events with timestamp into a daily log file."""
    log_filename = f"alarm_log_{datetime.now().strftime('%Y-%m-%d')}.txt"
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_filename, "a") as file:
        file.write(f"{timestamp} - {event}\n")

def sound_alarm(path, event_type):
    global alarm_status, alarm_status2, saying

    if event_type == "DROWSINESS" and alarm_status:
        print('Playing drowsiness alarm...')
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        alarm_status = False
        log_alarm("DROWSINESS ALERT")

    if event_type == "YAWN" and alarm_status2 and not saying:
        print('Playing yawn alert...')
        saying = True
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        saying = False
        alarm_status2 = False
        log_alarm("YAWN ALERT")

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def lip_distance(shape):
    top_lip = np.concatenate((shape[50:53], shape[61:64]))
    low_lip = np.concatenate((shape[56:59], shape[65:68]))
    return abs(np.mean(top_lip, axis=0)[1] - np.mean(low_lip, axis=0)[1])

def final_ear(shape):
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    leftEye = shape[lStart:lEnd]
    rightEye = shape[rStart:rEnd]

    leftEAR = eye_aspect_ratio(leftEye)
    rightEAR = eye_aspect_ratio(rightEye)

    return (leftEAR + rightEAR) / 2.0, leftEye, rightEye

# Constants and Variables
EYE_AR_THRESH = 0.3
EYE_AR_CONSEC_FRAMES = 30
YAWN_THRESH = 11
alarm_status = False
alarm_status2 = False
saying = False
COUNTER = 0

print("-> Loading Dlib detector...")
dlib_detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')

print("-> Starting Video Stream")
vs = cv2.VideoCapture(0)
time.sleep(1.0)

while True:
    ret, frame = vs.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    dlib_faces = dlib_detector(gray)

    awake_message = True  

    for rect in dlib_faces:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        ear, leftEye, rightEye = final_ear(shape)
        distance = lip_distance(shape)

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        lip = shape[48:60]

        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [lip], -1, (0, 255, 0), 1)

        if ear < EYE_AR_THRESH:
            COUNTER += 1
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                if not alarm_status:
                    alarm_status = True
                    t = Thread(target=sound_alarm, args=("alert.wav", "DROWSINESS"))
                    t.daemon = True
                    t.start()

                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                awake_message = False  
        else:
            COUNTER = 0
            alarm_status = False

            if awake_message:
                cv2.putText(frame, "The driver is awake", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if distance > YAWN_THRESH:
            cv2.putText(frame, "YAWN ALERT!", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if not alarm_status2 and not saying:
                alarm_status2 = True
                t = Thread(target=sound_alarm, args=("alert.wav", "YAWN"))
                t.daemon = True
                t.start()
        else:
            alarm_status2 = False

        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"YAWN: {distance:.2f}", (300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Display current time
    (h, w) = frame.shape[:2]    
    current_time = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"Time: {current_time}", (10, h -10),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.namedWindow("Frame", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Frame", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

vs.release()
cv2.destroyAllWindows()