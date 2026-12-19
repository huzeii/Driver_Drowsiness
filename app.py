
import cv2
import time
import math
import platform

if platform.system() == "Windows":
    import winsound
else:
    winsound = None
import threading
from collections import deque
from datetime import datetime

import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================
# DRIVER MONITOR 3.1
# PREMIUM AUTOMOTIVE DASHBOARD
# =====================================

MODEL_PATH = "face_landmarker.task"

EAR_THRESHOLD = 0.21
EYE_CLOSED_SECONDS = 1.5

MAR_THRESHOLD = 0.62
YAWN_SECONDS = 1.2

NOD_THRESHOLD = 18
NOD_SECONDS = 1.0

ALERT_COOLDOWN = 2.0

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# =====================================
# HELPER FUNCTIONS
# =====================================

def distance(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def calculate_ear(points, ids):

    p = [points[i] for i in ids]

    horizontal = distance(p[0], p[3])

    if horizontal == 0:
        return 0

    return (
        distance(p[1], p[5]) +
        distance(p[2], p[4])
    ) / (2 * horizontal)


def play_alarm():

    def beep():

        try:
        if winsound:
    winsound.Beep(1000, 500)
            time.sleep(0.08)
      if winsound:
    winsound.Beep(1000, 500)

        except RuntimeError:
            pass

    threading.Thread(
        target=beep,
        daemon=True
    ).start()


def draw_text(
    frame,
    text,
    position,
    scale=0.6,
    color=(230, 230, 230),
    thickness=1
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_card(
    frame,
    x1,
    y1,
    x2,
    y2,
    title,
    value,
    status,
    color
):

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (28, 32, 42),
        -1
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y1 + 4),
        color,
        -1
    )

    draw_text(
        frame,
        title,
        (x1 + 15, y1 + 30),
        0.48,
        (170, 180, 195)
    )

    draw_text(
        frame,
        value,
        (x1 + 15, y1 + 70),
        0.9,
        (255, 255, 255)
    )

    draw_text(
        frame,
        status,
        (x1 + 15, y2 - 18),
        0.42,
        color
    )


# =====================================
# MAIN PROGRAM
# =====================================

def main():

    base = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    detector = vision.FaceLandmarker.create_from_options(
        options
    )

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Camera not detected.")

        detector.close()

        return

    # Timers

    eye_start = None
    yawn_start = None
    nod_start = None

    last_alarm = 0

    start_time = time.time()

    # Head calibration

    neutral_nose = None

    nose_history = deque(maxlen=20)

    # Alert history

    alerts = deque(maxlen=5)

    alert_count = 0

    timestamp_ms = 0

    print("DRIVER MONITOR 3.1 STARTED")

    print("Press Q to quit.")

    # =================================
    # VIDEO LOOP
    # =================================

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms += 33

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        status = "ACTIVE"

        status_color = (70, 190, 100)

        eye_value = None
        mouth_value = None
        head_value = None

        eye_status = "NORMAL"
        mouth_status = "NORMAL"
        head_status = "NORMAL"

        alert = None

        now = time.time()

        # =================================
        # FACE DETECTION
        # =================================

        if result.face_landmarks:

            face = result.face_landmarks[0]

            points = [
                (
                    int(p.x * width),
                    int(p.y * height)
                )
                for p in face
            ]

            # EYE DETECTION

            left_ear = calculate_ear(
                points,
                LEFT_EYE
            )

            right_ear = calculate_ear(
                points,
                RIGHT_EYE
            )

            eye_value = (
                left_ear + right_ear
            ) / 2

            # MOUTH DETECTION

            mouth_value = (
                distance(points[13], points[14]) /
                max(
                    1,
                    distance(points[78], points[308])
                )
            )

            # HEAD DETECTION

            nose_ratio = (
                face[1].y -
                (
                    face[33].y +
                    face[263].y
                ) / 2
            )

            nose_history.append(nose_ratio)

            if (
                neutral_nose is None
                and len(nose_history) == 20
            ):

                neutral_nose = float(
                    np.median(nose_history)
                )

            if neutral_nose is not None:

                head_value = (
                    nose_ratio - neutral_nose
                ) * 500

            # DRAW LANDMARKS

            for idx in (
                LEFT_EYE +
                RIGHT_EYE +
                [13, 14, 78, 308]
            ):

                cv2.circle(
                    frame,
                    points[idx],
                    2,
                    (0, 220, 255),
                    -1
                )

            # =================================
            # EYE MONITORING
            # =================================

            if eye_value < EAR_THRESHOLD:

                eye_status = "CLOSED"

                if eye_start is None:
                    eye_start = now

                elif (
                    now - eye_start
                    >= EYE_CLOSED_SECONDS
                ):

                    alert = "DROWSINESS DETECTED"

            else:

                eye_start = None

            # =================================
            # YAWN MONITORING
            # =================================

            if mouth_value > MAR_THRESHOLD:

                mouth_status = "OPEN"

                if yawn_start is None:
                    yawn_start = now

                elif (
                    now - yawn_start
                    >= YAWN_SECONDS
                ):

                    alert = alert or "YAWNING DETECTED"

            else:

                yawn_start = None

            # =================================
            # HEAD MONITORING
            # =================================

            if (
                head_value is not None
                and head_value > NOD_THRESHOLD
            ):

                head_status = "NODDING"

                if nod_start is None:
                    nod_start = now

                elif (
                    now - nod_start
                    >= NOD_SECONDS
                ):

                    alert = alert or "HEAD NOD DETECTED"

            else:

                nod_start = None

        else:

            status = "FACE NOT DETECTED"

            status_color = (0, 165, 255)

            eye_start = None
            yawn_start = None
            nod_start = None

        # =================================
        # ALERT MANAGEMENT
        # =================================

        if alert:

            status = alert

            status_color = (40, 40, 240)

            if now - last_alarm >= ALERT_COOLDOWN:

                alerts.appendleft(
                    datetime.now().strftime("%H:%M:%S")
                    + "  "
                    + alert
                )

                alert_count += 1

                play_alarm()

                last_alarm = now

        elif result.face_landmarks:

            if eye_status == "CLOSED":
                status = "CAUTION"

                status_color = (0, 190, 255)

            else:

                status = "ACTIVE"

                status_color = (70, 190, 100)

        # =================================
        # PREMIUM DASHBOARD
        # =================================

        dashboard = np.zeros_like(frame)

        dashboard[:] = (15, 18, 25)

        # Camera feed

        camera_width = int(width * 0.67)

        camera_height = height - 185

        resized = cv2.resize(
            frame,
            (camera_width, camera_height)
        )

        dashboard[
            75:75 + camera_height,
            0:camera_width
        ] = resized

        # HEADER

        draw_text(
            dashboard,
            "DRIVER MONITOR",
            (22, 38),
            0.85,
            (255, 255, 255),
            2
        )

        draw_text(
            dashboard,
            "SYSTEM 3.1",
            (width - 160, 35),
            0.48,
            (0, 210, 255)
        )

        # STATUS BAR

        cv2.rectangle(
            dashboard,
            (camera_width + 12, 75),
            (width - 12, 145),
            (28, 32, 42),
            -1
        )

        cv2.rectangle(
            dashboard,
            (camera_width + 12, 75),
            (camera_width + 18, 145),
            status_color,
            -1
        )

        draw_text(
            dashboard,
            "DRIVER STATUS",
            (camera_width + 30, 102),
            0.43,
            (170, 180, 195)
        )

        draw_text(
            dashboard,
            status,
            (camera_width + 30, 130),
            0.55,
            status_color
        )

        # MONITORING CARDS

        card_x = camera_width + 12

        card_width = width - card_x - 12

        card_gap = 12

        card_height = 105

        card_y = 160

        draw_card(
            dashboard,
            card_x,
            card_y,
            width - 12,
            card_y + card_height,
            "EYE MONITOR",
            (
                f"{eye_value:.2f}"
                if eye_value is not None
                else "--"
            ),
            eye_status,
            (
                (70, 190, 100)
                if eye_status == "NORMAL"
                else (0, 190, 255)
            )
        )

        card_y += card_height + card_gap

        draw_card(
            dashboard,
            card_x,
            card_y,
            width - 12,
            card_y + card_height,
            "MOUTH MONITOR",
            (
                f"{mouth_value:.2f}"
                if mouth_value is not None
                else "--"
            ),
            mouth_status,
            (
                (70, 190, 100)
                if mouth_status == "NORMAL"
                else (0, 190, 255)
            )
        )

        card_y += card_height + card_gap

        draw_card(
            dashboard,
            card_x,
            card_y,
            width - 12,
            card_y + card_height,
            "HEAD MONITOR",
            (
                f"{head_value:.1f}"
                if head_value is not None
                else "--"
            ),
            head_status,
            (
                (70, 190, 100)
                if head_status == "NORMAL"
                else (0, 190, 255)
            )
        )

        # =================================
        # SESSION INFORMATION
        # =================================

        elapsed = int(time.time() - start_time)

        minutes = elapsed // 60

        seconds = elapsed % 60

        cv2.rectangle(
            dashboard,
            (0, height - 100),
            (width, height),
            (25, 29, 38),
            -1
        )

        draw_text(
            dashboard,
            "SESSION",
            (20, height - 65),
            0.42,
            (150, 160, 175)
        )

        draw_text(
            dashboard,
            f"{minutes:02d}:{seconds:02d}",
            (20, height - 30),
            0.65,
            (255, 255, 255)
        )

        draw_text(
            dashboard,
            "TOTAL ALERTS",
            (200, height - 65),
            0.42,
            (150, 160, 175)
        )

        draw_text(
            dashboard,
            str(alert_count),
            (200, height - 30),
            0.65,
            (0, 210, 255)
        )

        # ALERT HISTORY

        draw_text(
            dashboard,
            "RECENT ALERTS",
            (400, height - 65),
            0.42,
            (150, 160, 175)
        )

        if alerts:

            draw_text(
                dashboard,
                alerts[0][:48],
                (400, height - 30),
                0.40,
                (255, 255, 255)
            )

        else:

            draw_text(
                dashboard,
                "NO ALERTS",
                (400, height - 30),
                0.45,
                (70, 190, 100)
            )

        # =================================
        # DISPLAY
        # =================================

        cv2.imshow(
            "DRIVER MONITOR 3.1",
            dashboard
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # =================================
    # CLEANUP
    # =================================

    camera.release()

    detector.close()

    cv2.destroyAllWindows()

    print("DRIVER MONITOR 3.1 CLOSED")


if __name__ == "__main__":
    main()
