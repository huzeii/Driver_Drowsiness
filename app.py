import cv2
import time
import math
import threading
import streamlit as st
import mediapipe as mp
import numpy as np

from collections import deque
from datetime import datetime
from pathlib import Path

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# DRIVER MONITOR 3.1 - STREAMLIT EDITION
# ==========================================

MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

EAR_THRESHOLD = 0.21
EYE_CLOSED_SECONDS = 1.5

MAR_THRESHOLD = 0.62
YAWN_SECONDS = 1.2

NOD_THRESHOLD = 18
NOD_SECONDS = 1.0

ALERT_COOLDOWN = 2.0

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# ==========================================
# HELPER FUNCTIONS
# ==========================================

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


# ==========================================
# VIDEO PROCESSOR
# ==========================================

class DriverMonitor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        # Detection timers
        self.eye_start = None
        self.yawn_start = None
        self.nod_start = None

        self.last_alarm = 0

        # Session
        self.start_time = time.time()
        self.alert_count = 0

        # Head calibration
        self.neutral_nose = None
        self.nose_history = deque(maxlen=20)

        # Alert history
        self.alerts = deque(maxlen=5)

        # MediaPipe timestamp
        self.timestamp_ms = 0
        self.monotonic_start = time.monotonic()

        # Dashboard values
        self.status = "WAITING"
        self.eye_value = None
        self.mouth_value = None
        self.head_value = None

        self.eye_status = "NORMAL"
        self.mouth_status = "NORMAL"
        self.head_status = "NORMAL"

        # Create Face Landmarker
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "face_landmarker.task not found."
            )

        base = python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1
        )

        self.detector = (
            vision.FaceLandmarker.create_from_options(options)
        )

    # ======================================
    # PROCESS CAMERA FRAME
    # ======================================

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        image = cv2.flip(image, 1)

        height, width = image.shape[:2]

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        self.timestamp_ms = max(
            self.timestamp_ms + 1,
            int(
                (time.monotonic() - self.monotonic_start)
                * 1000
            )
        )

        result = self.detector.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        now = time.time()

        status = "ACTIVE"

        eye_value = None
        mouth_value = None
        head_value = None

        eye_status = "NORMAL"
        mouth_status = "NORMAL"
        head_status = "NORMAL"

        alert = None

        # ==================================
        # FACE DETECTION
        # ==================================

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

            self.nose_history.append(nose_ratio)

            if (
                self.neutral_nose is None
                and len(self.nose_history) == 20
            ):

                self.neutral_nose = float(
                    np.median(self.nose_history)
                )

            if self.neutral_nose is not None:

                head_value = (
                    nose_ratio - self.neutral_nose
                ) * 500

            # DRAW LANDMARKS

            for idx in (
                LEFT_EYE +
                RIGHT_EYE +
                [13, 14, 78, 308]
            ):

                cv2.circle(
                    image,
                    points[idx],
                    2,
                    (0, 220, 255),
                    -1
                )

            # ==================================
            # EYE MONITORING
            # ==================================

            if eye_value < EAR_THRESHOLD:

                eye_status = "CLOSED"

                if self.eye_start is None:

                    self.eye_start = now

                elif (
                    now - self.eye_start
                    >= EYE_CLOSED_SECONDS
                ):

                    alert = "DROWSINESS DETECTED"

            else:

                self.eye_start = None

            # ==================================
            # YAWN MONITORING
            # ==================================

            if mouth_value > MAR_THRESHOLD:

                mouth_status = "OPEN"

                if self.yawn_start is None:

                    self.yawn_start = now

                elif (
                    now - self.yawn_start
                    >= YAWN_SECONDS
                ):

                    alert = alert or "YAWNING DETECTED"

            else:

                self.yawn_start = None

            # ==================================
            # HEAD MONITORING
            # ==================================

            if (
                head_value is not None
                and head_value > NOD_THRESHOLD
            ):

                head_status = "NODDING"

                if self.nod_start is None:

                    self.nod_start = now

                elif (
                    now - self.nod_start
                    >= NOD_SECONDS
                ):

                    alert = alert or "HEAD NOD DETECTED"

            else:

                self.nod_start = None

        else:

            status = "FACE NOT DETECTED"

            self.eye_start = None
            self.yawn_start = None
            self.nod_start = None

        # ==================================
        # ALERT MANAGEMENT
        # ==================================

        if alert:

            status = alert

            if now - self.last_alarm >= ALERT_COOLDOWN:

                alert_message = (
                    datetime.now().strftime("%H:%M:%S")
                    + "  "
                    + alert
                )

                self.alerts.appendleft(alert_message)

                self.alert_count += 1

                self.last_alarm = now

        elif result.face_landmarks:

            if eye_status == "CLOSED":

                status = "CAUTION"

            else:

                status = "ACTIVE"

        # ==================================
        # CAMERA DASHBOARD
        # ==================================

        overlay = image.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (width, 85),
            (15, 18, 25),
            -1
        )

        image = cv2.addWeighted(
            overlay,
            0.85,
            image,
            0.15,
            0
        )

        if "DETECTED" in status:

            status_color = (40, 40, 240)

        elif status in (
            "CAUTION",
            "FACE NOT DETECTED"
        ):

            status_color = (0, 190, 255)

        else:

            status_color = (70, 190, 100)

        cv2.putText(
            image,
            "DRIVER MONITOR  |  SYSTEM 3.1",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            status,
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        # ==================================
        # UPDATE DASHBOARD DATA
        # ==================================

        with self.lock:

            self.status = status

            self.eye_value = eye_value
            self.mouth_value = mouth_value
            self.head_value = head_value

            self.eye_status = eye_status
            self.mouth_status = mouth_status
            self.head_status = head_status

        return av_frame(image)

    # ======================================
    # GET DASHBOARD DATA
    # ======================================

    def get_data(self):

        with self.lock:

            return {
                "status": self.status,

                "eye_value": self.eye_value,
                "mouth_value": self.mouth_value,
                "head_value": self.head_value,

                "eye_status": self.eye_status,
                "mouth_status": self.mouth_status,
                "head_status": self.head_status,

                "alert_count": self.alert_count,

                "alerts": list(self.alerts),

                "elapsed": int(
                    time.time() - self.start_time
                )
            }


def av_frame(image):

    import av

    return av.VideoFrame.from_ndarray(
        image,
        format="bgr24"
    )


# ==========================================
# STREAMLIT INTERFACE
# ==========================================

st.set_page_config(
    page_title="Driver Monitor 3.1",
    page_icon="🚘",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0f1219;
    color: white;
}

[data-testid="stMetric"] {
    background: #1c222d;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


st.title("🚘 DRIVER MONITOR 3.1")

st.caption(
    "AI-powered driver drowsiness detection system"
)

st.divider()


if not MODEL_PATH.exists():

    st.error(
        "face_landmarker.task is missing. "
        "Place it in the same folder as app.py."
    )

    st.stop()


st.info(
    "Allow camera access when your browser asks. "
    "Keep your face visible and well-lit."
)


# ==========================================
# WEBRTC CAMERA
# ==========================================

ctx = webrtc_streamer(

    key="driver-monitor",

    mode=WebRtcMode.SENDRECV,

    video_processor_factory=DriverMonitor,

    media_stream_constraints={
        "video": True,
        "audio": False
    },

    async_processing=True
)


# ==========================================
# LIVE DASHBOARD
# ==========================================

@st.fragment(run_every=1)
def live_dashboard():

    if ctx.state.playing and ctx.video_processor:

        data = ctx.video_processor.get_data()

        st.divider()

        st.subheader("LIVE MONITORING")

        status = data["status"]

        if "DETECTED" in status:

            st.error(f"⚠️ {status}")

        elif status == "CAUTION":

            st.warning(f"⚠️ {status}")

        elif status == "FACE NOT DETECTED":

            st.warning(status)

        else:

            st.success(f"● {status}")

        # METRICS

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Eye EAR",
            (
                "--"
                if data["eye_value"] is None
                else f"{data['eye_value']:.2f}"
            ),
            data["eye_status"]
        )

        col2.metric(
            "Mouth MAR",
            (
                "--"
                if data["mouth_value"] is None
                else f"{data['mouth_value']:.2f}"
            ),
            data["mouth_status"]
        )

        col3.metric(
            "Head Movement",
            (
                "--"
                if data["head_value"] is None
                else f"{data['head_value']:.1f}"
            ),
            data["head_status"]
        )

        col4.metric(
            "Total Alerts",
            data["alert_count"]
        )

        # SESSION TIME

        elapsed = data["elapsed"]

        minutes = elapsed // 60
        seconds = elapsed % 60

        st.metric(
            "Session Duration",
            f"{minutes:02d}:{seconds:02d}"
        )

        # ALERT HISTORY

        st.subheader("🚨 RECENT ALERTS")

        if data["alerts"]:

            for alert in data["alerts"]:

                st.warning(alert)

        else:

            st.success("No alerts recorded.")

    else:

        st.warning(
            "Press START above to begin monitoring."
        )


live_dashboard()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Driver Monitor 3.1 | Streamlit Edition"
)

st.caption(
    "Safety note: This is a student prototype, "
    "not certified driver-safety equipment. "
    "Test only while parked."
)