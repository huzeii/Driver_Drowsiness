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
