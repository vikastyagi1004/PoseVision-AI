
import cv2
import time
import streamlit as st
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from angle_utils import calculate_angle
from exercise_utils import ExerciseCounter
from posture_utils import analyze_posture
from activity_utils import ActivityRecognizer, detect_gesture


# Page configuration
st.set_page_config(
    page_title="PoseVision-AI",
    page_icon="⚡",
    layout="wide"
)

# Custom UI
st.markdown("""
<style>
.stApp {
    background: #080f1e;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #111c30;
}

[data-testid="stMetric"] {
    background: #142238;
    border: 1px solid #263b55;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #00e5a8;
}

h1 {
    color: #00e5a8 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

.stButton > button {
    background: #00e5a8;
    color: #08111f;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #00bfff;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)


# Initialize session state
if "running" not in st.session_state:
    st.session_state.running = False

if "camera" not in st.session_state:
    st.session_state.camera = None

if "detector" not in st.session_state:
    st.session_state.detector = None

if "counter" not in st.session_state:
    st.session_state.counter = ExerciseCounter()

if "recognizer" not in st.session_state:
    st.session_state.recognizer = ActivityRecognizer()

if "timestamp" not in st.session_state:
    st.session_state.timestamp = -1

if "previous_time" not in st.session_state:
    st.session_state.previous_time = time.monotonic()


# Skeleton connections
connections = [
    (7, 11), (8, 12),
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32),
    (27, 31), (28, 32)
]

joints = [
    (11, 13, 15),
    (12, 14, 16),
    (23, 25, 27),
    (24, 26, 28),
    (13, 11, 23),
    (14, 12, 24),
    (11, 23, 25),
    (12, 24, 26)
]


def reset_analysis():
    st.session_state.counter.reset()
    st.session_state.recognizer.history.clear()


def stop_camera():

    st.session_state.running = False

    if st.session_state.camera is not None:
        st.session_state.camera.release()
        st.session_state.camera = None

    if st.session_state.detector is not None:
        st.session_state.detector.close()
        st.session_state.detector = None

    reset_analysis()


def start_camera():

    if st.session_state.running:
        return

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        cap.release()
        st.error("Unable to open webcam.")
        return

    try:
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=(
                    "models/pose_landmarker_lite.task"
                )
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        detector = (
            vision.PoseLandmarker.create_from_options(
                options
            )
        )

    except Exception as error:
        cap.release()
        st.error(str(error))
        return

    st.session_state.camera = cap
    st.session_state.detector = detector
    st.session_state.running = True
    st.session_state.timestamp = -1
    st.session_state.previous_time = time.monotonic()

    reset_analysis()


# Sidebar
with st.sidebar:

    st.title("⚡ PoseVision-AI")

    st.caption("Intelligent Human Movement Analysis")

    st.divider()

    mode = st.selectbox(
        "Select Module",
        [
            "Pose Detection",
            "Fitness Monitoring",
            "Posture Analysis",
            "Activity Recognition",
            "Gesture Detection"
        ],
        on_change=reset_analysis
    )

    exercise = "Bicep Curl"

    if mode == "Fitness Monitoring":

        exercise = st.selectbox(
            "Select Exercise",
            ["Bicep Curl", "Squat", "Push-up"],
            on_change=reset_analysis
        )

    st.divider()

    st.button(
        "▶ Start Camera",
        on_click=start_camera
    )

    st.button(
        "■ Stop Camera",
        on_click=stop_camera
    )

    st.button(
        "↻ Reset Counter",
        on_click=reset_analysis
    )

    st.divider()

    st.markdown("### System Information")
    st.write("Model: MediaPipe Pose Lite")
    st.write("Landmarks: 33")
    st.write("Device: CPU")
    st.write("Resolution: 640 × 480")


# Main heading
st.title("PoseVision-AI")

st.markdown(
    "Real-Time Human Pose Estimation "
    "and Movement Analysis System"
)

st.divider()

st.subheader(mode)


# Live dashboard
@st.fragment(
    run_every=0.1 if st.session_state.running else None
)
def live_dashboard():

    col1, col2, col3 = st.columns(3)

    video_col, info_col = st.columns([3, 2])

    if not st.session_state.running:

        col1.metric("FPS", "0")
        col2.metric("Visible Landmarks", "0")
        col3.metric("Status", "Offline")

        video_col.info(
            "Click Start Camera to begin detection."
        )

        info_col.markdown("### Analysis Panel")
        info_col.write("Waiting for camera...")

        return

    cap = st.session_state.camera
    detector = st.session_state.detector

    success, frame = cap.read()

    if not success:
        stop_camera()
        st.error("Camera frame could not be captured.")
        return

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = max(
        st.session_state.timestamp + 1,
        int(time.monotonic() * 1000)
    )

    st.session_state.timestamp = timestamp

    result = detector.detect_for_video(
        mp_image, timestamp
    )

    h, w, _ = frame.shape

    visible_count = 0
    status = "Searching"
    activity = "Unknown"
    gesture = "Unknown"
    posture = "Not Available"
    feedback = []
    angle = None

    if result.pose_landmarks:

        landmarks = result.pose_landmarks[0]

        points = [
            (int(lm.x * w), int(lm.y * h))
            for lm in landmarks
        ]

        visibility = [
            lm.visibility for lm in landmarks
        ]

        visible_count = sum(
            v > 0.5 for v in visibility
        )

        status = "Tracking"

        # Draw skeleton
        for a, b in connections:

            if min(
                visibility[a], visibility[b]
            ) > 0.5:

                cv2.line(
                    frame,
                    points[a],
                    points[b],
                    (255, 200, 0),
                    2
                )

        # Draw landmarks
        for i, point in enumerate(points):

            if visibility[i] > 0.5:

                cv2.circle(
                    frame,
                    point,
                    4,
                    (0, 255, 150),
                    -1
                )

        # Pose detection
        if mode == "Pose Detection":

            for a, b, c in joints:

                if min(
                    visibility[i]
                    for i in (a, b, c)
                ) > 0.5:

                    joint_angle = calculate_angle(
                        points[a],
                        points[b],
                        points[c]
                    )

                    x, y = points[b]

                    cv2.putText(
                        frame,
                        f"{joint_angle:.0f} deg",
                        (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2
                    )

        # Fitness monitoring
        elif mode == "Fitness Monitoring":

            if exercise == "Squat":
                a, b, c = 24, 26, 28
            else:
                a, b, c = 12, 14, 16

            if min(
                visibility[i]
                for i in (a, b, c)
            ) > 0.5:

                angle = calculate_angle(
                    points[a],
                    points[b],
                    points[c]
                )

                counter = st.session_state.counter

                if exercise == "Bicep Curl":
                    counter.bicep_curl(angle)

                elif exercise == "Squat":
                    counter.squat(angle)

                else:
                    counter.pushup(angle)

                x, y = points[b]

                cv2.putText(
                    frame,
                    f"{angle:.0f} deg",
                    (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

            else:
                st.session_state.counter.stage = None

        # Posture analysis
        elif mode == "Posture Analysis":

            analysis = analyze_posture(
                points, visibility
            )

            posture = analysis["status"]
            activity = analysis["activity"]
            feedback = analysis["feedback"]

        # Activity recognition
        elif mode == "Activity Recognition":

            activity = (
                st.session_state.recognizer.detect(
                    points, visibility
                )
            )

        # Gesture detection
        elif mode == "Gesture Detection":

            gesture = detect_gesture(
                points, visibility
            )

    else:

        st.session_state.recognizer.history.clear()
        st.session_state.counter.stage = None

    # Calculate FPS
    now = time.monotonic()

    fps = 1 / max(
        now - st.session_state.previous_time,
        0.001
    )

    st.session_state.previous_time = now

    col1.metric("Live FPS", f"{fps:.1f}")
    col2.metric("Visible Landmarks", f"{visible_count}/33")
    col3.metric("Status", status)

    # Display webcam
    video_col.image(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        channels="RGB",
        use_container_width=True
    )

    # Analysis panel
    with info_col:

        st.markdown("### Live Analysis")

        if mode == "Pose Detection":

            st.metric(
                "Detected Landmarks",
                visible_count
            )

            st.progress(visible_count / 33)

            st.write(
                "Real-time body skeleton "
                "and joint angle tracking."
            )

        elif mode == "Fitness Monitoring":

            st.metric(
                "Repetitions",
                st.session_state.counter.count
            )

            st.metric(
                "Joint Angle",
                f"{angle:.1f}°"
                if angle is not None else "--"
            )

            st.write(
                "Stage:",
                st.session_state.counter.stage
                or "Ready"
            )

            st.write("Exercise:", exercise)

        elif mode == "Posture Analysis":

            if posture == "Good Posture":
                st.success(posture)

            elif posture == "Posture Correction Needed":
                st.warning(posture)

            else:
                st.info(posture)

            st.write("Activity:", activity)

            for message in feedback:
                st.warning(message)

        elif mode == "Activity Recognition":

            st.info(activity)

            st.write(
                "Analyzing body movement "
                "and joint angle history."
            )

        elif mode == "Gesture Detection":

            st.success(gesture)

            st.write(
                "Tracking arm and wrist positions."
            )


live_dashboard()

st.divider()

st.caption(
    "PoseVision-AI | Python • OpenCV • "
    "MediaPipe • NumPy • Streamlit"
)
