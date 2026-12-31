
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from angle_utils import calculate_angle

# Model configuration
options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="models/pose_landmarker_lite.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.PoseLandmarker.create_from_options(options)

# Body skeleton connections
connections = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23),
    (12, 24), (23, 24), (23, 25),
    (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30),
    (30, 32), (27, 31), (28, 32)
]

# Joint angle configuration
joints = {
    "Left Elbow": (11, 13, 15),
    "Right Elbow": (12, 14, 16),
    "Left Knee": (23, 25, 27),
    "Right Knee": (24, 26, 28),
    "Left Shoulder": (13, 11, 23),
    "Right Shoulder": (14, 12, 24),
    "Left Hip": (11, 23, 25),
    "Right Hip": (12, 24, 26)
}

# Webcam setup
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

start_time = time.monotonic()
previous_time = start_time
last_timestamp = -1

try:
    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            last_timestamp + 1,
            int((time.monotonic() - start_time) * 1000)
        )

        last_timestamp = timestamp

        result = detector.detect_for_video(
            mp_image, timestamp
        )

        h, w, _ = frame.shape

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            points = []

            # Draw body landmarks
            for lm in landmarks:

                x = int(lm.x * w)
                y = int(lm.y * h)

                points.append((x, y))

                if lm.visibility > 0.5:
                    cv2.circle(
                        frame, (x, y), 5,
                        (0, 255, 0), -1
                    )

            # Draw body skeleton
            for a, b in connections:

                if (
                    landmarks[a].visibility > 0.5
                    and landmarks[b].visibility > 0.5
                ):
                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        (255, 180, 0),
                        2
                    )

            # Calculate joint angles
            for name, (a, b, c) in joints.items():

                if min(
                    landmarks[i].visibility
                    for i in (a, b, c)
                ) < 0.5:
                    continue

                angle = calculate_angle(
                    points[a],
                    points[b],
                    points[c]
                )

                x, y = points[b]

                cv2.putText(
                    frame,
                    f"{angle:.0f} deg",
                    (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2
                )

            status = "Body Detected"
            status_color = (0, 255, 0)

        else:
            status = "No Body Detected"
            status_color = (0, 0, 255)

        # FPS calculation
        current_time = time.monotonic()

        fps = 1 / max(
            current_time - previous_time, 0.001
        )

        previous_time = current_time

        # Dashboard background
        cv2.rectangle(
            frame, (0, 0), (w, 105),
            (25, 25, 25), -1
        )

        # Project title
        cv2.putText(
            frame,
            "PoseVision-AI",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Display FPS
        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        # Detection status
        cv2.putText(
            frame,
            status,
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        cv2.imshow("PoseVision-AI", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
