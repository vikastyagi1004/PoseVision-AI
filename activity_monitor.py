
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from activity_utils import (
    ActivityRecognizer,
    detect_gesture
)

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="models/pose_landmarker_lite.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.PoseLandmarker.create_from_options(
    options
)

recognizer = ActivityRecognizer()

connections = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32)
]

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
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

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

        activity = "No Body Detected"
        gesture = "Unknown"

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            points = [
                (int(lm.x * w), int(lm.y * h))
                for lm in landmarks
            ]

            visibility = [
                lm.visibility for lm in landmarks
            ]

            activity = recognizer.detect(
                points, visibility
            )

            gesture = detect_gesture(
                points, visibility
            )

            for a, b in connections:

                if min(
                    visibility[a],
                    visibility[b]
                ) > 0.5:

                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        (255, 180, 0), 2
                    )

            for i, point in enumerate(points):

                if visibility[i] > 0.5:

                    cv2.circle(
                        frame, point, 5,
                        (0, 255, 0), -1
                    )

        else:
            recognizer.history.clear()

        current_time = time.monotonic()

        fps = 1 / max(
            current_time - previous_time, 0.001
        )

        previous_time = current_time

        # Dashboard
        cv2.rectangle(
            frame, (0, 0), (w, 140),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame,
            "PoseVision-AI | Activity Monitor",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"Activity: {activity}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (15, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.imshow(
            "PoseVision-AI Activity Monitor",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
