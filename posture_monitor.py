
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from posture_utils import analyze_posture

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

connections = [
    (7, 11), (8, 12),
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

start_time = time.monotonic()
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

        status = "No Body Detected"
        activity = "Unknown"
        feedback = []
        metrics = []

        color = (0, 0, 255)

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            points = [
                (int(lm.x * w), int(lm.y * h))
                for lm in landmarks
            ]

            visibility = [
                lm.visibility for lm in landmarks
            ]

            analysis = analyze_posture(
                points, visibility
            )

            status = analysis["status"]
            activity = analysis["activity"]
            feedback = analysis["feedback"]

            if status == "Good Posture":
                color = (0, 255, 0)

            elif status == "Insufficient Visibility":
                color = (0, 255, 255)

            else:
                color = (0, 0, 255)

            # Draw landmarks
            for i, point in enumerate(points):

                if visibility[i] > 0.5:
                    cv2.circle(
                        frame, point, 5,
                        color, -1
                    )

            # Draw skeleton
            for a, b in connections:

                if min(
                    visibility[a], visibility[b]
                ) > 0.5:

                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        color, 2
                    )

            # Posture measurements
            for name, key in [
                ("Neck", "neck_angle"),
                ("Back", "back_angle"),
                ("Shoulder", "shoulder_tilt")
            ]:

                value = analysis[key]

                if value is not None:
                    metrics.append(
                        f"{name}: {value:.1f} deg"
                    )

        # Dashboard
        cv2.rectangle(
            frame, (0, 0), (w, 145),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame, "PoseVision-AI | Posture Monitor",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        cv2.putText(
            frame, status,
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2
        )

        cv2.putText(
            frame, f"Activity: {activity}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.putText(
            frame, " | ".join(metrics),
            (15, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 255, 255), 1
        )

        # Correction feedback
        for i, message in enumerate(feedback):

            cv2.putText(
                frame, message,
                (15, h - 90 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2
            )

        cv2.imshow(
            "PoseVision-AI Posture Monitor",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
