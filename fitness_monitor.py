
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from angle_utils import calculate_angle
from exercise_utils import ExerciseCounter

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

counters = {
    "Bicep Curl": ExerciseCounter(),
    "Squat": ExerciseCounter(),
    "Push-up": ExerciseCounter()
}

exercise = "Bicep Curl"

connections = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23),
    (12, 24), (23, 24), (23, 25),
    (25, 27), (24, 26), (26, 28)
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

        counter = counters[exercise]
        angle = None

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            points = [
                (int(lm.x * w), int(lm.y * h))
                for lm in landmarks
            ]

            for i, point in enumerate(points):
                if landmarks[i].visibility > 0.5:
                    cv2.circle(
                        frame, point, 5,
                        (0, 255, 0), -1
                    )

            for a, b in connections:
                if min(
                    landmarks[a].visibility,
                    landmarks[b].visibility
                ) > 0.5:
                    cv2.line(
                        frame, points[a], points[b],
                        (255, 180, 0), 2
                    )

            if exercise == "Squat":
                a, b, c = 24, 26, 28
            else:
                a, b, c = 12, 14, 16

            if min(
                landmarks[i].visibility
                for i in (a, b, c)
            ) > 0.5:

                angle = calculate_angle(
                    points[a],
                    points[b],
                    points[c]
                )

                if exercise == "Bicep Curl":
                    counter.bicep_curl(angle)

                elif exercise == "Squat":
                    counter.squat(angle)

                elif exercise == "Push-up":
                    counter.pushup(angle)

                x, y = points[b]

                cv2.putText(
                    frame, f"{angle:.0f} deg",
                    (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2
                )

        # Fitness dashboard
        cv2.rectangle(
            frame, (0, 0), (w, 140),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame, "PoseVision-AI | Fitness",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.putText(
            frame, f"Exercise: {exercise}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        cv2.putText(
            frame, f"Reps: {counter.count}",
            (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 255, 0), 2
        )

        stage = counter.stage or "Ready"

        cv2.putText(
            frame, f"Stage: {stage}",
            (15, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.rectangle(
            frame, (0, h - 35), (w, h),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame,
            "1:Curl  2:Squat  3:Pushup  R:Reset  Q:Quit",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (255, 255, 255), 1
        )

        cv2.imshow("PoseVision-AI Fitness", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            exercise = "Bicep Curl"

        elif key == ord("2"):
            exercise = "Squat"

        elif key == ord("3"):
            exercise = "Push-up"

        elif key == ord("r"):
            counters[exercise].reset()

        elif key == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
