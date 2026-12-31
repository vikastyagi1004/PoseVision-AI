
from collections import deque
from angle_utils import calculate_angle
import numpy as np


class ActivityRecognizer:

    def __init__(self):
        self.history = deque(maxlen=15)

    def detect(self, points, visibility):

        required = [11, 12, 23, 24, 25, 26, 27, 28]

        if min(visibility[i] for i in required) < 0.5:
            self.history.clear()
            return "Insufficient Visibility"

        left_knee = calculate_angle(
            points[23], points[25], points[27]
        )

        right_knee = calculate_angle(
            points[24], points[26], points[28]
        )

        left_hip = calculate_angle(
            points[11], points[23], points[25]
        )

        right_hip = calculate_angle(
            points[12], points[24], points[26]
        )

        self.history.append(left_knee - right_knee)

        movement = (
            np.std(self.history)
            if len(self.history) >= 8 else 0
        )

        if (
            65 < left_knee < 125
            and 65 < right_knee < 125
            and left_hip < 130
            and right_hip < 130
        ):
            return "Sitting / Crouching"

        if movement > 15:
            return "Walking-like Movement"

        if left_knee > 155 and right_knee > 155:
            return "Standing"

        return "Other Movement"


def detect_gesture(points, visibility):

    required = [11, 12, 13, 14, 15, 16]

    if min(visibility[i] for i in required) < 0.5:
        return "Hands Not Visible"

    ls = points[11]
    rs = points[12]
    lw = points[15]
    rw = points[16]

    shoulder_width = max(
        np.linalg.norm(np.array(ls) - np.array(rs)),
        1
    )

    margin = shoulder_width * 0.15

    left_up = lw[1] < ls[1] - margin
    right_up = rw[1] < rs[1] - margin

    if left_up and right_up:
        return "Both Hands Raised"

    if left_up:
        return "Left Hand Raised"

    if right_up:
        return "Right Hand Raised"

    left_horizontal = (
        abs(lw[1] - ls[1]) < shoulder_width * 0.3
        and abs(lw[0] - ls[0]) > shoulder_width * 0.6
    )

    right_horizontal = (
        abs(rw[1] - rs[1]) < shoulder_width * 0.3
        and abs(rw[0] - rs[0]) > shoulder_width * 0.6
    )

    if left_horizontal and right_horizontal:
        return "T-Pose"

    if lw[1] > ls[1] and rw[1] > rs[1]:
        return "Hands Down"

    return "Other Gesture"
