
import math
from angle_utils import calculate_angle


def vertical_angle(a, b):

    dx = a[0] - b[0]
    dy = b[1] - a[1]

    return abs(math.degrees(math.atan2(dx, dy)))


def analyze_posture(points, visibility):

    results = {
        "status": "Good Posture",
        "activity": "Unknown",
        "feedback": [],
        "neck_angle": None,
        "back_angle": None,
        "shoulder_tilt": None
    }

    # Select the more visible body side
    left = [7, 11, 23, 25, 27]
    right = [8, 12, 24, 26, 28]

    side = max(
        [left, right],
        key=lambda s: sum(visibility[i] for i in s)
    )

    ear, shoulder, hip, knee, ankle = side

    # Neck and back analysis
    if min(visibility[i] for i in
           [ear, shoulder, hip]) > 0.5:

        neck_angle = vertical_angle(
            points[ear], points[shoulder]
        )

        back_angle = vertical_angle(
            points[shoulder], points[hip]
        )

        results["neck_angle"] = neck_angle
        results["back_angle"] = back_angle

        if neck_angle > 25:
            results["feedback"].append(
                "Keep your head upright"
            )

        if back_angle > 20:
            results["feedback"].append(
                "Straighten your back"
            )

    # Shoulder alignment
    if min(visibility[11], visibility[12]) > 0.5:

        dx = abs(points[11][0] - points[12][0])
        dy = abs(points[11][1] - points[12][1])

        if dx > 30:

            tilt = math.degrees(math.atan2(dy, dx))
            results["shoulder_tilt"] = tilt

            if tilt > 12:
                results["feedback"].append(
                    "Keep shoulders level"
                )

    # Sitting and standing recognition
    if min(visibility[i] for i in
           [hip, knee, ankle]) > 0.5:

        knee_angle = calculate_angle(
            points[hip],
            points[knee],
            points[ankle]
        )

        if knee_angle > 155:
            results["activity"] = "Standing"

        elif 65 < knee_angle < 125:
            results["activity"] = "Sitting / Bent Knee"

        else:
            results["activity"] = "Other Pose"

    if results["back_angle"] is None:
        results["status"] = "Insufficient Visibility"

    elif results["feedback"]:
        results["status"] = "Posture Correction Needed"

    return results
