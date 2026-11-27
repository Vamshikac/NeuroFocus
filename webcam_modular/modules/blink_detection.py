import math

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
EAR_THRESHOLD = 0.21
MIN_CLOSED_FRAMES = 2


def eye_aspect_ratio(points, indices):
    corner_1, upper_1, upper_2, corner_2, lower_2, lower_1 = (
        points[index] for index in indices
    )
    width = math.dist(corner_1, corner_2)
    if width == 0:
        return None
    return (math.dist(upper_1, lower_1) + math.dist(upper_2, lower_2)) / (2 * width)


class BlinkDetector:
    def __init__(self):
        self.count = 0
        self.closed_frames = 0

    def update(self, points):
        if points is None:
            self.closed_frames = 0
            return "Eyes: unavailable"

        right_ear = eye_aspect_ratio(points, RIGHT_EYE)
        left_ear = eye_aspect_ratio(points, LEFT_EYE)
        if right_ear is None or left_ear is None:
            self.closed_frames = 0
            return "Eyes: unavailable"

        ear = (right_ear + left_ear) / 2
        if ear < EAR_THRESHOLD:
            self.closed_frames += 1
            return f"Eyes: closed  |  EAR: {ear:.3f}"

        if self.closed_frames >= MIN_CLOSED_FRAMES:
            self.count += 1
        self.closed_frames = 0
        return f"Eyes: open  |  EAR: {ear:.3f}"
