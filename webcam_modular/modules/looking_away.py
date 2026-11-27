import cv2
import numpy as np

POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)
MODEL_POINTS = np.array([
    (0, 0, 0),
    (0, -330, -65),
    (-225, 170, -135),
    (225, 170, -135),
    (-150, -150, -125),
    (150, -150, -125),
], dtype=np.float64)

DISTORTION = np.zeros((4, 1))
CALIBRATION_FRAMES = 30
YAW_LIMIT = 20
PITCH_LIMIT = 15
AWAY_SECONDS = 1.5
MAX_TRACKING_GAP = 0.4
SIDE_TURN_SHIFT = 0.16


def nose_offset(points,vertical=False):
    """Measure the nose's sideways shift relative to the eyes."""
    nose, left_eye, right_eye = points[[1, 33, 263]]
    eye_axis = right_eye - left_eye
    span_squared = np.dot(eye_axis, eye_axis)

    if not np.isfinite(span_squared) or span_squared < 64:
        return None

    eye_midpoint = (left_eye + right_eye) / 2
    if vertical:
        eye_axis = np.array([-eye_axis[1], eye_axis[0]])
    offset = np.dot(nose - eye_midpoint, eye_axis) / span_squared
    return float(offset) if np.isfinite(offset) else None


def estimate_rotation(points, width, height):
    image_points = points[list(POSE_LANDMARKS)]
    if not np.isfinite(image_points).all():
        return None

    eye_span = np.linalg.norm(image_points[2] - image_points[3])
    if eye_span < 8:
        return None

    camera_matrix = np.array([
        [width, 0, width / 2],
        [0, width, height / 2],
        [0, 0, 1],
    ], dtype=np.float64)

    depth = width * 450 / eye_span
    x, y = image_points[0]
    frontal_translation = np.array([
        [(x - width / 2) * depth / width],
        [(y - height / 2) * depth / width],
        [depth],
    ])
    solver_options = (
        {
            "flags": cv2.SOLVEPNP_ITERATIVE,
            "rvec": np.array([[np.pi], [0.0], [0.0]]),
            "tvec": frontal_translation,
            "useExtrinsicGuess": True,
        },
        {"flags": cv2.SOLVEPNP_SQPNP},
    )

    best_rotation = None
    eye_midpoint = (image_points[2] + image_points[3]) / 2
    face_height = np.linalg.norm(image_points[1] - eye_midpoint)
    best_error = 0.10 * max(eye_span, face_height)

    for options in solver_options:
        try:
            ok, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS, image_points, camera_matrix, DISTORTION,
                **options
            )
            if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                continue

            rotation = cv2.Rodrigues(rvec)[0]
            if np.any(MODEL_POINTS @ rotation[2] + tvec[2, 0] <= 0):
                continue

            projected = cv2.projectPoints(
                MODEL_POINTS, rvec, tvec, camera_matrix, DISTORTION
            )[0].reshape(-1, 2)
        except cv2.error:
            continue

        error = np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=1)))
        if error < best_error:
            best_error = error
            best_rotation = rotation

    return best_rotation


class HeadPoseDetector:
    def __init__(self):
        self.calibrate()

    def calibrate(self):
        self.samples = []
        self.baseline = None
        self.neutral_offset = None
        self.away_start = None
        self.last_valid_at = None
        self.interrupted = False

    def update(self, points, width, height, now):
        rotation = (
            estimate_rotation(points, width, height)
            if points is not None else None
        )
        offset = nose_offset(points) if points is not None else None
        height_offset = (
            nose_offset(points, vertical=True) if points is not None else None
        )

        if self.baseline is None:
            if rotation is None or offset is None:
                self.samples.clear()
                return "Calibration waiting: face the camera", None, None

            self.samples.append((rotation, offset, height_offset))
            if len(self.samples) < CALIBRATION_FRAMES:
                return f"Calibrating: {len(self.samples)}/{CALIBRATION_FRAMES}", None, None

            rotations, offsets, heights = zip(*self.samples)
            u, _, vt = np.linalg.svd(np.mean(rotations, axis=0))
            correction = np.eye(3)
            correction[2, 2] = np.linalg.det(u @ vt)
            self.baseline = u @ correction @ vt
            self.neutral_offset = float(np.median(offsets))
            self.neutral_height = float(np.median(heights))
            self.samples = None
            return "Calibration complete", None, None

        yaw = pitch = None

        if rotation is not None:
            relative = rotation @ self.baseline.T
            pitch, yaw, _ = cv2.RQDecomp3x3(relative)[0]
            turned = abs(yaw) > YAW_LIMIT or abs(pitch) > PITCH_LIMIT
        elif offset is not None and (
            abs(offset - self.neutral_offset) >= SIDE_TURN_SHIFT
            or (
                height_offset is not None
                and self.neutral_height - height_offset > 0.14
            )
        ):
            turned = True
            # The landmarks suggest a side turn even though the angle is unavailable.
            turned = True
        else:
            self.interrupted = True
            if self.away_start is not None:
                return "Tracking lost after head turn", None, None

            status = "No face detected" if points is None else "Head pose unavailable"
            return status, None, None

        if self.last_valid_at is not None:
            gap = now - self.last_valid_at
            if gap > MAX_TRACKING_GAP:
                self.away_start = None
            elif self.interrupted and self.away_start is not None:
                self.away_start += gap

        self.last_valid_at = now
        self.interrupted = False

        if not turned:
            self.away_start = None
            return "Head facing screen", yaw, pitch

        if self.away_start is None:
            self.away_start = now

        if now - self.away_start >= AWAY_SECONDS:
            return "Head turned away", yaw, pitch

        return "Head turn detected", yaw, pitch