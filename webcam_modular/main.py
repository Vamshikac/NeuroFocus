import time

import cv2
import mediapipe as mp

from modules.blink_detection import LEFT_EYE, RIGHT_EYE, BlinkDetector
from modules.face_detection import detect_face
from modules.looking_away import POSE_LANDMARKS, HeadPoseDetector

WINDOW = "NeuroFocus Webcam"
FONT = cv2.FONT_HERSHEY_DUPLEX
TEAL = (220, 226, 100)
AMBER = (105, 210, 255)
CORAL = (125, 140, 255)
WHITE = (240, 242, 248)
NAVY = (35, 25, 20)
LANDMARKS = sorted(set(POSE_LANDMARKS + LEFT_EYE + RIGHT_EYE))


def draw_text(frame, text, position, color):
    cv2.putText(frame, text, position, FONT, 0.53, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, position, FONT, 0.53, color, 1, cv2.LINE_AA)


def run(camera, face_mesh):
    blinks = BlinkDetector()
    head_pose = HeadPoseDetector()
    head_pose.calibrate()
    buttons = ()
    clicked = None

    def on_click(event, x, y, flags, userdata):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONUP:
            for name, left, top, right, bottom in buttons:
                if left <= x <= right and top <= y <= bottom:
                    clicked = name
                    break

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_click)

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        height, width = frame.shape[:2]
        points = detect_face(frame, face_mesh)
        eye_status = blinks.update(points)
        pose_status, yaw, pitch = head_pose.update(
            points, width, height, time.monotonic()
        )

        display = cv2.flip(frame, 1)
        if points is not None:
            for index in LANDMARKS:
                x, y = points[index]
                cv2.circle(
                    display, (width - 1 - round(x), round(y)),
                    2, (0, 255, 0), -1
                )

        face_status = "Face: present" if points is not None else "Face: missing"
        face_color = TEAL if points is not None else CORAL

        pose_color = AMBER
        if pose_status == "Head facing screen":
            pose_color = TEAL
        elif pose_status in ("Head turned away", "Tracking lost after head turn"):
            pose_color = CORAL

        angles = "Yaw: --  |  Pitch: --"
        if yaw is not None and pitch is not None:
            angles = f"Yaw: {yaw:.1f} deg  |  Pitch: {pitch:.1f} deg"

        rows = (
            (f"{face_status}  |  Blinks: {blinks.count}", face_color),
            (eye_status, WHITE),
            (pose_status, pose_color),
            (angles, WHITE),
        )
        for index, (text, color) in enumerate(rows):
            draw_text(display, text, (18, 30 + index * 25), color)

        buttons = (
            ("Calibrate", 15, height - 50, 143, height - 15),
            ("Quit", 153, height - 50, 222, height - 15),
        )
        for name, left, top, right, bottom in buttons:
            color = CORAL if name == "Quit" else TEAL
            cv2.rectangle(display, (left, top), (right, bottom), NAVY, -1)
            cv2.rectangle(display, (left, top), (right, bottom), color, 1)
            draw_text(display, name, (left + 10, top + 23), color)

        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(1) & 0xFF
        if clicked == "Quit" or key in (ord("q"), ord("Q"), 27):
            break

        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        if clicked == "Calibrate" or key in (ord("c"), ord("C")):
            head_pose.calibrate()
        clicked = None


def main():
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise SystemExit("Could not open the webcam.")

        with mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            run(camera, face_mesh)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()