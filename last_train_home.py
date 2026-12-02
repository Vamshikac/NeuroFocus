"""Last Train Home, with optional webcam feature logging."""

import argparse
import csv
import math
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from statistics import median

import pygame


WIDTH, HEIGHT = 960, 560
PLATFORM = 447
CHECKPOINT = 598
PRACTICE_TRIALS = (True, False, True)
MAIN_TRIALS = (True, True, True, False, True, False, True, True, False, True, False, True)
GOLD = (255, 208, 111)
BLUE = (146, 212, 255)
CREAM = (255, 240, 215)
MUTED = (181, 202, 210)
COATS = [(241, 184, 96), (170, 138, 212), (131, 200, 184), (238, 138, 125)]
ANGLE_FIELDS = ("pitch_deg", "yaw_deg", "roll_deg")
WEBCAM_FIELDS = ("time_s", "face_detected", "ear", "blink_count", *ANGLE_FIELDS,
                 "relative_pitch_deg", "relative_yaw_deg")
CALIBRATION_SECONDS = 2.5


def angle_difference(angle, reference):
    return (angle - reference + 180) % 360 - 180


def head_pose_reference(poses):
    if len(poses) < 12:
        return None
    reference = []
    for axis in zip(*poses):
        anchor = axis[0]
        reference.append(anchor + median(angle_difference(value, anchor) for value in axis))
    stable = sum(all(abs(angle_difference(value, center)) <= 10
                     for value, center in zip(pose, reference)) for pose in poses)
    return tuple(reference) if stable / len(poses) >= 0.8 else None


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class WebcamLogger:
    def __init__(self, camera_index):
        import cv2
        import mediapipe as mp
        import numpy as np

        self.cv2 = cv2
        self.face_mesh = mp.solutions.face_mesh
        self.np = np
        self.camera_index = camera_index
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.session_start = None
        self.calibration_start = None
        self.reference = None
        self.status = "Camera starting"
        self.thread = threading.Thread(target=self.capture, daemon=True)
        self.thread.start()

    def start_calibration(self, now):
        with self.lock:
            self.calibration_start = now
            self.calibration_poses = []
            self.reference = None

    def finish_calibration(self):
        with self.lock:
            self.reference = head_pose_reference(self.calibration_poses)
            self.calibration_start = None
            return self.reference is not None

    def start_round(self, now):
        with self.lock:
            self.session_start = now
            self.rows = []
            self.blinks = 0
            self.below_threshold = 0

    def finish_round(self):
        with self.lock:
            self.session_start = None
            return self.rows

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)

    def capture(self):
        camera = None
        try:
            camera = self.cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                raise RuntimeError("could not open the webcam")
            camera.set(self.cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(self.cv2.CAP_PROP_FRAME_HEIGHT, 480)
            with self.face_mesh.FaceMesh(max_num_faces=1) as mesh:
                failed_reads = 0
                while not self.stop.is_set():
                    ok, frame = camera.read()
                    captured = time.perf_counter()
                    if not ok:
                        failed_reads += 1
                        if failed_reads >= 15:
                            raise RuntimeError("webcam stopped delivering frames")
                        self.stop.wait(0.05)
                        continue
                    failed_reads = 0
                    self.status = "Camera on"
                    with self.lock:
                        session_start = self.session_start
                        calibration_start = self.calibration_start
                    active_start = session_start if session_start is not None else calibration_start
                    if active_start is None or captured < active_start:
                        continue
                    rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                    faces = mesh.process(rgb).multi_face_landmarks
                    ear, angles = self.measure(faces, frame.shape)
                    with self.lock:
                        if session_start is not None and self.session_start == session_start:
                            self.log_sample(captured - session_start, bool(faces), ear, angles)
                        elif (calibration_start is not None
                              and self.calibration_start == calibration_start
                              and captured < calibration_start + CALIBRATION_SECONDS
                              and all(isinstance(angle, (float, int)) and math.isfinite(angle)
                                      for angle in angles[:2])):
                            self.calibration_poses.append(angles[:2])
        except Exception as error:
            self.status = "Camera unavailable"
            print(f"Webcam logging stopped: {error}")
        finally:
            if camera is not None:
                camera.release()

    def measure(self, faces, shape):
        if not faces:
            return None, ("", "", "")
        height, width = shape[:2]
        landmarks = faces[0].landmark

        def point(index):
            landmark = landmarks[index]
            return (landmark.x * width, landmark.y * height)

        def eye_ratio(indices):
            a, b, c, d, e, f = map(point, indices)
            horizontal = math.dist(a, d)
            if horizontal == 0:
                return None
            return (math.dist(b, f) + math.dist(c, e)) / (2 * horizontal)

        left = eye_ratio((33, 160, 158, 133, 153, 144))
        right = eye_ratio((362, 385, 387, 263, 373, 380))
        ear = (left + right) / 2 if left is not None and right is not None else None
        model = self.np.array(
            [(0, 0, 0), (0, -330, -65), (-225, 170, -135),
             (225, 170, -135), (-150, -150, -125), (150, -150, -125)],
            dtype="float64",
        )
        image = self.np.array([point(i) for i in (1, 152, 33, 263, 61, 291)])
        camera = self.np.array([[width, 0, width / 2], [0, width, height / 2],
                                [0, 0, 1]], dtype="float64")
        ok, rotation, _ = self.cv2.solvePnP(model, image, camera, None)
        angles = ("", "", "")
        if ok:
            matrix = self.cv2.Rodrigues(rotation)[0]
            angles = tuple(round(angle, 3) for angle in self.cv2.RQDecomp3x3(matrix)[0])
        return ear, angles

    def log_sample(self, elapsed, face_detected, ear, angles):
        if ear is None:
            self.below_threshold = 0
        elif ear < 0.20:
            self.below_threshold += 1
        elif ear >= 0.23:
            if self.below_threshold >= 2:
                self.blinks += 1
            self.below_threshold = 0
        relative_pitch, relative_yaw = "", ""
        if self.reference is not None and all(isinstance(angle, (float, int)) and math.isfinite(angle)
                                              for angle in angles[:2]):
            relative_pitch, relative_yaw = (round(angle_difference(angle, center), 3)
                                           for angle, center in zip(angles, self.reference))
        self.rows.append({"time_s": round(elapsed, 4), "face_detected": int(face_detected),
                          "ear": round(ear, 4) if ear is not None else "",
                          "blink_count": self.blinks,
                          **dict(zip(ANGLE_FIELDS, angles)),
                          "relative_pitch_deg": relative_pitch, "relative_yaw_deg": relative_yaw})


def box(canvas, color, x, y, width, height, radius=0):
    pygame.draw.rect(canvas, color, (x, y, width, height), border_radius=radius)


def star(canvas, color, x, y, size):
    points = []
    for index in range(10):
        angle = index * math.pi / 5 - math.pi / 2
        radius = size if index % 2 == 0 else size * 0.45
        points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
    pygame.draw.polygon(canvas, color, points)


def draw_passenger(canvas, x, floor, coat, stride=0):
    x = round(x)
    floor = round(floor)
    pygame.draw.ellipse(canvas, (10, 22, 33), (x - 20, floor - 6, 40, 10))
    for side in (-1, 1):
        foot = x + side * (8 + stride)
        pygame.draw.line(canvas, (32, 41, 61), (x + side * 8, floor - 24),
                         (foot, floor - 3), 7)
        box(canvas, (26, 31, 46), foot - 5, floor - 6, 12, 6, 3)
    box(canvas, coat, x - 17, floor - 59, 34, 40, 9)
    pygame.draw.circle(canvas, coat, (x, floor - 68), 19)
    pygame.draw.circle(canvas, CREAM, (x + 3, floor - 65), 13)
    pygame.draw.circle(canvas, (40, 36, 48), (x + 8, floor - 67), 2)
    pygame.draw.circle(canvas, (40, 36, 48), (x + 1, floor - 67), 2)
    pygame.draw.line(canvas, CREAM, (x + 11, floor - 48), (x + 20, floor - 41), 5)


class LastTrainHome:
    def __init__(self, webcam=None):
        self.webcam = webcam
        self.canvas = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Last Train Home")
        self.title_font = pygame.font.SysFont("arial", 48, bold=True)
        self.heading_font = pygame.font.SysFont("arial", 30, bold=True)
        self.font = pygame.font.SysFont("arial", 22)
        self.small_font = pygame.font.SysFont("arial", 16, bold=True)
        rain_rng = random.Random(7)
        self.rain = [(rain_rng.randrange(WIDTH), rain_rng.randrange(305),
                      rain_rng.randrange(115, 240)) for _ in range(80)]
        self.phase = "start"
        self.phase_started = time.perf_counter()
        self.boarded = 0

    @property
    def practice(self):
        return self.index < len(PRACTICE_TRIALS)

    @property
    def has_ticket(self):
        return self.trials[self.index]

    def change_phase(self, phase, now):
        self.phase = phase
        self.phase_started = now

    def start(self, now):
        main = list(MAIN_TRIALS)
        random.shuffle(main)
        self.trials = PRACTICE_TRIALS + tuple(main)
        self.index = 0
        self.boarded = 0
        self.session_started = now
        if self.webcam is not None:
            self.webcam.start_round(now)
        self.rows = []
        self.status = ""
        self.change_phase("arrival", now)

    def space(self, now):
        if self.phase in ("start", "summary", "calibration_failed"):
            if self.webcam is not None and self.webcam.status == "Camera on":
                self.webcam.start_calibration(now)
                self.change_phase("calibrating", now)
            elif self.webcam is None or self.webcam.status != "Camera starting":
                self.start(now)
        elif self.phase == "cue" and now - self.phase_started < self.cue_time:
            self.finish_trial(now, pressed=True)

    def finish_trial(self, now, pressed):
        if self.has_ticket:
            result = "boarded" if pressed else "missed_ticket"
            self.status = "All aboard!" if pressed else "That passenger missed the train."
        else:
            result = "pressed_on_pass" if pressed else "waited_on_pass"
            self.status = "Station pass — wait for a star ticket." if pressed else "Nice waiting!"

        self.board_this_trial = result == "boarded"
        if self.board_this_trial:
            self.boarded += 1
        self.rows.append({
            "trial": self.index + 1,
            "practice": self.practice,
            "cue": "star_ticket" if self.has_ticket else "station_pass",
            "cue_time_s": round(self.phase_started - self.session_started, 4),
            "cue_end_s": round(now - self.session_started, 4),
            "response_time_s": round(now - self.session_started, 4) if pressed else "",
            "reaction_ms": round((now - self.phase_started) * 1000, 1) if pressed else "",
            "result": result,
        })
        self.change_phase("depart_passenger", now)

    def save_round(self):
        samples = self.webcam.finish_round() if self.webcam is not None else None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory = Path(__file__).resolve().parent / "last_train_logs"
        try:
            if samples is not None:
                directory /= stamp
            directory.mkdir(parents=True, exist_ok=True)
            name = "game_events.csv" if samples is not None else f"game_events_{stamp}.csv"
            write_csv(directory / name, self.rows[0], self.rows)
            if samples is not None:
                write_csv(directory / "webcam_log.csv", WEBCAM_FIELDS, samples)
                if not samples:
                    print("No webcam samples were captured for this round.")
        except OSError as error:
            print(f"Could not save the game log: {error}")
        else:
            print(f"Round logs saved in {directory}")

    def update(self, now):
        elapsed = now - self.phase_started
        if self.phase == "calibrating" and elapsed >= CALIBRATION_SECONDS:
            if self.webcam.finish_calibration():
                self.start(now)
            else:
                self.change_phase("calibration_failed", now)
        elif self.phase == "arrival" and elapsed >= 0.72:
            self.cue_time = 3.0 if self.practice else 1.8
            self.change_phase("cue", now)
        elif self.phase == "cue" and elapsed >= self.cue_time:
            self.finish_trial(now, pressed=False)
        elif self.phase == "depart_passenger" and elapsed >= 0.85:
            self.index += 1
            if self.index == len(PRACTICE_TRIALS):
                self.boarded = 0
            if self.index == len(self.trials):
                self.save_round()
                self.change_phase("depart_train", now)
            else:
                self.gap = 0.8 if self.practice else random.choice((0.25, 0.35, 0.5, 1.15))
                self.change_phase("gap", now)
        elif self.phase == "gap" and elapsed >= self.gap:
            self.change_phase("arrival", now)
        elif self.phase == "depart_train" and elapsed >= 2.1:
            self.change_phase("summary", now)

    def text(self, message, x, y, font=None, color=CREAM, center=False):
        surface = (font or self.font).render(message, True, color)
        rect = surface.get_rect(midtop=(x, y)) if center else surface.get_rect(topleft=(x, y))
        self.canvas.blit(surface, rect)

    def draw_station(self, now):
        canvas = self.canvas
        canvas.fill((19, 35, 58))
        pygame.draw.circle(canvas, (231, 224, 198), (789, 106), 34)
        for index in range(15):
            x = index * 69 - 12
            height = 48 + (index * 37) % 106
            box(canvas, (26, 48, 72), x, 271 - height, 55, height)
            for row in range((height - 12) // 20):
                box(canvas, (99, 105, 107), x + 9 + (row % 2) * 22,
                    283 - height + row * 20, 7, 9, 2)
        for x, start_y, speed in self.rain:
            y = (start_y + now * speed) % 292
            pygame.draw.line(canvas, (76, 107, 137), (x, y), (x - 4, y + 11))
        box(canvas, (14, 28, 43), 0, 0, WIDTH, 72)
        box(canvas, (68, 91, 104), 0, 70, WIDTH, 6)
        for x in (133, 824):
            box(canvas, (60, 81, 97), x, 76, 11, 345)
            box(canvas, (98, 99, 107), x - 19, 118, 49, 12, 6)
            box(canvas, GOLD, x - 12, 128, 35, 8, 4)
        box(canvas, (62, 79, 89), 0, 396, WIDTH, 92)
        box(canvas, (215, 168, 98), 0, 404, WIDTH, 4)
        for x in range(18, WIDTH, 128):
            pygame.draw.line(canvas, (77, 94, 104), (x, 455), (x - 18, 480), 2)
        box(canvas, (18, 31, 46), 0, 483, WIDTH, HEIGHT - 483)

    def draw_train(self, shift, opening):
        canvas = self.canvas
        for x in (285, 458, 696, 840):
            pygame.draw.circle(canvas, (20, 36, 48), (x + shift, 384), 22)
        box(canvas, (19, 68, 78), 205 + shift, 223, 704, 161, 33)
        box(canvas, (43, 116, 118), 205 + shift, 219, 704, 150, 33)
        box(canvas, (118, 172, 160), 217 + shift, 230, 671, 10, 5)
        box(canvas, GOLD, 218 + shift, 347, 672, 5, 2)
        for index, x in enumerate((239, 330, 421, 512, 703, 794)):
            box(canvas, (24, 61, 75), x + shift, 257, 76, 65, 10)
            for seat in range(2):
                lit = index * 2 + seat < self.boarded
                color = GOLD if lit else (64, 106, 124)
                box(canvas, color, x + shift + 9 + seat * 33, 268, 25, 42, 8)
        door_x = 605 + shift
        box(canvas, (35, 46, 63), door_x, 247, 73, 125, 8)
        if opening > 0:
            box(canvas, (163, 113, 79), door_x + 5, 253, 63, 111, 5)
        leaf = round(36 * (1 - opening))
        if leaf:
            for x in (door_x, door_x + 73 - leaf):
                box(canvas, (72, 150, 146), x, 247, leaf, 125, 5)
                box(canvas, (32, 81, 95), x + 5, 260, max(1, leaf - 10), 41, 4)
        pygame.draw.circle(canvas, GOLD, (890 + shift, 328), 7)

    def draw(self, now):
        elapsed = now - self.phase_started
        self.draw_station(now)
        shift = round(340 * elapsed ** 2) if self.phase == "depart_train" else 0
        opening = 0
        if self.phase == "depart_passenger" and self.board_this_trial:
            opening = max(0, min(1, elapsed * 7, (0.85 - elapsed) * 7))
        if self.phase != "summary":
            self.draw_train(shift, opening)
        if self.webcam is not None:
            self.text(self.webcam.status, 31, 46, self.small_font, MUTED)

        if self.phase in ("calibrating", "calibration_failed"):
            box(self.canvas, (19, 36, 52), 213, 107, 534, 280, 22)
            if self.phase == "calibration_failed":
                self.text("Calibration needs a retry", 480, 163, self.heading_font, center=True)
                self.text("Make sure your face is well lit.", 480, 223, center=True)
                self.text("SPACE to retry  ·  ENTER to play without head pose",
                          480, 297, self.small_font, GOLD, True)
            else:
                self.text("Look straight at the screen", 480, 176, self.heading_font, center=True)
                remaining = max(1, math.ceil(CALIBRATION_SECONDS - elapsed))
                self.text(f"Hold still for {remaining}s", 480, 240, center=True)
            return

        if self.phase in ("start", "summary"):
            box(self.canvas, (19, 36, 52), 213, 107, 534, 280, 22)
            if self.phase == "start":
                self.text("Last Train Home", 480, 129, self.title_font, center=True)
                self.text("Help passengers catch the last train.", 480, 196, center=True)
                star(self.canvas, GOLD, 307, 246, 12)
                self.text("Star ticket  ·  Press SPACE", 330, 234)
                pygame.draw.circle(self.canvas, BLUE, (307, 284), 11)
                self.text("Station pass  ·  Wait", 330, 272)
                prompt = "Press SPACE to start practice"
                if self.webcam is not None and self.webcam.status == "Camera starting":
                    prompt = "Waiting for webcam…"
                self.text(prompt, 480, 330, self.small_font, GOLD, True)
                if self.webcam is not None:
                    self.text("Camera measurements are saved locally during play.",
                              480, 510, self.small_font, MUTED, True)
            else:
                self.text("The train has left!", 480, 146, self.title_font, center=True)
                self.text(f"{self.boarded} of {sum(MAIN_TRIALS)} passengers boarded",
                          480, 222, self.heading_font, center=True)
                self.text("SPACE to play again  ·  ESC to exit", 480, 313, self.small_font, GOLD, True)
            return

        self.text("LAST TRAIN HOME", 31, 23, self.small_font, GOLD)
        self.text(f"Seats lit  {self.boarded}", 795, 19, self.font)
        if self.phase == "depart_train":
            self.text("Next stop, home!", 480, 510, self.heading_font, center=True)
            return

        if self.phase != "depart_passenger":
            label = f"Practice {self.index + 1} / {len(PRACTICE_TRIALS)}" if self.practice else (
                f"Passenger {self.index + 1 - len(PRACTICE_TRIALS)} / {len(MAIN_TRIALS)}"
            )
            self.text(label, 480, 22, self.small_font, MUTED, True)

        coat = COATS[self.index % len(COATS)]
        if self.phase == "arrival":
            x = 115 + (CHECKPOINT - 115) * min(elapsed / 0.72, 1)
            draw_passenger(self.canvas, x, PLATFORM, coat, 4 * math.sin(elapsed * 27))
        elif self.phase == "cue":
            draw_passenger(self.canvas, CHECKPOINT, PLATFORM, coat)
            if self.has_ticket:
                box(self.canvas, GOLD, CHECKPOINT - 27, 279, 54, 39, 7)
                star(self.canvas, (99, 60, 39), CHECKPOINT, 298, 14)
            else:
                pygame.draw.circle(self.canvas, BLUE, (CHECKPOINT, 298), 22)
                pygame.draw.circle(self.canvas, (46, 97, 129), (CHECKPOINT, 298), 11, 3)
        elif self.phase == "depart_passenger":
            fraction = min(elapsed / 0.85, 1)
            if self.board_this_trial:
                if fraction < 0.68:
                    draw_passenger(self.canvas, CHECKPOINT + fraction * 65,
                                   PLATFORM - fraction * 112, coat)
            else:
                draw_passenger(self.canvas, CHECKPOINT + fraction * 420, PLATFORM, coat,
                               4 * math.sin(elapsed * 26))

        if self.phase == "depart_passenger":
            self.text(self.status, 480, 509, self.font, center=True)
        else:
            self.text("Star ticket  ·  SPACE       Station pass  ·  Wait",
                      480, 509, self.font, MUTED, True)


def main():
    parser = argparse.ArgumentParser(description="Play Last Train Home.")
    parser.add_argument("--webcam", action="store_true", help="log camera features during play")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    args = parser.parse_args()
    webcam = None
    if args.webcam:
        try:
            webcam = WebcamLogger(args.camera)
        except (ImportError, AttributeError) as error:
            parser.exit(2, f"Webcam setup failed: {error}\n"
                        "Use the NeuroFocus environment with OpenCV and MediaPipe 0.10.21.\n")
    pygame.display.init()
    pygame.font.init()
    try:
        game = LastTrainHome(webcam)
        clock = pygame.time.Clock()
        while True:
            now = time.perf_counter()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_SPACE:
                        game.space(now)
                    elif event.key == pygame.K_RETURN and game.phase == "calibration_failed":
                        game.start(now)
            game.update(now)
            game.draw(now)
            pygame.display.flip()
            clock.tick(60)
    finally:
        if webcam is not None:
            webcam.close()
        pygame.quit()


if __name__ == "__main__":
    main()
