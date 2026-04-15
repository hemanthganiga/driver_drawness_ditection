import argparse
import os
import sys
import time
import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from collections import deque

# Optional: disable pygame if not needed or not installed
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class EyeSleepDetector:
    def __init__(self, shape_predictor_path=None, source=0):
        # Load model path from script dir if unspecified
        if shape_predictor_path is None:
            shape_predictor_path = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")

        if not os.path.exists(shape_predictor_path):
            raise FileNotFoundError(f"Shape predictor model not found: {shape_predictor_path}")

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(shape_predictor_path)

        # EAR thresholds
        self.EYE_AR_THRESH = 0.23      # Critical sleep threshold
        self.EYE_AR_ALERT_THRESH = 0.27 # Warning threshold

        # Frame counters
        self.EYE_AR_CONSEC_FRAMES = 24  # Sleep confirmation frames
        self.warning_frames = 12        # Warning frames

        # Counters
        self.counter = 0
        self.warning_counter = 0

        # Status tracking
        self.ALERT = False
        self.WARNING = False

        # Audio setup
        self.alert_sound = None
        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
                self.load_alert_sounds()
            except Exception as e:
                print(f"Warning: pygame audio unavailable ({e}).")
        else:
            print("Warning: pygame not installed, alert sound disabled.")

        # EAR history for smoothing
        self.ear_history = deque(maxlen=10)
        self.source = source

        # Face/eye absence timer
        self.no_face_start = None
        self.no_face_alerted = False
        self.NO_FACE_ALERT_SECONDS = 3

        # Sleep-driven emergency mode
        self.sleep_start = None
        self.SLEEP_DRIVE_DELAY = 5
        self.in_self_driving = False
        self.parking_started = False

        # Time-based sleep confirmation
        self.EYE_AR_SECONDS = 2.0  # require 2 seconds of low EAR to trigger sleep state
        self.sleep_confirmed = False

    def load_alert_sounds(self):
        """Load alert sound from file or generate beep tone."""
        if not PYGAME_AVAILABLE:
            self.alert_sound = None
            return

        try:
            self.alert_sound = pygame.mixer.Sound("alert.wav")
        except Exception:
            self.generate_beep_sounds()

    def generate_beep_sounds(self):
        if not PYGAME_AVAILABLE:
            self.alert_sound = None
            return

        duration = 0.5
        sample_rate = 22050
        freq_critical = 800

        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        wave = np.sin(2 * np.pi * freq_critical * t) * 0.5

        st = (wave * 32767).astype(np.int16)
        self.alert_sound = pygame.mixer.Sound(buffer=st.tobytes())

    @staticmethod
    def eye_aspect_ratio(eye_points):
        A = dist.euclidean(eye_points[1], eye_points[5])
        B = dist.euclidean(eye_points[2], eye_points[4])
        C = dist.euclidean(eye_points[0], eye_points[3])
        if C == 0:
            return 0.0
        return (A + B) / (2.0 * C)

    @staticmethod
    def draw_eye_landmarks(frame, landmarks):
        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]

        cv2.polylines(frame, [np.array(left_eye, dtype=np.int32)], True, (0, 255, 0), 2)
        cv2.polylines(frame, [np.array(right_eye, dtype=np.int32)], True, (0, 255, 0), 2)

        return left_eye, right_eye

    def play_alert(self, alert_type="CRITICAL"):
        if self.alert_sound and PYGAME_AVAILABLE:
            self.alert_sound.play()

    def update_status(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)

        if len(faces) == 0:
            if self.no_face_start is None:
                self.no_face_start = time.time()

            no_face_time = time.time() - self.no_face_start

            if no_face_time >= self.NO_FACE_ALERT_SECONDS:
                status = "NO FACE > 3s- Automatic car driving mode"
                color = (0, 0, 255)
                if not self.no_face_alerted:
                    self.play_alert("CRITICAL")
                    self.no_face_alerted = True
            else:
                status = f"NO FACE ({int(no_face_time)}s)"
                color = (0, 165, 255)

            cv2.rectangle(frame, (5, 5), (450, 100), color, -1)
            cv2.putText(frame, status, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            return frame, status, 0.0

        self.no_face_start = None
        self.no_face_alerted = False

        face = faces[0]
        shape = self.predictor(gray, face)
        landmarks = np.array([[p.x, p.y] for p in shape.parts()])

        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]

        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        self.ear_history.append(ear)
        smooth_ear = np.mean(self.ear_history)

        left_eye_disp, right_eye_disp = self.draw_eye_landmarks(frame, landmarks)

        status = "EYES OPEN - AWAKE"
        color = (0, 255, 0)

        if smooth_ear < self.EYE_AR_ALERT_THRESH:
            self.warning_counter += 1
            self.counter = 0
            if self.warning_counter >= self.warning_frames:
                self.WARNING = True
                status = "EYES CLOSING - STAY ALERT!"
                color = (0, 165, 255)
                self.play_alert("WARNING")
        else:
            self.warning_counter = 0
            self.WARNING = False

        if smooth_ear < self.EYE_AR_THRESH:
            if self.sleep_start is None:
                self.sleep_start = time.time()

            sleep_duration = time.time() - self.sleep_start
            self.counter += 1

            # time-based confirmation for sleep
            if sleep_duration >= self.EYE_AR_SECONDS:
                self.sleep_confirmed = True
            else:
                self.sleep_confirmed = False

            if not self.sleep_confirmed:
                status = f"EYES CLOSED - WAIT {sleep_duration:.1f}s"
                color = (0, 255, 255)
            else:
                self.ALERT = True

                if sleep_duration >= self.SLEEP_DRIVE_DELAY:
                    if not self.in_self_driving:
                        self.in_self_driving = True
                        print("Auto self-driving mode engaged due to sleep detection.")

                    status = "AUTO SELF-DRIVING TO SAFE PARKING"
                    color = (0, 0, 255)
                    self.play_alert("CRITICAL")

                    if sleep_duration >= self.SLEEP_DRIVE_DELAY + 5 and not self.parking_started:
                        self.parking_started = True
                        print("Performing near-roadside parking maneuver...")

                    if self.parking_started:
                        status = "PARKING AT SAFE LOCATION"
                        color = (0, 0, 200)
                else:
                    status = "SLEEP DETECTED - WAKE UP!"
                    color = (0, 0, 255)
                    self.play_alert("CRITICAL")

                    cv2.circle(frame, (int(np.mean(left_eye_disp[:,0])), int(np.mean(left_eye_disp[:,1]))), 15, color, -1)
                    cv2.circle(frame, (int(np.mean(right_eye_disp[:,0])), int(np.mean(right_eye_disp[:,1]))), 15, color, -1)
        else:
            self.counter = 0
            self.ALERT = False
            self.sleep_start = None
            self.sleep_confirmed = False
            self.in_self_driving = False
            self.parking_started = False

        cv2.rectangle(frame, (5, 5), (450, 100), color, -1)
        cv2.putText(frame, f"EAR: {smooth_ear:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return frame, status, smooth_ear

    def open_capture(self, source):
        if isinstance(source, str) and source.isdigit():
            source_val = int(source)
        else:
            source_val = source

        print(f"Attempting to open source: {source_val}")
        cap = cv2.VideoCapture(source_val)
        if cap.isOpened():
            return cap

        if isinstance(source_val, int):
            for i in range(5):
                if i == source_val:
                    continue
                print(f"Trying fallback camera index {i}")
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    print(f"Using fallback camera {i}")
                    return cap

        raise RuntimeError(f"Cannot open source: {source_val}")

    def run(self):
        cap = self.open_capture(self.source)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("=== EYE SLEEP DETECTOR ===")
        print("Press 'q' to quit, 'r' to reset counters")

        while True:
            ret, frame = cap.read()
            if not ret:
                print('Frame read failed; stopping.')
                break

            frame = cv2.flip(frame, 1)
            result_frame, status, ear = self.update_status(frame)

            print(f"\rEAR: {ear:.3f} | Status: {status}", end="")

            cv2.imshow("Eye Sleep Detector", result_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.counter = 0
                self.warning_counter = 0
                self.ALERT = False
                self.WARNING = False
                print("\nCounters reset!")

        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description='Driver drowsiness detection')
    parser.add_argument('--source', default='0', help='Camera index or video file path (default 0)')
    parser.add_argument('--shape-model', default=None, help='Optional path to shape_predictor_68_face_landmarks.dat')
    return parser.parse_args()


def main():
    args = parse_args()
    detector = EyeSleepDetector(shape_predictor_path=args.shape_model, source=args.source)
    detector.run()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
