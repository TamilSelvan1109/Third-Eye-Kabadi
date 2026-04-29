import cv2
import numpy as np
from pathlib import Path

_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task")

# PoseLandmarker landmark connections (same indices as BlazePose)
_CONNECTIONS = [
    (11, 12),               # shoulders
    (11, 23), (12, 24),     # shoulder → hip
    (23, 24),               # hips
    (11, 13), (13, 15),     # left arm
    (12, 14), (14, 16),     # right arm
    (23, 25), (25, 27),     # left thigh + shin
    (27, 29), (29, 31),     # left shin + foot
    (24, 26), (26, 28),     # right thigh + shin
    (28, 30), (30, 32),     # right shin + foot
]

_JOINT_INDICES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

_PLAYER_COLORS = [
    (0, 255, 0),    # green
    (255, 128, 0),  # orange
    (0, 128, 255),  # blue
    (255, 255, 0),  # yellow
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (128, 255, 0),  # lime
    (255, 0, 128),  # pink
]


class SkeletonTracker:
    def __init__(self):
        self.mediapipe_working = False
        self.landmarker = None
        self._cache = {}       # {player_id: {foot_pos, skeleton_drawn, pose_points, last_frame}}
        self._interval = 2     # re-run every N frames per player
        self._init_mediapipe()

    def _init_mediapipe(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options as bo

            options = vision.PoseLandmarkerOptions(
                base_options=bo.BaseOptions(model_asset_path=_MODEL_PATH),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
            self.mediapipe_working = True
            print(f"[SkeletonTracker] PoseLandmarker ready — {_MODEL_PATH}")
        except Exception as e:
            print(f"[SkeletonTracker] PoseLandmarker FAILED: {e}")
            self.mediapipe_working = False

    def get_foot_position(self, frame, bbox, player_id, frame_count):
        """Returns (foot_pos, skeleton_drawn). Draws skeleton onto frame (BGR)."""
        cached = self._cache.get(player_id)
        age = (frame_count - cached['last_frame']) if cached else self._interval

        if cached and age < self._interval:
            if cached['pose_points']:
                self._draw_skeleton(frame, cached['pose_points'], player_id)
            return cached['foot_pos'], cached['skeleton_drawn']

        foot_pos, skeleton_drawn, pose_points = self._run_mediapipe(frame, bbox, player_id)
        self._cache[player_id] = {
            'foot_pos': foot_pos,
            'skeleton_drawn': skeleton_drawn,
            'pose_points': pose_points,
            'last_frame': frame_count,
        }
        return foot_pos, skeleton_drawn

    def draw_foot_marker(self, frame, foot_pos, skeleton_drawn, is_violation):
        """Draw foot dot + MP/YOLO label. Call AFTER get_foot_position."""
        fx, fy = int(foot_pos[0]), int(foot_pos[1])
        dot_color = (0, 255, 255) if skeleton_drawn else (255, 0, 255)
        label = "MP" if skeleton_drawn else "YOLO"

        cv2.circle(frame, (fx, fy), 9, dot_color, -1)
        cv2.circle(frame, (fx, fy), 12, (255, 255, 255), 2)
        cv2.putText(frame, label, (fx - 12, fy + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, dot_color, 2)
        if is_violation:
            cv2.circle(frame, (fx, fy), 16, (0, 0, 255), 3)


    def _run_mediapipe(self, frame, bbox, player_id):
        x1, y1, x2, y2 = bbox
        fallback = (int((x1 + x2) / 2), int(y1 + (y2 - y1) * 0.92))

        if not self.mediapipe_working or self.landmarker is None:
            return fallback, False, None

        pad = 30
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(frame.shape[1], x2 + pad)
        cy2 = min(frame.shape[0], y2 + pad)

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 20:
            return fallback, False, None

        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_image)
        except Exception as e:
            print(f"[SkeletonTracker] detect error: {e}")
            return fallback, False, None

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return fallback, False, None

        lms = result.pose_landmarks[0]   # first (only) pose
        ch, cw = crop.shape[:2]

        # Normalised crop coords → full-frame pixel coords
        pose_points = []
        for lm in lms:
            px = int(cx1 + lm.x * cw)
            py = int(cy1 + lm.y * ch)
            vis = lm.visibility if hasattr(lm, 'visibility') else 1.0
            pose_points.append((px, py, vis))

        self._draw_skeleton(frame, pose_points, player_id)

        foot_pos = self._best_foot(lms, cx1, cy1, cw, ch)
        if foot_pos is None:
            foot_pos = fallback

        return foot_pos, True, pose_points

    def _best_foot(self, lms, cx1, cy1, cw, ch):
        candidates = []
        for idx in [31, 32, 27, 28, 29, 30]:   # toes → ankles → heels
            if idx < len(lms):
                lm = lms[idx]
                vis = lm.visibility if hasattr(lm, 'visibility') else 1.0
                if vis > 0.05:
                    fx = int(cx1 + lm.x * cw)
                    fy = int(cy1 + lm.y * ch)
                    candidates.append((fx, fy))
        if not candidates:
            return None
        return max(candidates, key=lambda p: p[1])  # lowest on screen = highest y

    def _draw_skeleton(self, frame, pose_points, player_id):
        if not pose_points:
            return
        color = _PLAYER_COLORS[player_id % len(_PLAYER_COLORS)]
        n = len(pose_points)

        for s, e in _CONNECTIONS:
            if s < n and e < n and pose_points[s][2] > 0.05 and pose_points[e][2] > 0.05:
                cv2.line(frame,
                         (pose_points[s][0], pose_points[s][1]),
                         (pose_points[e][0], pose_points[e][1]),
                         color, 3)

        for idx in _JOINT_INDICES:
            if idx < n and pose_points[idx][2] > 0.05:
                x, y = pose_points[idx][0], pose_points[idx][1]
                cv2.circle(frame, (x, y), 5, color, -1)
                cv2.circle(frame, (x, y), 7, (255, 255, 255), 1)
