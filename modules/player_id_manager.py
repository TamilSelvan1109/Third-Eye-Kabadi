import math
import numpy as np
from .kalman_tracker import KalmanTracker
from .global_id_registry import GlobalIDRegistry
from .trajectory_validator import TrajectoryValidator

class PlayerIDManager:
    def __init__(self):
        self.stable_players = {}
        self.next_stable_id = 1
        self.max_frames_missing = 60
        self.max_predicted_frames = 20
        
        # Enhanced ID management
        self.global_registry = GlobalIDRegistry()
        self.trajectory_validator = TrajectoryValidator()

    def _dist(self, a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def _bbox_area_ratio(self, old_bbox, new_bbox):
        ox1, oy1, ox2, oy2 = old_bbox
        nx1, ny1, nx2, ny2 = new_bbox
        old_area = (ox2 - ox1) * (oy2 - oy1)
        new_area = (nx2 - nx1) * (ny2 - ny1)
        if old_area == 0 or new_area == 0:
            return True
        return 0.5 <= new_area / old_area <= 1.5

    def _update_player(self, stable_id, center_pos, bbox, yolo_id, frame_count):
        # Validate movement before updating
        if not self.trajectory_validator.validate_movement(stable_id, center_pos):
            print(f"[WARNING] Invalid movement detected for player {stable_id}")
            return False
            
        velocity = self._dist(self.stable_players[stable_id]['position'], center_pos)
        self.stable_players[stable_id].update({
            'position': center_pos, 'last_seen': frame_count,
            'yolo_id': yolo_id, 'bbox': bbox,
            'velocity': velocity, 'predicted_frames': 0
        })
        
        # Update trajectory
        self.trajectory_validator.add_position(stable_id, center_pos)
        return True

    def get_stable_id(self, center_pos, bbox, yolo_id, frame_count, kalman_predictions=None, frame=None):
        kalman_predictions = kalman_predictions or {}

        # Priority 1: YOLO ID match + position check
        if yolo_id is not None:
            for sid, data in self.stable_players.items():
                if data.get('yolo_id') == yolo_id:
                    if self._dist(center_pos, data['position']) < 250 and self._bbox_area_ratio(data['bbox'], bbox):
                        if self._update_player(sid, center_pos, bbox, yolo_id, frame_count):
                            return sid

        # Priority 2: Nearest position
        best_id, best_dist = None, float('inf')
        for sid, data in self.stable_players.items():
            ref_pos = kalman_predictions.get(sid, data['position'])
            d = self._dist(center_pos, ref_pos)
            if d < 150 and self._bbox_area_ratio(data['bbox'], bbox) and d < best_dist:
                best_dist, best_id = d, sid

        if best_id is not None:
            if self._update_player(best_id, center_pos, bbox, yolo_id, frame_count):
                return best_id

        # Create new player
        new_id = self.next_stable_id
        self.next_stable_id += 1
        self.stable_players[new_id] = {
            'position': center_pos, 'last_seen': frame_count,
            'yolo_id': yolo_id, 'bbox': bbox,
            'velocity': 0, 'predicted_frames': 0
        }
        
        # Initialize trajectory
        self.trajectory_validator.add_position(new_id, center_pos)
        
        return new_id

    def cleanup_old_players(self, frame_count):
        to_remove = [
            sid for sid, data in self.stable_players.items()
            if (frame_count - data['last_seen'] > self.max_frames_missing or
                data.get('predicted_frames', 0) > self.max_predicted_frames)
        ]
        for sid in to_remove:
            # Clean up trajectory data
            self.trajectory_validator.remove_player(sid)
            del self.stable_players[sid]
        return to_remove
    
    def register_player_features(self, stable_id, features):
        """Register player features for cross-session recognition"""
        if features is not None:
            self.global_registry.register_player(stable_id, features)
    
    def find_existing_player_by_features(self, features, threshold=0.75):
        """Find existing player by appearance features"""
        return self.global_registry.find_existing_player(features, threshold)
