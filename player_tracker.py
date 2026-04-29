import cv2
import json
import numpy as np
import os
import shutil
import threading
import torch
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

torch.serialization.add_safe_globals([torch.nn.Module])
from ultralytics import YOLO
from modules.skeleton_tracker import SkeletonTracker
from modules.kalman_tracker import KalmanTracker
from modules.player_id_manager import PlayerIDManager
from modules.enhanced_player_tracker import EnhancedPlayerTracker
from violation_logger import get_violation_logger
from logger import get_logger

_BASE_DIR = Path(__file__).resolve().parent
_SCREENSHOTS_DIR = _BASE_DIR / 'violations' / 'screenshots'
_VIDEOS_DIR = _BASE_DIR / 'violations' / 'videos'

_log = get_logger("player_tracker")



def _play_alert():
    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(os.path.join(os.path.dirname(__file__), 'assets', 'alert_sound.mp3'))
        pygame.mixer.music.play()
        pygame.time.wait(1000)
        pygame.mixer.music.stop()
        pygame.mixer.quit()
    except Exception as e:
        get_logger("audio").warning(f"Alert sound failed: {e}")


class PlayerTracker:
    def __init__(self):
        # Initialize YOLO with optimized settings for speed
        self.yolo_model = YOLO('yolov8n.pt')
        self.yolo_model.overrides['verbose'] = False  # Disable verbose output
        
        self.skeleton_tracker = SkeletonTracker()
        self.id_manager = PlayerIDManager()
        self.enhanced_tracker = EnhancedPlayerTracker(max_disappeared=15, max_distance=100)  # Reduced for speed
        self.kalman_filters = {}
        
        # Initialize violation logger
        self.violation_logger = get_violation_logger()
        
        # Fast tracking optimizations
        self.frame_skip_counter = 0
        self.detection_interval = 2  # Run detection every 2nd frame
        self.last_detections = []  # Cache last detections
        self.prediction_cache = {}  # Cache predictions
        
        # 3-second video recording buffer (90 frames at 30fps)
        self.circular_buffer = deque(maxlen=90)  # 3 seconds of pre-violation context
        self.clean_frame_buffer = deque(maxlen=90)  # Clean frames without overlays
        
        # Load boundary configuration
        _config_path = Path(__file__).resolve().parent / 'config.json'
        try:
            with open(_config_path, 'r') as f:
                config = json.load(f)
            self.original_boundary_points = config['boundary_points']
            self.boundary_points = []
            _log.info(f"Loaded {len(self.original_boundary_points)} boundary points")
        except Exception as e:
            _log.error(f"ERROR loading boundary: {e}")
            self.original_boundary_points = []
            self.boundary_points = []

        # Initialize tracking state
        self.frame_count = 0
        self.active_violations = set()
        self.violation_records = {}
        self.untracked_players = set()
        
        # Background video completion system
        self.background_completion_active = False
        self.completion_thread = None

        # Fast violation tracking with reduced history
        self.violation_history = {}
        
        # Violation display system for referee
        self.violation_display = {
            'active': False,
            'player_id': None,
            'player_image': None,
            'start_frame': 0,
            'duration_frames': 20  # Reduced from 30 for faster updates
        }
        
        # Create directories
        _SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        _VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    def scale_boundary_points(self, scale_factor):
        self.boundary_points = sorted(
            [[int(p[0] * scale_factor), int(p[1] * scale_factor)] for p in self.original_boundary_points],
            key=lambda p: p[0]
        )
        _log.info(f"Boundary scaled x{scale_factor:.3f}: {self.boundary_points}")

    def is_point_below_boundary(self, point):
        """Fast boundary check with optimized calculations"""
        if len(self.boundary_points) < 2:
            return False
        
        x, y = point
        bp = self.boundary_points
        
        # Fast boundary checks for edge cases
        if x <= bp[0][0]:
            return y > bp[0][1]
        elif x >= bp[-1][0]:
            return y > bp[-1][1]
        
        # Binary search for faster point location (if many boundary points)
        if len(bp) > 10:
            left, right = 0, len(bp) - 1
            while left < right - 1:
                mid = (left + right) // 2
                if bp[mid][0] <= x:
                    left = mid
                else:
                    right = mid
            
            x1, y1 = bp[left]
            x2, y2 = bp[right]
        else:
            # Linear search for small boundary point sets
            for i in range(len(bp) - 1):
                x1, y1 = bp[i]
                x2, y2 = bp[i + 1]
                if x1 <= x <= x2:
                    break
        
        # Fast interpolation
        if x2 != x1:
            boundary_y = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
        else:
            boundary_y = y1
        
        return y > boundary_y

    def _get_stable_id(self, center_pos, bbox, yolo_id):
        kalman_preds = {sid: kf.predict() for sid, kf in self.kalman_filters.items()}
        stable_id = self.id_manager.get_stable_id(
            center_pos, bbox, yolo_id, self.frame_count, kalman_preds
        )
        if stable_id not in self.kalman_filters:
            self.kalman_filters[stable_id] = KalmanTracker(center_pos)
        else:
            self.kalman_filters[stable_id].update(center_pos)
        return stable_id

    def process_frame(self, frame):
        self.frame_count += 1
        self.frame_skip_counter += 1
        
        # Store clean frame (without overlays) for video recording
        self.clean_frame_buffer.append(frame.copy())
        
        # Store processed frame for pre-violation context (every frame for smooth video)
        self.circular_buffer.append(frame.copy())

        current_violations = set()
        
        # Skip detection on some frames, use predictions instead
        if self.frame_skip_counter >= self.detection_interval:
            self.frame_skip_counter = 0
            
            # Run full YOLO detection
            results = self.yolo_model.track(
                frame, persist=True, classes=[0], conf=0.4, iou=0.6, 
                tracker="bytetrack.yaml", verbose=False, imgsz=640  # Smaller image size for speed
            )
            
            detections = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                
                if boxes.id is not None:
                    # Vectorized processing for speed
                    bboxes = boxes.xyxy.cpu().numpy()
                    yolo_ids = boxes.id.int().cpu().numpy()
                    confs = boxes.conf.float().cpu().numpy()
                    
                    # Fast filtering using numpy
                    valid_mask = confs >= 0.4
                    bboxes = bboxes[valid_mask]
                    yolo_ids = yolo_ids[valid_mask]
                    confs = confs[valid_mask]
                    
                    for bbox, yolo_id, conf in zip(bboxes, yolo_ids, confs):
                        x1, y1, x2, y2 = bbox.astype(int)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                        
                        if x2 > x1 and y2 > y1:
                            detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'confidence': float(conf),
                                'yolo_id': int(yolo_id)
                            })
            
            self.last_detections = detections
            
        else:
            # Use cached detections with Kalman predictions for speed
            detections = self._predict_detections()
        
        # Fast Hungarian assignment
        if detections:
            tracks = self.enhanced_tracker.update_tracks(detections, frame)
            
            # Batch process all tracks for speed
            current_violations = self._batch_process_tracks(frame, tracks)

        self._handle_violations(frame, current_violations)
        self._cleanup_old_players()
        
        # Fast violation display
        frame = self._draw_violation_display(frame)
        
        return frame, current_violations
    
    def _predict_detections(self):
        """Use Kalman predictions to estimate positions between detections"""
        predicted_detections = []
        
        for detection in self.last_detections:
            yolo_id = detection['yolo_id']
            
            # Use cached prediction if available
            if yolo_id in self.prediction_cache:
                pred_center = self.prediction_cache[yolo_id]
            else:
                # Calculate predicted center from last bbox
                x1, y1, x2, y2 = detection['bbox']
                pred_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Estimate new bbox around predicted center
            bbox_w = detection['bbox'][2] - detection['bbox'][0]
            bbox_h = detection['bbox'][3] - detection['bbox'][1]
            
            new_x1 = max(0, pred_center[0] - bbox_w // 2)
            new_y1 = max(0, pred_center[1] - bbox_h // 2)
            new_x2 = new_x1 + bbox_w
            new_y2 = new_y1 + bbox_h
            
            predicted_detections.append({
                'bbox': (new_x1, new_y1, new_x2, new_y2),
                'confidence': detection['confidence'] * 0.8,  # Reduce confidence for predictions
                'yolo_id': yolo_id
            })
        
        return predicted_detections
    
    def _batch_process_tracks(self, frame, tracks):
        """Process all tracks in batch for better performance"""
        current_violations = set()
        
        # Pre-calculate violation history for all players
        for track in tracks:
            if track['frames_since_update'] > 0:
                continue
            
            stable_id = track['id']
            pid_key = str(stable_id)
            
            if pid_key not in self.violation_history:
                self.violation_history[pid_key] = {
                    'count': 0, 'last_frame': 0, 'ever_violated': False, 'timestamps': []
                }
        
        # Batch process all active tracks
        for track in tracks:
            if track['frames_since_update'] > 0:
                continue
            
            stable_id = track['id']
            x1, y1, x2, y2 = track['bbox']
            center_pos = track['center']
            
            # Fast violation check
            current_violations = self._fast_process_player(
                frame, stable_id, (x1, y1, x2, y2), center_pos, current_violations
            )
        
        return current_violations
    
    def _fast_process_player(self, frame, stable_id, bbox_tuple, center_pos, current_violations):
        """Fast player processing with minimal operations"""
        x1, y1, x2, y2 = bbox_tuple
        
        if stable_id in self.untracked_players:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 2)
            cv2.putText(frame, f"P{stable_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
            return current_violations

        pid_key = str(stable_id)
        hist = self.violation_history[pid_key]  # Already initialized in batch

        # Fast foot position - use center bottom of bbox if MediaPipe fails
        foot_pos, skeleton_drawn = self.skeleton_tracker.get_foot_position(
            frame, bbox_tuple, stable_id, self.frame_count
        )
        
        # If MediaPipe failed, use fast bbox bottom center
        if not skeleton_drawn:
            foot_pos = (center_pos[0], y2)

        # Fast violation check
        is_violation = self.is_point_below_boundary(foot_pos)
        if is_violation:
            current_violations.add(stable_id)
            # Reduced cooldown for faster response
            if self.frame_count - hist['last_frame'] > 15:  # Reduced from 30
                hist['count'] += 1
                hist['last_frame'] = self.frame_count
            hist['ever_violated'] = True

        # Fast drawing with minimal operations
        if is_violation:
            color = (0, 0, 255)
        elif hist['ever_violated']:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Simplified foot marker
        cv2.circle(frame, foot_pos, 4, (255, 255, 0) if is_violation else (0, 255, 0), -1)

        # Fast violation warning
        if is_violation:
            cx = (x1 + x2) // 2
            cv2.circle(frame, (cx, y1 - 20), 15, (0, 0, 255), -1)
            cv2.putText(frame, "!", (cx - 5, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Simplified label
        label = f"P{stable_id}"
        if is_violation:
            label += " VIOL!"
        if hist['count'] > 0:
            label += f" [{hist['count']}]"
        
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return current_violations
    

    def get_tracking_stats(self):
        """Get comprehensive tracking statistics including violation data"""
        hungarian_stats = self.enhanced_tracker.get_tracking_stats()
        violation_summary = self.violation_logger.get_violation_summary()
        
        stats = {
            'frame_count': self.frame_count,
            'total_violations': sum(hist['count'] for hist in self.violation_history.values()),
            'active_players': hungarian_stats['active_tracks'],
            'hungarian_active_tracks': hungarian_stats['active_tracks'],
            'hungarian_total_tracks': hungarian_stats['total_tracks'],
            'next_track_id': hungarian_stats['next_id'],
            # Violation statistics from logger
            'logged_violations': violation_summary['total_violations'],
            'unique_violating_players': violation_summary['unique_players'],
        }
        
        return stats
    
    def get_violation_report(self):
        """Get detailed violation report"""
        return self.violation_logger.get_violation_summary()
    
    def get_player_violation_history(self, player_id):
        """Get violation history for a specific player"""
        return self.violation_logger.get_player_violations(player_id)
    
    def export_violation_report(self, format_type="json"):
        """Export violation report to file"""
        return self.violation_logger.export_report(format_type)

    def _handle_violations(self, frame, current_violations):
        """Handle violation events with optimized recording"""
        for player_id in current_violations - self.active_violations:
            # New violation detected
            _log.info(f"Player {player_id} crossed boundary at frame {self.frame_count}")
            
            # Play alert sound
            threading.Thread(target=_play_alert, daemon=True).start()
            
            # Extract player image for referee display IMMEDIATELY
            player_image = self._extract_player_image(frame, player_id)
            
            # Ensure we always have a valid image
            if player_image is None or player_image.size == 0:
                _log.warning(f"Player image extraction failed, using fallback for player {player_id}")
                player_image = self._create_fallback_player_image(player_id)
            
            _log.info(f"Referee display active | Player {player_id} | Frame {self.frame_count}")
            self._activate_violation_display(player_id, player_image)

            # Fast screenshot save
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            screenshot_path = str(_SCREENSHOTS_DIR / f"player_{player_id}_violation_{self.frame_count}_{ts}.jpg")
            threading.Thread(target=cv2.imwrite, args=(screenshot_path, frame.copy()), daemon=True).start()
            
            # Initialize 3-second violation video record
            temp_video_path = str(_VIDEOS_DIR / f"temp_player_{player_id}_{ts}.mp4")
            self.violation_records[player_id] = {
                'clean_frames': list(self.clean_frame_buffer),  # Pre-violation clean frames
                'start_frame': self.frame_count,
                'screenshot_path': screenshot_path,
                'video_writer': None,
                'temp_path': temp_video_path,
                'frames_recorded': 0,
                'target_frames': 90  # 3 seconds at 30fps
            }
            
            # Get boundary point where violation occurred
            boundary_point = None
            try:
                # Find the player's foot position for boundary context
                foot_pos, _ = self.skeleton_tracker.get_foot_position(
                    frame, self._get_player_bbox(player_id), player_id, self.frame_count
                )
                if foot_pos:
                    boundary_point = foot_pos
            except Exception as e:
                _log.debug(f"Could not get foot position for boundary context: {e}")
            
            # Log the violation with comprehensive details
            violation_id = self.violation_logger.log_violation(
                player_id=player_id,
                frame_number=self.frame_count,
                screenshot_path=screenshot_path,
                video_path=None,
                boundary_point=boundary_point
            )
            
            # Store violation ID for later video path update
            self.violation_records[player_id]['violation_id'] = violation_id
            
            # Start video writer immediately
            self._init_video_writer(player_id, frame)

        # Record clean frames for ongoing violations (3-second duration)
        for player_id in list(self.violation_records.keys()):
            rec = self.violation_records[player_id]
            if rec['video_writer'] is not None and rec['frames_recorded'] < rec['target_frames']:
                # Get clean frame from buffer
                clean_frame = self.clean_frame_buffer[-1] if self.clean_frame_buffer else frame
                rec['video_writer'].write(clean_frame)
                rec['frames_recorded'] += 1
                
                # Auto-finalize after 3 seconds
                if rec['frames_recorded'] >= rec['target_frames']:
                    self._finalize_violation_video(player_id)
                    _log.info(f"3-second clip saved | Player {player_id}")

        # Handle ended violations (but continue recording until 3 seconds complete)
        for player_id in self.active_violations - current_violations:
            if player_id in self.violation_records:
                rec = self.violation_records[player_id]
                # Only finalize if we haven't reached 3 seconds yet
                if rec['frames_recorded'] < rec['target_frames']:
                    _log.info(f"Player {player_id} violation ended — recording continues to 3s")
                else:
                    self._finalize_violation_video(player_id)
                    _log.info(f"Violation ended | Player {player_id}")

        self.active_violations = current_violations.copy()

    def _init_video_writer(self, player_id, frame):
        """Initialize video writer for 3-second violation recording"""
        rec = self.violation_records[player_id]
        h, w = frame.shape[:2]
        
        # Use hardware-accelerated codec if available
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        rec['video_writer'] = cv2.VideoWriter(rec['temp_path'], fourcc, 30.0, (w, h))
        
        # Write available pre-violation clean frames
        pre_frames = rec['clean_frames']
        frames_written = 0
        
        if pre_frames:
            # Use up to 1 second of pre-violation frames (30 frames)
            start_idx = max(0, len(pre_frames) - 30)
            for pre_frame in pre_frames[start_idx:]:
                rec['video_writer'].write(pre_frame)
                frames_written += 1
        
        # If we don't have enough pre-violation frames (e.g., violation at start of video),
        # we'll record more frames during the violation to reach 3 seconds total
        rec['frames_recorded'] = frames_written
        rec['clean_frames'] = []  # Clear to save memory
        
        _log.info(f"Recording started | Player {player_id} | {frames_written} pre-violation frames")
    
    def _get_player_bbox(self, player_id):
        """Get player bounding box for a given player ID"""
        # Check enhanced tracker for current player position
        if hasattr(self, 'enhanced_tracker') and self.enhanced_tracker and hasattr(self.enhanced_tracker, 'tracks'):
            for track in self.enhanced_tracker.tracks.values():
                if track.get('id') == player_id and track.get('frames_since_update') == 0:
                    return track.get('bbox')
        
        # Fallback: check ID manager for player data
        if hasattr(self, 'id_manager') and self.id_manager:
            pid_data = self.id_manager.stable_players.get(player_id)
            if pid_data and isinstance(pid_data, dict):
                return pid_data.get('bbox')
        
        # Fallback: check last detections
        if hasattr(self, 'last_detections'):
            for detection in self.last_detections:
                if isinstance(detection, dict) and detection.get('yolo_id') == player_id:
                    return detection.get('bbox')
        
        return None
    
    def _finalize_violation_video(self, player_id):
        """Finalize violation video recording and update violation log"""
        rec = self.violation_records.pop(player_id, None)
        if not rec:
            return
        
        # Close video writer
        if rec['video_writer'] is not None:
            try:
                # If video is incomplete (less than 3 seconds), pad with last frame
                if rec['frames_recorded'] < rec['target_frames']:
                    _log.info(f"Padding video | Player {player_id} | {rec['frames_recorded']}/{rec['target_frames']} frames")
                    # Get the last clean frame from buffer or create a black frame
                    if self.clean_frame_buffer:
                        last_frame = self.clean_frame_buffer[-1]
                    else:
                        # Create a black frame as fallback
                        h, w = 720, 1280  # Default resolution
                        last_frame = np.zeros((h, w, 3), dtype=np.uint8)
                    
                    # Pad remaining frames with the last frame
                    remaining_frames = rec['target_frames'] - rec['frames_recorded']
                    for _ in range(remaining_frames):
                        rec['video_writer'].write(last_frame)
                    
                    _log.info(f"Added {remaining_frames} padding frames")
                
                rec['video_writer'].release()
                
                # Move temp file to final location
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                final_path = str(_VIDEOS_DIR / f"player_{player_id}_violation_{rec['start_frame']}_{ts}.mp4")
                shutil.move(rec['temp_path'], final_path)
                
                # Update violation log with final video path
                if 'violation_id' in rec:
                    # Update the violation log entry with the final video path
                    for violation in self.violation_logger.violation_log['violations']:
                        if violation['violation_id'] == rec['violation_id']:
                            violation['video_path'] = final_path
                            violation['status'] = 'completed'
                            break
                    
                    # Save updated log
                    self.violation_logger._save_log()
                    _log.info(f"Violation log updated | ID: {rec['violation_id']}")
                
                _log.info(f"Video saved | Player {player_id} | {final_path}")
                
            except Exception as e:
                _log.error(f"Failed to finalize video for player {player_id}: {e}")



    
    def _cleanup_old_players(self):
        for stable_id in self.id_manager.cleanup_old_players(self.frame_count):
            if stable_id in self.violation_records:
                self._finalize_violation_video(stable_id)
            self.active_violations.discard(stable_id)
            self.kalman_filters.pop(stable_id, None)
    


    def _extract_player_image(self, frame, player_id):
        """Extract player image from frame for violation display"""
        try:
            # Find the player's current bounding box from active tracks
            player_bbox = None
            
            # Check enhanced tracker for current player position
            if hasattr(self, 'enhanced_tracker') and self.enhanced_tracker and hasattr(self.enhanced_tracker, 'tracks'):
                for track in self.enhanced_tracker.tracks.values():
                    if track.get('id') == player_id and track.get('frames_since_update') == 0:
                        player_bbox = track.get('bbox')
                        break
            
            # Fallback: check ID manager for player data
            if not player_bbox and hasattr(self, 'id_manager') and self.id_manager:
                pid_data = self.id_manager.stable_players.get(player_id)
                if pid_data and isinstance(pid_data, dict):
                    player_bbox = pid_data.get('bbox')
            
            # Fallback: check last detections
            if not player_bbox and hasattr(self, 'last_detections'):
                for detection in self.last_detections:
                    if isinstance(detection, dict) and detection.get('yolo_id') == player_id:
                        player_bbox = detection.get('bbox')
                        break
            
            # If still no bbox found, create a fallback image
            if not player_bbox:
                _log.warning(f"No bbox found for player {player_id}, using fallback image")
                return self._create_fallback_player_image(player_id)
            
            # Validate bbox format
            if not isinstance(player_bbox, (list, tuple)) or len(player_bbox) != 4:
                print(f"[ERROR] Invalid bbox format for player {player_id}: {player_bbox}")
                return self._create_fallback_player_image(player_id)
            
            x1, y1, x2, y2 = map(int, player_bbox)
            
            # Ensure bbox is within frame bounds and valid
            h, w = frame.shape[:2]
            if x1 >= x2 or y1 >= y2 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
                return self._create_fallback_player_image(player_id)
            
            # Clamp bbox to frame bounds
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))
            
            # Add padding around player (but keep within bounds)
            padding = 20
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(w, x2 + padding)
            y2_pad = min(h, y2 + padding)
            
            # Ensure padded region is valid
            if x1_pad >= x2_pad or y1_pad >= y2_pad:
                print(f"[ERROR] Invalid padded region for player {player_id}")
                return self._create_fallback_player_image(player_id)
            
            # Extract player region
            player_img = frame[y1_pad:y2_pad, x1_pad:x2_pad].copy()
            
            # Validate extracted image
            if player_img is None or player_img.size == 0 or len(player_img.shape) != 3:
                print(f"[ERROR] Invalid extracted image for player {player_id}")
                return self._create_fallback_player_image(player_id)
            
            img_h, img_w = player_img.shape[:2]
            if img_h <= 0 or img_w <= 0:
                print(f"[ERROR] Empty player image for player {player_id}")
                return self._create_fallback_player_image(player_id)
            
            # Resize to standard size for display (maintain aspect ratio)
            target_w, target_h = 200, 300
            scale = min(target_w / img_w, target_h / img_h)
            new_w = max(1, int(img_w * scale))
            new_h = max(1, int(img_h * scale))
            
            # Resize the image
            try:
                player_img_resized = cv2.resize(player_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            except cv2.error:
                return self._create_fallback_player_image(player_id)
            
            # Create a canvas with target size and center the image
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            # Set canvas to a dark blue background instead of black
            canvas[:] = (50, 50, 100)
            
            start_y = max(0, (target_h - new_h) // 2)
            start_x = max(0, (target_w - new_w) // 2)
            
            # Ensure we don't exceed canvas bounds
            end_y = min(target_h, start_y + new_h)
            end_x = min(target_w, start_x + new_w)
            crop_h = end_y - start_y
            crop_w = end_x - start_x
            
            # Place the resized image on the canvas
            if crop_h > 0 and crop_w > 0:
                canvas[start_y:end_y, start_x:end_x] = player_img_resized[:crop_h, :crop_w]
            
            return canvas
            
        except Exception as e:
            print(f"[ERROR] Failed to extract player image for {player_id}: {e}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_player_image(player_id)
    
    def _create_fallback_player_image(self, player_id):
        """Create a fallback image when player extraction fails"""
        try:
            target_w, target_h = 200, 300
            fallback_image = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            # Use a more visible background color instead of black
            fallback_image[:] = (40, 40, 80)  # Dark blue background
            
            # Add a border
            cv2.rectangle(fallback_image, (5, 5), (target_w-5, target_h-5), (255, 255, 255), 3)
            
            # Add player silhouette/icon
            center_x, center_y = target_w // 2, target_h // 2
            
            # Draw a simple player figure
            # Head
            cv2.circle(fallback_image, (center_x, center_y - 60), 25, (200, 200, 200), -1)
            # Body
            cv2.rectangle(fallback_image, (center_x - 20, center_y - 35), (center_x + 20, center_y + 40), (200, 200, 200), -1)
            # Arms
            cv2.rectangle(fallback_image, (center_x - 35, center_y - 20), (center_x - 20, center_y + 10), (200, 200, 200), -1)
            cv2.rectangle(fallback_image, (center_x + 20, center_y - 20), (center_x + 35, center_y + 10), (200, 200, 200), -1)
            # Legs
            cv2.rectangle(fallback_image, (center_x - 15, center_y + 40), (center_x - 5, center_y + 80), (200, 200, 200), -1)
            cv2.rectangle(fallback_image, (center_x + 5, center_y + 40), (center_x + 15, center_y + 80), (200, 200, 200), -1)
            
            # Add text with better positioning
            cv2.putText(fallback_image, f"Player {player_id}", (20, target_h - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(fallback_image, "VIOLATION!", (20, target_h - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            return fallback_image
        except Exception as e:
            print(f"[ERROR] Failed to create fallback image: {e}")
            # Return a simple colored rectangle as last resort
            simple_fallback = np.full((300, 200, 3), (0, 0, 255), dtype=np.uint8)
            cv2.putText(simple_fallback, f"P{player_id}", (50, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            return simple_fallback
    
    def _activate_violation_display(self, player_id, player_image):
        """Activate violation display for referee"""
        # Ensure we always have a valid image
        if player_image is None or player_image.size == 0:
            print(f"[WARNING] Invalid player image provided, creating fallback for player {player_id}")
            player_image = self._create_fallback_player_image(player_id)
        
        # Validate image dimensions
        if len(player_image.shape) != 3 or player_image.shape[0] <= 0 or player_image.shape[1] <= 0:
            _log.warning(f"Invalid image dimensions for player {player_id}, using fallback")
            player_image = self._create_fallback_player_image(player_id)
        
        self.violation_display = {
            'active': True,
            'player_id': player_id,
            'player_image': player_image,
            'start_frame': self.frame_count,
            'duration_frames': 60
        }
        _log.info(f"Referee display active | Player {player_id}")
    
    def _draw_violation_display(self, frame):
        """Draw violation display overlay for referee"""
        if not self.violation_display['active']:
            return frame
        
        # Check if display duration has expired
        frames_elapsed = self.frame_count - self.violation_display['start_frame']
        if frames_elapsed >= self.violation_display['duration_frames']:
            self.violation_display['active'] = False
            _log.info(f"Referee display ended | Player {self.violation_display['player_id']}")
            return frame
        
        player_img = self.violation_display['player_image']
        player_id = self.violation_display['player_id']
        
        # Always ensure we have a valid image - create fallback if needed
        if player_img is None or player_img.size == 0:
            print(f"[WARNING] Invalid player image for display - creating fallback")
            player_img = self._create_fallback_player_image(player_id)
        
        try:
            # Position for display (top-right corner)
            frame_h, frame_w = frame.shape[:2]
            display_w, display_h = player_img.shape[1], player_img.shape[0]
            margin = 20
            
            display_x = frame_w - display_w - margin
            display_y = margin
            
            # Ensure display area is within frame bounds
            if display_x < 0 or display_y < 0 or display_x + display_w > frame_w or display_y + display_h > frame_h:
                print(f"[WARNING] Display area out of bounds - adjusting position")
                display_x = max(0, min(display_x, frame_w - display_w))
                display_y = max(0, min(display_y, frame_h - display_h))
                # If still doesn't fit, resize the image
                if display_x + display_w > frame_w or display_y + display_h > frame_h:
                    max_w = frame_w - margin * 2
                    max_h = frame_h - margin * 2 - 80  # Leave space for text
                    scale = min(max_w / display_w, max_h / display_h)
                    new_w = max(50, int(display_w * scale))
                    new_h = max(50, int(display_h * scale))
                    player_img = cv2.resize(player_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    display_w, display_h = new_w, new_h
                    display_x = frame_w - display_w - margin
                    display_y = margin
            
            # Create background with thick red border
            border_thickness = 8
            bg_color = (0, 0, 255)  # Red background
            
            # Draw thick red background rectangle
            cv2.rectangle(frame, 
                         (display_x - border_thickness, display_y - border_thickness),
                         (display_x + display_w + border_thickness, display_y + display_h + border_thickness + 80),
                         bg_color, -1)
            
            # Draw white inner border for contrast
            cv2.rectangle(frame,
                         (display_x - 4, display_y - 4),
                         (display_x + display_w + 4, display_y + display_h + 4),
                         (255, 255, 255), 4)
            
            # Overlay player image - ensure it's valid
            if player_img is not None and len(player_img.shape) == 3:
                img_h, img_w = player_img.shape[:2]
                if img_h > 0 and img_w > 0:
                    # Ensure the player image fits in the display area
                    end_y = min(display_y + img_h, frame_h)
                    end_x = min(display_x + img_w, frame_w)
                    
                    # Crop player image if necessary
                    crop_h = end_y - display_y
                    crop_w = end_x - display_x
                    
                    if crop_h > 0 and crop_w > 0:
                        frame[display_y:end_y, display_x:end_x] = player_img[:crop_h, :crop_w]
            
            # Add violation text with larger, more visible font
            text_y = display_y + display_h + 20
            
            # "VIOLATION!" text with shadow effect
            shadow_offset = 2
            cv2.putText(frame, "VIOLATION!", (display_x + shadow_offset, text_y + shadow_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)  # Shadow
            cv2.putText(frame, "VIOLATION!", (display_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)  # Main text
            
            # Player ID text with shadow
            player_text = f"Player {player_id}"
            cv2.putText(frame, player_text, (display_x + shadow_offset, text_y + 35 + shadow_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)  # Shadow
            cv2.putText(frame, player_text, (display_x, text_y + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # Main text
            
            # Add blinking effect for attention (faster blink)
            blink_interval = 8  # Blink every 8 frames (faster)
            if frames_elapsed % blink_interval < (blink_interval // 2):
                # Draw bright yellow flashing border
                cv2.rectangle(frame,
                             (display_x - border_thickness - 2, display_y - border_thickness - 2),
                             (display_x + display_w + border_thickness + 2, display_y + display_h + border_thickness + 82),
                             (0, 255, 255), 6)  # Bright yellow
            
            # Add warning icon in corner
            icon_size = 30
            icon_x = display_x + display_w - icon_size
            icon_y = display_y
            
            # Draw warning triangle
            triangle_pts = np.array([
                [icon_x + icon_size//2, icon_y],
                [icon_x, icon_y + icon_size],
                [icon_x + icon_size, icon_y + icon_size]
            ], np.int32)
            
            cv2.fillPoly(frame, [triangle_pts], (0, 255, 255))  # Yellow triangle
            cv2.putText(frame, "!", (icon_x + icon_size//2 - 8, icon_y + icon_size - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
            

            
        except Exception as e:
            _log.error(f"Failed to draw violation display: {e}")
            
            # Draw a simple text-based violation alert as fallback
            try:
                frame_h, frame_w = frame.shape[:2]
                alert_x = frame_w - 300
                alert_y = 50
                
                # Red background
                cv2.rectangle(frame, (alert_x, alert_y), (alert_x + 280, alert_y + 100), (0, 0, 255), -1)
                cv2.rectangle(frame, (alert_x, alert_y), (alert_x + 280, alert_y + 100), (255, 255, 255), 3)
                
                # Text
                cv2.putText(frame, "VIOLATION!", (alert_x + 20, alert_y + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(frame, f"Player {player_id}", (alert_x + 20, alert_y + 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            except Exception as fallback_err:
                _log.debug(f"Fallback violation display also failed: {fallback_err}")
        
        return frame

    def shutdown_gracefully(self):
        """Gracefully shutdown tracker and ensure all videos are completed"""
        _log.info("Gracefully shutting down tracker...")
        
        # Complete all ongoing video recordings
        incomplete_recordings = []
        for player_id, rec in self.violation_records.items():
            if rec['video_writer'] is not None and rec['frames_recorded'] < rec['target_frames']:
                incomplete_recordings.append((player_id, rec))
        
        if incomplete_recordings:
            _log.info(f"Found {len(incomplete_recordings)} incomplete video recordings")
            
            # Start background completion for incomplete videos
            self.background_completion_active = True
            self.completion_thread = threading.Thread(
                target=self._complete_videos_in_background, 
                args=(incomplete_recordings,), 
                daemon=False  # Don't make it daemon so it completes before exit
            )
            self.completion_thread.start()
            
            # Wait for completion (max 5 seconds)
            self.completion_thread.join(timeout=5.0)
            
            if self.completion_thread.is_alive():
                _log.warning("Background video completion taking too long, forcing finalization")
                self.background_completion_active = False
        
        # Finalize any remaining recordings
        for player_id in list(self.violation_records.keys()):
            self._finalize_violation_video(player_id)
        
        _log.info("Tracker shutdown complete")
    
    def _complete_videos_in_background(self, incomplete_recordings):
        """Complete video recordings in background thread"""
        _log.info(f"Background completion started for {len(incomplete_recordings)} videos")
        
        for player_id, rec in incomplete_recordings:
            if not self.background_completion_active:
                break
                
            try:
                if rec['video_writer'] is not None:
                    # Get last available frame for padding
                    if self.clean_frame_buffer:
                        padding_frame = self.clean_frame_buffer[-1].copy()
                    else:
                        # Create black frame as fallback
                        h, w = 720, 1280
                        padding_frame = np.zeros((h, w, 3), dtype=np.uint8)
                        cv2.putText(padding_frame, f"Player {player_id} Violation", 
                                   (w//2-200, h//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                    
                    # Complete the video to 3 seconds
                    remaining_frames = rec['target_frames'] - rec['frames_recorded']
                    _log.info(f"Completing video | Player {player_id} | {remaining_frames} frames remaining")
                    
                    for i in range(remaining_frames):
                        if not self.background_completion_active:
                            break
                        rec['video_writer'].write(padding_frame)
                        rec['frames_recorded'] += 1
                        
                        # Small delay to prevent overwhelming the system
                        if i % 10 == 0:
                            threading.Event().wait(0.01)
                    
                    _log.info(f"Background video completed | Player {player_id}")
                    
            except Exception as e:
                _log.error(f"Background completion failed | Player {player_id}: {e}")
        
        self.background_completion_active = False
        _log.info("Background video completion finished")

    def draw_boundary(self, frame):
        if len(self.boundary_points) > 1:
            pts = np.array(self.boundary_points, np.int32)
            cv2.polylines(frame, [pts], False, (0, 255, 255), 2)
            for pt in self.boundary_points:
                cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1)
            cv2.putText(frame, "BOUNDARY", (self.boundary_points[0][0], self.boundary_points[0][1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return frame


def main():
    tracker = PlayerTracker()
    
    # Use default video or first available video
    assets_dir = Path(__file__).parent / "assets"
    video_files = list(assets_dir.glob("*.mp4"))
    if not video_files:
        print("Error: No video files found in assets/ directory")
        return
    
    video_path = str(video_files[0])
    cap = cv2.VideoCapture(video_path)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("Error: Could not open video")
        return

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Could not read first frame")
        return

    orig_h, orig_w = first_frame.shape[:2]
    scale = 1280 / float(orig_w)
    tracker.scale_boundary_points(scale)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cv2.namedWindow('Player Tracking', cv2.WINDOW_NORMAL)
    print("Controls:")
    print("  'q' - Quit")
    print("  '0-9' - Toggle player tracking")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        frame = tracker.draw_boundary(frame)
        frame, violations = tracker.process_frame(frame)

        # Enhanced status display
        stats = tracker.get_tracking_stats()
        mp_status = "Active" if tracker.skeleton_tracker.mediapipe_working else "Inactive"
        
        status_lines = [
            f"Frame: {tracker.frame_count}",
            f"Mode: HUNGARIAN",
            f"Players: {stats.get('hungarian_active_tracks', 0)}",
            f"Violations: {len(violations)}",
            f"Total Violations: {stats['total_violations']}",
            f"MediaPipe: {mp_status}",
        ]
        
        # Dynamic status box height
        box_height = 30 + len(status_lines) * 22
        cv2.rectangle(frame, (10, 10), (350, box_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, box_height), (255, 255, 255), 1)
        
        for i, text in enumerate(status_lines):
            color = (0, 255, 0)  # Always green for Hungarian mode
            cv2.putText(frame, text, (18, 32 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow('Player Tracking', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif ord('0') <= key <= ord('9'):
            pid = key - ord('0')
            if pid in tracker.untracked_players:
                tracker.untracked_players.remove(pid)
            else:
                tracker.untracked_players.add(pid)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[INFO] Tracking stopped by user")
