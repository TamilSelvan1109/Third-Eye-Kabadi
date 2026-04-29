import numpy as np
import cv2
from .hungarian_assigner import HungarianAssigner
from .kalman_tracker import KalmanTracker


class EnhancedPlayerTracker:
    """Enhanced player tracking with Hungarian algorithm for optimal assignment"""
    
    def __init__(self, max_disappeared=30, max_distance=150):
        self.hungarian_assigner = HungarianAssigner()
        self.reid_tracker = None  # ReID not used in current pipeline
        
        # Tracking parameters
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        
        # Player tracking state
        self.tracks = {}  # {track_id: track_data}
        self.next_track_id = 1
        
        # Cost function weights
        self.position_weight = 0.4
        self.appearance_weight = 0.3
        self.motion_weight = 0.2
        self.size_weight = 0.1
        
    def update_tracks(self, detections, frame):
        """
        Update tracks using Hungarian algorithm for optimal assignment
        
        Args:
            detections: List of detection dicts with 'bbox', 'confidence', 'yolo_id'
            frame: Current frame for appearance features
            
        Returns:
            List of updated tracks with assignments
        """
        if not detections:
            self._age_tracks()
            return list(self.tracks.values())
            
        if not self.tracks:
            # Initialize first tracks
            for det in detections:
                self._create_new_track(det, frame)
            return list(self.tracks.values())
        
        # Build cost matrix
        cost_matrix = self._build_cost_matrix(detections, frame)
        
        # Apply Hungarian algorithm
        matched, unmatched_dets, unmatched_tracks = self.hungarian_assigner.assign(cost_matrix)
        
        # Snapshot key list ONCE before any mutation
        track_ids_snapshot = list(self.tracks.keys())

        # Update matched tracks
        for det_idx, track_idx in matched:
            track_id = track_ids_snapshot[track_idx]
            self._update_track(track_id, detections[det_idx], frame)

        # Handle unmatched detections (new tracks)
        for det_idx in unmatched_dets:
            self._create_new_track(detections[det_idx], frame)

        # Age unmatched tracks
        for track_idx in unmatched_tracks:
            track_id = track_ids_snapshot[track_idx]
            if track_id in self.tracks:
                self.tracks[track_id]['frames_since_update'] += 1
        
        # Remove old tracks
        self._remove_old_tracks()
        
        return list(self.tracks.values())
    
    def _build_cost_matrix(self, detections, frame):
        """Build cost matrix for Hungarian assignment"""
        num_detections = len(detections)
        num_tracks = len(self.tracks)
        
        if num_detections == 0 or num_tracks == 0:
            return np.array([])
        
        # Initialize with high but finite cost instead of infinity
        max_cost = 1000.0
        cost_matrix = np.full((num_detections, num_tracks), max_cost)
        track_ids = list(self.tracks.keys())
        
        for det_idx, detection in enumerate(detections):
            det_center = self._get_bbox_center(detection['bbox'])
            det_bbox = detection['bbox']
            
            for track_idx, track_id in enumerate(track_ids):
                track = self.tracks[track_id]
                
                # Skip if track is too old
                if track['frames_since_update'] > 5:
                    continue
                
                # Calculate distance for initial filtering
                if track['positions']:
                    track_center = track['positions'][-1]
                    distance = np.linalg.norm(np.array(det_center) - np.array(track_center))
                    
                    # If distance is too large, use high cost but not infinite
                    if distance > self.max_distance:
                        cost_matrix[det_idx, track_idx] = max_cost * 0.9
                        continue
                
                # Calculate individual costs
                try:
                    position_cost = self._calculate_position_cost(det_center, track)
                    appearance_cost = self._calculate_appearance_cost(detection, track, frame)
                    motion_cost = self._calculate_motion_cost(detection, track)
                    size_cost = self._calculate_size_cost(det_bbox, track['bbox'])
                    
                    # Weighted total cost (normalized to reasonable range)
                    total_cost = (
                        self.position_weight * position_cost +
                        self.appearance_weight * appearance_cost +
                        self.motion_weight * motion_cost +
                        self.size_weight * size_cost
                    )
                    
                    # Ensure cost is finite and reasonable
                    total_cost = max(0.0, min(total_cost, max_cost * 0.8))
                    cost_matrix[det_idx, track_idx] = total_cost
                    
                except Exception as e:
                    print(f"[WARNING] Cost calculation failed: {e}")
                    cost_matrix[det_idx, track_idx] = max_cost * 0.5
        
        return cost_matrix
    
    def _calculate_position_cost(self, det_center, track):
        """Calculate position-based cost"""
        try:
            # Use last known position (do NOT call predict() here — it mutates Kalman state)
            predicted_pos = track['positions'][-1] if track['positions'] else track['center']
            distance = np.linalg.norm(np.array(det_center) - np.array(predicted_pos))
            return min(1.0, distance / self.max_distance)  # Normalize to [0, 1] and cap
        except Exception as e:
            print(f"[WARNING] Position cost calculation failed: {e}")
            return 0.5  # Return neutral cost on error
    
    def _calculate_appearance_cost(self, detection, track, frame):
        """Appearance cost — ReID not active, return neutral cost"""
        return 0.5
    
    def _calculate_motion_cost(self, detection, track):
        """Calculate motion-based cost"""
        if len(track['positions']) < 2:
            return 0.5  # Neutral cost for tracks without motion history
        
        # Calculate expected velocity
        recent_positions = track['positions'][-2:]
        expected_velocity = np.array(recent_positions[-1]) - np.array(recent_positions[-2])
        
        # Calculate actual velocity
        det_center = self._get_bbox_center(detection['bbox'])
        actual_velocity = np.array(det_center) - np.array(recent_positions[-1])
        
        # Velocity difference as cost
        velocity_diff = np.linalg.norm(actual_velocity - expected_velocity)
        return min(1.0, velocity_diff / 100.0)  # Normalize and cap at 1.0
    
    def _calculate_size_cost(self, det_bbox, track_bbox):
        """Calculate size-based cost"""
        det_area = (det_bbox[2] - det_bbox[0]) * (det_bbox[3] - det_bbox[1])
        track_area = (track_bbox[2] - track_bbox[0]) * (track_bbox[3] - track_bbox[1])
        
        if track_area == 0:
            return 0.5
        
        area_ratio = det_area / track_area
        # Cost increases as ratio deviates from 1.0
        return abs(1.0 - area_ratio)
    
    def _create_new_track(self, detection, frame):
        """Create new track from detection"""
        track_id = self.next_track_id
        self.next_track_id += 1
        
        center = self._get_bbox_center(detection['bbox'])
        
        # Initialize Kalman filter
        kalman = KalmanTracker(center)
        
        reid_features = None
        
        self.tracks[track_id] = {
            'id': track_id,
            'bbox': detection['bbox'],
            'center': center,
            'confidence': detection['confidence'],
            'yolo_id': detection.get('yolo_id'),
            'kalman': kalman,
            'positions': [center],
            'reid_features': reid_features,
            'frames_since_update': 0,
            'total_frames': 1,
            'velocity': 0.0
        }
        

    
    def _update_track(self, track_id, detection, frame):
        """Update existing track with new detection"""
        track = self.tracks[track_id]
        center = self._get_bbox_center(detection['bbox'])
        
        # Update Kalman filter
        track['kalman'].update(center)
        
        # Calculate velocity
        if track['positions']:
            prev_center = track['positions'][-1]
            velocity = np.linalg.norm(np.array(center) - np.array(prev_center))
            track['velocity'] = velocity
        
        # Update track data
        track.update({
            'bbox': detection['bbox'],
            'center': center,
            'confidence': detection['confidence'],
            'yolo_id': detection.get('yolo_id'),
            'frames_since_update': 0,
            'total_frames': track['total_frames'] + 1
        })
        
        # Update position history (keep last 10)
        track['positions'].append(center)
        if len(track['positions']) > 10:
            track['positions'].pop(0)
        
        # ReID feature update not active in current pipeline
    
    def _age_tracks(self):
        """Age all tracks when no detections"""
        for track in self.tracks.values():
            track['frames_since_update'] += 1
    
    def _remove_old_tracks(self):
        """Remove tracks that haven't been updated recently"""
        to_remove = [
            track_id for track_id, track in self.tracks.items()
            if track['frames_since_update'] > self.max_disappeared
        ]
        
        for track_id in to_remove:
            del self.tracks[track_id]

    
    def _get_bbox_center(self, bbox):
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    def get_track_by_id(self, track_id):
        """Get track data by ID"""
        return self.tracks.get(track_id)
    
    def get_active_tracks(self):
        """Get all currently active tracks"""
        return [track for track in self.tracks.values() 
                if track['frames_since_update'] == 0]
    
    def get_tracking_stats(self):
        """Get tracking statistics"""
        active_tracks = len([t for t in self.tracks.values() if t['frames_since_update'] == 0])
        total_tracks = len(self.tracks)
        
        return {
            'active_tracks': active_tracks,
            'total_tracks': total_tracks,
            'next_id': self.next_track_id
        }