import numpy as np
from scipy.optimize import linear_sum_assignment


class HungarianAssigner:
    """Optimal assignment of detections to tracked players using the Hungarian algorithm."""

    def assign(self, cost_matrix):
        """
        Args:
            cost_matrix: 2D numpy array [num_detections x num_tracks]
        Returns:
            matched: list of (detection_idx, track_idx) pairs
            unmatched_detections: list of detection indices with no match
            unmatched_tracks: list of track indices with no match
        """
        if cost_matrix.size == 0:
            return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
        
        # Check for invalid values in cost matrix
        if np.any(np.isinf(cost_matrix)) or np.any(np.isnan(cost_matrix)):
            print(f"[WARNING] Cost matrix contains invalid values, cleaning...")
            # Replace inf and nan with large finite values
            cost_matrix = np.nan_to_num(cost_matrix, nan=1000.0, posinf=1000.0, neginf=1000.0)
        
        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            # Filter out assignments with very high costs (likely invalid matches)
            max_acceptable_cost = 500.0
            valid_matches = []
            
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < max_acceptable_cost:
                    valid_matches.append((r, c))
            
            matched = valid_matches
            matched_det_indices = [r for r, c in matched]
            matched_track_indices = [c for r, c in matched]
            
            unmatched_detections = [i for i in range(cost_matrix.shape[0]) if i not in matched_det_indices]
            unmatched_tracks = [j for j in range(cost_matrix.shape[1]) if j not in matched_track_indices]
            
            return matched, unmatched_detections, unmatched_tracks
            
        except ValueError as e:
            print(f"[ERROR] Hungarian assignment failed: {e}")
            # Fallback: treat all as unmatched
            return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
