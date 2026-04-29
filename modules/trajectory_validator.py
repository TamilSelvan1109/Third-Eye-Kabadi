import math
from collections import deque
import numpy as np

class TrajectoryValidator:
    """Validates player movements to prevent ID swaps"""
    
    def __init__(self, history_size=10, max_velocity_multiplier=3.0):
        self.trajectories = {}  # stable_id: deque of positions
        self.history_size = history_size
        self.max_velocity_multiplier = max_velocity_multiplier
    
    def add_position(self, stable_id, position):
        """Add new position to trajectory"""
        if stable_id not in self.trajectories:
            self.trajectories[stable_id] = deque(maxlen=self.history_size)
        self.trajectories[stable_id].append(position)
    
    def validate_movement(self, stable_id, new_position):
        """Check if movement is physically possible"""
        if stable_id not in self.trajectories or len(self.trajectories[stable_id]) < 2:
            return True  # Not enough history
        
        trajectory = list(self.trajectories[stable_id])
        
        # Calculate average velocity from recent history
        velocities = []
        for i in range(len(trajectory) - 1):
            x1, y1 = trajectory[i]
            x2, y2 = trajectory[i + 1]
            velocity = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            velocities.append(velocity)
        
        avg_velocity = np.mean(velocities) if velocities else 50
        max_allowed_velocity = max(avg_velocity * self.max_velocity_multiplier, 150)
        
        # Check if new position requires impossible velocity
        last_pos = trajectory[-1]
        distance = math.sqrt((new_position[0] - last_pos[0])**2 + 
                           (new_position[1] - last_pos[1])**2)
        
        if distance > max_allowed_velocity:
            return False
        
        return True
    
    def get_predicted_position(self, stable_id):
        """Get predicted next position based on trajectory"""
        if stable_id not in self.trajectories or len(self.trajectories[stable_id]) < 2:
            return None
        
        trajectory = list(self.trajectories[stable_id])
        
        # Simple linear prediction
        last_pos = trajectory[-1]
        prev_pos = trajectory[-2]
        
        vx = last_pos[0] - prev_pos[0]
        vy = last_pos[1] - prev_pos[1]
        
        predicted_x = last_pos[0] + vx
        predicted_y = last_pos[1] + vy
        
        return (predicted_x, predicted_y)
    
    def remove_player(self, stable_id):
        """Remove player trajectory"""
        if stable_id in self.trajectories:
            del self.trajectories[stable_id]