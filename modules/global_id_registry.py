import json
import os
import numpy as np

class GlobalIDRegistry:
    """Persistent player ID tracking across sessions"""
    
    def __init__(self, registry_file='player_registry.json'):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # Resolve and validate path to prevent traversal
        resolved = os.path.realpath(os.path.join(base_dir, '..', os.path.basename(registry_file)))
        allowed_dir = os.path.realpath(os.path.join(base_dir, '..'))
        if not resolved.startswith(allowed_dir + os.sep) and resolved != allowed_dir:
            raise ValueError(f"Invalid registry file path: {registry_file}")
        self.registry_file = resolved
        self.id_database = {}
        self.load_from_disk()
    
    def load_from_disk(self):
        """Load player database from disk"""
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, 'r') as f:
                    data = json.load(f)
                    # Convert lists back to numpy arrays
                    self.id_database = {
                        int(k): np.array(v) for k, v in data.items()
                    }
                print(f"[REGISTRY] Loaded {len(self.id_database)} players from disk")
            except Exception as e:
                print(f"[REGISTRY] Failed to load: {e}")
                self.id_database = {}
    
    def save_to_disk(self):
        """Save player database to disk"""
        try:
            # Convert numpy arrays to lists for JSON
            data = {
                str(k): v.tolist() for k, v in self.id_database.items()
            }
            with open(self.registry_file, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            print(f"[REGISTRY] Failed to save: {e}")
    
    def register_player(self, stable_id, features):
        """Register new player or update existing"""
        if features is not None:
            self.id_database[stable_id] = features
            self.save_to_disk()
    
    def find_existing_player(self, features, threshold=0.75):
        """Check if player was seen before"""
        if features is None or len(self.id_database) == 0:
            return None, 0.0
        
        best_id = None
        best_similarity = threshold
        
        for player_id, stored_features in self.id_database.items():
            similarity = np.dot(features, stored_features)
            if similarity > best_similarity:
                best_similarity = similarity
                best_id = player_id
        
        return best_id, best_similarity
    
    def remove_player(self, stable_id):
        """Remove player from registry"""
        if stable_id in self.id_database:
            del self.id_database[stable_id]
            self.save_to_disk()