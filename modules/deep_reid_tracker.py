import cv2
import numpy as np
import os
from collections import deque

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    from torchvision.models import mobilenet_v2
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class DeepReIDTracker:
    """CNN-based Re-Identification using MobileNetV2"""
    
    def __init__(self):
        self.model = None
        self.player_features = {}
        self.feature_history = {}  # Temporal feature buffer
        self.feature_dim = 128
        self.history_size = 5
        
        if not TORCH_AVAILABLE:
            print("[WARNING] PyTorch not installed. Install with: pip install torch torchvision")
            print("Falling back to Kalman-only tracking")
            return
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize MobileNetV2-based ReID model"""
        try:
            # Path to local models folder
            model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
            model_dir = os.path.abspath(model_dir)
            os.makedirs(model_dir, exist_ok=True)
            
            model_path = os.path.join(model_dir, 'mobilenet_v2.pth')
            
            # Load or download MobileNetV2
            if os.path.exists(model_path):
                print(f"[OK] Loading MobileNetV2 from {model_path}")
                backbone = mobilenet_v2(weights=None)
                backbone.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            else:
                print(f"[DOWNLOAD] Downloading MobileNetV2 to {model_path}")
                from torchvision.models import MobileNet_V2_Weights
                backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
                torch.save(backbone.state_dict(), model_path)
                print(f"[OK] Model saved to {model_path}")
            
            # Build ReID head
            class ReIDModel(nn.Module):
                def __init__(self, backbone, feature_dim=128):
                    super().__init__()
                    self.features = backbone.features
                    self.pool = nn.AdaptiveAvgPool2d(1)
                    self.fc1 = nn.Linear(1280, 256)
                    self.relu = nn.ReLU()
                    self.dropout = nn.Dropout(0.5)
                    self.fc2 = nn.Linear(256, feature_dim)
                
                def forward(self, x):
                    x = self.features(x)
                    x = self.pool(x)
                    x = torch.flatten(x, 1)
                    x = self.fc1(x)
                    x = self.relu(x)
                    x = self.dropout(x)
                    x = self.fc2(x)
                    x = nn.functional.normalize(x, p=2, dim=1)
                    return x
            
            self.model = ReIDModel(backbone, self.feature_dim)
            self.model.to(self.device)
            self.model.eval()
            
            model_size = os.path.getsize(model_path) / (1024 * 1024) if os.path.exists(model_path) else 0
            print(f"[OK] DeepReID initialized on {self.device} (MobileNetV2 - {model_size:.1f} MB)")
            
        except Exception as e:
            print(f"[WARNING] DeepReID initialization failed: {e}")
            print("Falling back to Kalman-only tracking")
            self.model = None
    
    def extract_features(self, frame, bbox):
        """Extract 128-dim feature vector"""
        if self.model is None:
            return None
        
        try:
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            player_crop = frame[y1:y2, x1:x2]
            if player_crop.size == 0:
                return None
            
            img_tensor = self.transform(player_crop).unsqueeze(0).to(self.device)
            
            with torch.inference_mode():
                features = self.model(img_tensor)
                features = features.cpu().numpy().flatten()
            
            return features
            
        except Exception:
            return None
    
    def compute_similarity(self, feat1, feat2):
        """Compute cosine similarity (0-1)"""
        if feat1 is None or feat2 is None:
            return 0.0
        
        similarity = np.dot(feat1, feat2)
        return float(max(0.0, min(1.0, similarity)))
    
    def update_features(self, stable_id, frame, bbox):
        """Update feature vector with temporal averaging"""
        features = self.extract_features(frame, bbox)
        
        if features is not None:
            # Initialize history buffer
            if stable_id not in self.feature_history:
                self.feature_history[stable_id] = deque(maxlen=self.history_size)
            
            # Add new features to history
            self.feature_history[stable_id].append(features)
            
            # Average last N frames for robust matching
            if len(self.feature_history[stable_id]) > 0:
                avg_features = np.mean(list(self.feature_history[stable_id]), axis=0)
                avg_features /= np.linalg.norm(avg_features)
                self.player_features[stable_id] = avg_features
    
    def find_best_match(self, frame, bbox, candidate_ids, threshold=0.6):
        """Find best matching player ID"""
        features = self.extract_features(frame, bbox)
        
        if features is None or not candidate_ids:
            return None, 0.0
        
        best_id = None
        best_similarity = threshold
        
        for stable_id in candidate_ids:
            if stable_id in self.player_features:
                similarity = self.compute_similarity(features, self.player_features[stable_id])
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_id = stable_id
        
        return best_id, best_similarity
    
    def get_similarity_score(self, stable_id, frame, bbox):
        """Get similarity score for specific player"""
        if stable_id not in self.player_features:
            return 0.0
        
        features = self.extract_features(frame, bbox)
        if features is None:
            return 0.0
        
        return self.compute_similarity(features, self.player_features[stable_id])
    
    def remove_player(self, stable_id):
        """Remove player features"""
        if stable_id in self.player_features:
            del self.player_features[stable_id]
        if stable_id in self.feature_history:
            del self.feature_history[stable_id]
    
    def is_available(self):
        """Check if DeepReID is available"""
        return self.model is not None
