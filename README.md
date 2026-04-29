# Kabadi Player Tracking System

A real-time AI-powered player tracking and boundary violation detection system for Kabadi matches. Uses YOLOv8 for player detection, MediaPipe for pose estimation, a Hungarian algorithm-based tracker for stable player ID assignment, and a MobileNetV2-based DeepReID module for appearance-based re-identification.

---

## Features

- **Real-time player detection** using YOLOv8n (every 2nd frame with Kalman prediction in between)
- **Pose estimation & foot tracking** via MediaPipe PoseLandmarker
- **Stable player ID assignment** using Hungarian algorithm + Kalman filtering
- **DeepReID appearance features** via MobileNetV2 (auto-downloaded on first run)
- **Boundary violation detection** with configurable multi-point boundary lines
- **Violation recording** — auto-saves 3-second video clips and screenshots per violation
- **Referee display overlay** — on-screen alert with player image when a violation occurs
- **Violation gallery & reports** — browse screenshots/videos, export JSON/CSV reports
- **Boundary configuration GUI** — draw boundary lines using Two Points, Multi-Points, or Auto Hough detection

---

## Project Structure

```
kabadi/
├── main.py                      # Main GUI application (Tkinter)
├── player_tracker.py            # Core tracking & violation detection engine
├── line_detection.py            # Boundary configuration GUI
├── violation_logger.py          # Violation logging (JSON + CSV)
├── violation_viewer.py          # Violation log viewer GUI component
├── logger.py                    # Centralized logging setup
├── run_kabadi.py                # Startup script with dependency checks
├── yolov8n.pt                   # YOLOv8 nano detection model
├── config.json                  # Saved boundary configuration (auto-generated)
├── requirements.txt             # Python dependencies
│
├── modules/                     # Tracking algorithm modules
│   ├── __init__.py
│   ├── skeleton_tracker.py      # MediaPipe pose estimation wrapper
│   ├── enhanced_player_tracker.py  # Hungarian-based multi-object tracker
│   ├── hungarian_assigner.py    # Optimal detection-to-track assignment
│   ├── kalman_tracker.py        # 6-state Kalman filter (x, y, vx, vy, ax, ay)
│   ├── player_id_manager.py     # Stable player ID management
│   ├── global_id_registry.py    # Cross-session player ID persistence
│   ├── trajectory_validator.py  # Movement validation to prevent ID swaps
│   └── deep_reid_tracker.py     # MobileNetV2-based appearance re-identification
│
├── assets/                      # Video files and audio assets
│   └── alert_sound.mp3
│
├── models/                      # AI model files
│   ├── pose_landmarker_lite.task  # MediaPipe pose model
│   └── mobilenet_v2.pth           # MobileNetV2 ReID model (auto-downloaded)
│
├── violations/                  # Auto-generated violation data
│   ├── screenshots/             # Violation frame captures (.jpg)
│   ├── videos/                  # 3-second violation clips (.mp4)
│   ├── violation_log.json       # Full violation log
│   └── violation_report.csv     # CSV report
│
└── logs/                        # Application logs & exported reports
    └── kabadi_YYYYMMDD.log
```

---

## Requirements

- Python 3.8+
- Windows (tested), Linux/macOS should work
- GPU optional (CUDA supported for faster inference)

Install dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| opencv-python | 4.8.1.78 | Video capture & drawing |
| ultralytics | ≥8.4.14 | YOLOv8 detection |
| mediapipe | 0.10.9 | Pose estimation |
| numpy | 1.26.4 | Numerical operations |
| torch | ≥2.0.0 | Deep learning |
| torchvision | ≥0.15.0 | MobileNetV2 ReID model |
| scipy | ≥1.11.0 | Hungarian algorithm |
| pygame | ≥2.5.0 | Alert sound playback |
| pillow | ≥9.0.0 | Image display in GUI |
| pandas | ≥1.5.0 | Data handling |
| openpyxl | ≥3.0.0 | Excel export support |

---

## Setup & Usage

### 1. Place video files

Copy your `.mp4` match videos into the `assets/` folder.

### 2. Run the application

```bash
python run_kabadi.py
```

Or directly:

```bash
python main.py
```

### 3. Configure boundary

1. Click **Setup Boundary** on the home screen
2. Select your video from the dropdown
3. Navigate to a clear frame (no players)
4. Choose a detection method:
   - **Two Points** — click two points to define a straight line
   - **Multi Points** — click multiple points for a curved boundary, right-click to finish
   - **Auto Detect (Hough)** — automatic line detection, select the correct line
5. Click **Save Boundary**

### 4. Start tracking

1. Select your video from the dropdown
2. Click **Start Tracking**
3. The system loads all AI modules and begins processing
4. Press **Stop Tracking** or `ESC` to stop

### 5. View violations

Click **View Violations** to browse captured screenshots and video clips.
Click **View Reports** to see the full violation log with player statistics.

---

## How It Works

### Detection Pipeline

```
Video Frame
    ↓
YOLOv8n (person detection, every 2nd frame)
    ↓
Hungarian Assigner (optimal detection → track matching)
    ↓
Kalman Filter (position prediction between detections)
    ↓
PlayerIDManager (stable ID assignment)
    ↓
MediaPipe PoseLandmarker (foot position estimation)
    ↓
Boundary Check (is foot below boundary line?)
    ↓
Violation Handler (screenshot + 3s video + log entry)
```

### Boundary Detection

The boundary is defined as a polyline of points. For each player, the foot position (lowest visible landmark from MediaPipe, or bottom-center of bounding box as fallback) is checked against the interpolated boundary Y value at that X coordinate. If the foot Y > boundary Y, a violation is triggered.

### Violation Recording

When a violation is detected:
1. An alert sound plays (threaded)
2. A screenshot is saved immediately (threaded)
3. A 3-second video clip is recorded (up to 1s pre-violation + remaining post)
4. A referee overlay appears on-screen for 60 frames
5. The violation is logged to `violations/violation_log.json` and `violations/violation_report.csv`

---

## Configuration

The boundary configuration is saved to `config.json` automatically after setup:

```json
{
  "boundary_points": [[x1, y1], [x2, y2], ...],
  "method": "MULTIPOINTS"
}
```

To reset the boundary, click **Clear** on the home screen or delete `config.json`.

---

## Troubleshooting

**MediaPipe not working** — The system falls back to using the bottom-center of the bounding box as the foot position. Tracking still works, just without skeleton overlay.

**No videos found** — Place `.mp4` files in the `assets/` folder.

**Boundary not configured** — Run Setup Boundary before starting tracking.

**Alert sound not playing** — Ensure `assets/alert_sound.mp3` exists and pygame is installed.

**MobileNetV2 model missing** — The model is auto-downloaded to `models/mobilenet_v2.pth` on first run. Ensure you have an internet connection on first launch.

**Low FPS** — The system runs YOLO every 2nd frame and uses Kalman predictions in between. On CPU, expect 10–20 FPS. A GPU will significantly improve performance.

---

## License

This project is for academic and research purposes.
