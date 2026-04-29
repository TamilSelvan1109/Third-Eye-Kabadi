import sys
import os
from pathlib import Path

# Add current directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

def check_system_requirements():
    """Check system requirements and dependencies"""
    print("Checking system requirements...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("ERROR: Python 3.8+ required")
        return False
    print("OK: Python version")
    
    # Check required packages
    required_packages = [
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('torch', 'PyTorch'),
        ('ultralytics', 'YOLO'),
        ('mediapipe', 'MediaPipe'),
        ('pygame', 'Pygame'),
        ('PIL', 'Pillow'),
        ('scipy', 'SciPy'),
        ('tkinter', 'Tkinter')
    ]
    
    missing = []
    for pkg, name in required_packages:
        try:
            if pkg == 'PIL':
                from PIL import Image
            elif pkg == 'tkinter':
                import tkinter
            else:
                __import__(pkg)
            print(f"OK: {name}")
        except ImportError:
            print(f"MISSING: {name}")
            missing.append(name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def check_assets():
    """Check for required assets"""
    print("\nChecking assets...")
    
    assets_dir = BASE_DIR / "assets"
    if not assets_dir.exists():
        assets_dir.mkdir(exist_ok=True)
        print("Created assets directory")
    
    # Check for video files
    video_files = list(assets_dir.glob("*.mp4"))
    if not video_files:
        print("WARNING: No video files found in assets/")
        print("   Place your .mp4 videos in the assets/ folder")
    else:
        print(f"Found {len(video_files)} video files")
    
    return True

def check_directories():
    """Create necessary directories"""
    print("\nSetting up directories...")
    
    directories = [
        "violations/screenshots",
        "violations/videos"
    ]
    
    for dir_path in directories:
        full_path = BASE_DIR / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"OK: {dir_path}")
    
    return True

def main():
    """Main startup function"""
    print("KABADI PLAYER TRACKING SYSTEM")
    print("=" * 50)
    print("Fast tracking with optimized video recording")
    print()
    
    # System checks
    if not check_system_requirements():
        print("\nSystem requirements not met. Please install missing dependencies.")
        input("Press Enter to exit...")
        return False
    
    if not check_assets():
        print("\nAsset check failed.")
        return False
    
    if not check_directories():
        print("\nDirectory setup failed.")
        return False
    
    print("\nAll checks passed!")
    print("\nStarting Kabadi Tracking System...")
    print("\nFeatures:")
    print("  • Hungarian algorithm for optimal player tracking")
    print("  • Real-time video recording for violations")
    print("  • MediaPipe pose estimation for accurate foot detection")
    print("  • Threaded screenshot saving for performance")
    
    try:
        from main import main as run_main
        run_main()
        return True
    except KeyboardInterrupt:
        print("\n\nTracking stopped by user")
        return True
    except Exception as e:
        print(f"\nError starting application: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure all dependencies are installed: pip install -r requirements.txt")
        print("2. Check that video files are in assets/ folder")
        print("3. Verify boundary is configured before tracking")
        input("Press Enter to exit...")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)