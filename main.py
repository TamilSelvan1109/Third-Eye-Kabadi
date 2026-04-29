#!/usr/bin/env python3
"""
Kabadi Player Tracking System - Main Application
"""

import cv2
import json
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk
import subprocess
import threading
import pygame
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


# Ensure assets directory exists
ASSETS_DIR = BASE_DIR / "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'), 
        ('torch', 'PyTorch'),
        ('ultralytics', 'YOLO'),
        ('mediapipe', 'MediaPipe'),
        ('pygame', 'Pygame'),
        ('PIL', 'Pillow'),
        ('scipy', 'SciPy')
    ]
    
    missing = []
    for pkg, name in required_packages:
        try:
            if pkg == 'PIL':
                from PIL import Image
            else:
                __import__(pkg)
        except ImportError:
            missing.append(name)
    
    if missing:
        messagebox.showerror(
            "Missing Dependencies", 
            f"Missing required packages: {', '.join(missing)}\n\nInstall with: pip install -r requirements.txt"
        )
        return False
    return True

def setup_directories():
    """Create necessary directories"""
    directories = [
        BASE_DIR / "assets",
        BASE_DIR / "logs",
        BASE_DIR / "models",
        BASE_DIR / "violations" / "screenshots",
        BASE_DIR / "violations" / "videos"
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def download_models():
    """Download required models if they don't exist"""
    models_dir = BASE_DIR / "models"
    mediapipe_model = models_dir / "pose_landmarker_lite.task"
    
    if not mediapipe_model.exists():
        try:
            import urllib.request
            import ssl
            url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
            # Only allow HTTPS to prevent MITM / file:// abuse
            if not url.startswith('https://'):
                raise ValueError("Only HTTPS URLs are allowed")
            ctx = ssl.create_default_context()
            with urllib.request.urlopen(url, context=ctx, timeout=30) as resp, \
                 open(mediapipe_model, 'wb') as out:
                out.write(resp.read())
        except (ImportError, OSError, ValueError) as e:
            messagebox.showwarning(
                "Model Download Failed",
                "Could not download MediaPipe model. Some features may not work."
            )

class KabadiApp:
    def __init__(self):
        self.config_path = BASE_DIR / "config.json"
        self.boundary_points = []
        self.root = tk.Tk()
        self.root.title("Kabadi Tracking System")
        self.root.attributes('-fullscreen', True)
        self.root.configure(bg='#1a1a1a')
        self.root.bind('<Escape>', lambda e: self.handle_escape())
        
        self.current_view = "home"
        self.tracking_active = False
        self.selected_video_var = tk.StringVar()
        self.current_tracker = None  # Store reference to tracker for mode switching
        
        # --- AUDIO INITIALIZATION ---
        pygame.mixer.init()
        self.sound_enabled = False
        sound_path = str(ASSETS_DIR / "alert_sound.mp3")
        if os.path.exists(sound_path):
            try:
                self.alert_sound = pygame.mixer.Sound(sound_path)
                self.sound_enabled = True
            except Exception as e:
                print(f"Warning: Could not load alert sound: {e}")
        

        
        # This frame acts as our single container so the window never closes
        self.main_container = tk.Frame(self.root, bg='#1a1a1a')
        self.main_container.pack(fill=tk.BOTH, expand=True)
        
    def handle_escape(self):
        if self.current_view == "tracking":
            self.stop_tracking()
        elif self.current_view == "preview":
            self.show_violations()
        elif self.current_view == "reports":
            self.show_violations()
        elif self.current_view == "violations":
            self.show_home()
        else:
            if messagebox.askyesno("Exit", "Do you want to exit the application?"):
                self.root.destroy()
    
    def load_config(self):
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                    self.boundary_points = config.get('boundary_points', [])
                    return True
            except (json.JSONDecodeError, OSError):
                pass
        return False
    
    def clear_container(self):
        for widget in self.main_container.winfo_children():
            widget.destroy()
            
    def get_available_videos(self):
        videos = [f.name for f in ASSETS_DIR.glob("*.mp4")]
        return videos if videos else ["No videos found in assets/"]
    
    def show_home(self):
        self.current_view = "home"
        self.clear_container()
        self.main_container.configure(bg='#1a1a1a')

        # Header
        header = tk.Frame(self.main_container, bg='#2a2a2a', height=100)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(header, text="Kabadi Tracking System",
                 font=('Segoe UI', 28, 'bold'), bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=40, pady=25)
        
        # Boundary status and clear button container
        boundary_frame = tk.Frame(header, bg='#2a2a2a')
        boundary_frame.pack(side=tk.RIGHT, padx=40)
        
        self.load_config()
        configured = len(self.boundary_points) >= 2
        
        tk.Label(boundary_frame,
                 text="Boundary: Configured" if configured else "Boundary: Not Set",
                 font=('Segoe UI', 14, 'bold'), bg='#2a2a2a',
                 fg='#00ff00' if configured else '#ff0000').pack(side=tk.LEFT)
        
        # Add clear button only if boundary is configured
        if configured:
            tk.Button(boundary_frame, text="Clear", command=self.clear_boundary_config,
                     bg='#ff4444', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                     padx=15, pady=4, relief=tk.FLAT, cursor='hand2',
                     activebackground='#cc3333').pack(side=tk.LEFT, padx=(10, 0))

        content = tk.Frame(self.main_container, bg='#1a1a1a')
        content.pack(fill=tk.BOTH, expand=True, pady=40)

        # Video selector — pill-style row
        video_options = self.get_available_videos()
        if self.selected_video_var.get() not in video_options:
            self.selected_video_var.set(video_options[0] if video_options else "")

        pill = tk.Frame(content, bg='#252525', bd=0)
        pill.pack(pady=(0, 28), ipadx=20, ipady=10)

        tk.Label(pill, text="Video", font=('Segoe UI', 12),
                 bg='#252525', fg='#888888').pack(side=tk.LEFT, padx=(18, 10))

        vstyle = ttk.Style()
        vstyle.theme_use('default')
        vstyle.configure('Pill.TCombobox',
                         fieldbackground='#333333', background='#333333',
                         foreground='#ffffff', selectbackground='#3498db',
                         selectforeground='#ffffff', arrowcolor='#aaaaaa')
        vstyle.map('Pill.TCombobox',
                   fieldbackground=[('readonly', '#333333')],
                   foreground=[('readonly', '#ffffff')])

        ttk.Combobox(pill, textvariable=self.selected_video_var, values=video_options,
                     state='readonly', font=('Segoe UI', 12), width=32,
                     style='Pill.TCombobox').pack(side=tk.LEFT)

        tk.Label(pill, text="", bg='#252525').pack(side=tk.LEFT, padx=8)

        # Action buttons
        buttons = [
            ("Setup Boundary",  self.start_line_detection, '#3498db'),
            ("Start Tracking",  self.start_tracking,       '#2ecc71'),
            ("View Violations", self.show_violations,      '#f39c12'),
            ("Exit Application",self.root.destroy,         '#e74c3c'),
        ]
        for text, cmd, bg in buttons:
            tk.Button(content, text=text, command=cmd,
                      bg=bg, fg='#ffffff', font=('Segoe UI', 18, 'bold'),
                      width=35, height=2, relief=tk.FLAT, cursor='hand2',
                      activebackground=bg, activeforeground='#ffffff').pack(pady=15)
    
    def clear_boundary_config(self):
        """Clear the stored boundary configuration from main app"""
        if not messagebox.askyesno("Clear Boundary Configuration", 
                                  "Are you sure you want to clear the boundary configuration?\n\nThis will remove the saved boundary points and you'll need to reconfigure them before tracking."):
            return
        
        try:
            if self.config_path.exists():
                self.config_path.unlink()
                self.boundary_points = []
                messagebox.showinfo("Success", "Boundary configuration cleared successfully!\n\nYou can now set up a new boundary configuration.")
                print("[INFO] Boundary configuration cleared from main app")
                self.show_home()  # Refresh the home page to update status
            else:
                messagebox.showinfo("Info", "No boundary configuration found to clear.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to clear boundary configuration: {str(e)}")
    
    def start_line_detection(self):
        selected = self.selected_video_var.get()
        vid_path = str(ASSETS_DIR / selected) if selected and selected != "No videos found in assets/" else ""
        args = [sys.executable, str(BASE_DIR / "line_detection.py")]
        if vid_path:
            args.append(vid_path)
        subprocess.run(args)
        self.show_home()
    
    def start_tracking(self):
        if not self.load_config() or len(self.boundary_points) < 2:
            messagebox.showerror("Configuration Error", "No boundary configured.\nPlease setup boundary first.")
            return
            
        if not self.selected_video_var.get() or self.selected_video_var.get() == "No videos found in assets/":
            messagebox.showerror("Source Error", "Please place a valid .mp4 video in the assets folder and select it.")
            return
            
        self.show_loading_screen()
    
    def show_loading_screen(self):
        self.current_view = "loading"
        self.clear_container()
        self.main_container.configure(bg='#111111')

        wrap = tk.Frame(self.main_container, bg='#111111')
        wrap.place(relx=0.5, rely=0.5, anchor='center')

        # Title
        tk.Label(wrap, text="KABADI TRACKING SYSTEM",
                 font=('Segoe UI', 28, 'bold'), bg='#111111', fg='#00d4ff').pack(pady=(0, 2))
        tk.Label(wrap, text="Initializing AI Pipeline — please wait",
                 font=('Segoe UI', 12), bg='#111111', fg='#444444').pack(pady=(0, 24))

        # Step rows
        self._step_status = []   # list of (badge_lbl, state_lbl)
        steps = [
            ("01", "YOLOv8 Detection Model",        "yolov8n.pt"),
            ("02", "MediaPipe Pose Landmarker",      "pose_landmarker_lite.task"),
            ("03", "Player ID & Tracking Modules",  "Kalman  /  ReID  /  ByteTrack"),
            ("04", "Video Source",                   self.selected_video_var.get()),
        ]
        for num, title, detail in steps:
            row = tk.Frame(wrap, bg='#1c1c1c', bd=0)
            row.pack(fill=tk.X, pady=4, ipadx=14, ipady=9)

            badge = tk.Label(row, text=num, font=('Segoe UI', 10, 'bold'),
                             bg='#252525', fg='#444444', width=3, anchor='center')
            badge.pack(side=tk.LEFT, padx=(10, 12))

            col = tk.Frame(row, bg='#1c1c1c')
            col.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tk.Label(col, text=title, font=('Segoe UI', 11, 'bold'),
                     bg='#1c1c1c', fg='#cccccc', anchor='w').pack(fill=tk.X)
            tk.Label(col, text=detail, font=('Segoe UI', 9),
                     bg='#1c1c1c', fg='#3a3a3a', anchor='w').pack(fill=tk.X)

            state_lbl = tk.Label(row, text="waiting", font=('Segoe UI', 9, 'bold'),
                                 bg='#1c1c1c', fg='#333333', width=11, anchor='e')
            state_lbl.pack(side=tk.RIGHT, padx=12)
            self._step_status.append((badge, state_lbl))

        # Progress bar
        bar_track = tk.Frame(wrap, bg='#222222', width=580, height=7)
        bar_track.pack(pady=(20, 6))
        bar_track.pack_propagate(False)
        self.progress_fill = tk.Frame(bar_track, bg='#00d4ff', height=7)
        self.progress_fill.place(x=0, y=0, width=0)

        # Percent + message
        foot = tk.Frame(wrap, bg='#111111')
        foot.pack(fill=tk.X)
        self.percent_label = tk.Label(foot, text="0%",
                                      font=('Segoe UI', 18, 'bold'), bg='#111111', fg='#00d4ff')
        self.percent_label.pack(side=tk.LEFT)
        self.status_label = tk.Label(foot, text="Starting...",
                                     font=('Segoe UI', 11), bg='#111111', fg='#444444')
        self.status_label.pack(side=tk.LEFT, padx=14)

        threading.Thread(target=self.real_background_load, daemon=True).start()

    def _set_step(self, idx, state):
        """Update step card colour. state: 'loading' | 'done' | 'error'"""
        badge, lbl = self._step_status[idx]
        if state == 'loading':
            badge.config(bg='#0a2a35', fg='#00d4ff')
            lbl.config(text='loading...', fg='#00d4ff', bg='#1c1c1c')
        elif state == 'done':
            badge.config(bg='#0a2a15', fg='#00e676')
            lbl.config(text='ready', fg='#00e676', bg='#1c1c1c')
        elif state == 'error':
            badge.config(bg='#2a0a0a', fg='#ff4444')
            lbl.config(text='failed', fg='#ff4444', bg='#1c1c1c')

    def update_loading_ui(self, message, pct, done_idx=None, loading_idx=None):
        """Thread-safe UI update — call via root.after only."""
        self.status_label.config(text=message)
        self.progress_fill.config(width=int(580 * pct / 100))
        self.percent_label.config(text=f"{pct}%")
        if done_idx is not None:
            self._set_step(done_idx, 'done')
        if loading_idx is not None:
            self._set_step(loading_idx, 'loading')
        self.root.update_idletasks()

    def real_background_load(self):
        """Load every module sequentially; update the loading screen after each step."""
        try:
            # Step 0 — YOLO
            self.root.after(0, self.update_loading_ui, "Loading YOLOv8...", 5, None, 0)
            yolo_model = YOLO('yolov8n.pt')
            self.root.after(0, self.update_loading_ui, "YOLOv8 ready.", 25, 0, 1)

            # Step 1 — MediaPipe skeleton tracker
            from modules.skeleton_tracker import SkeletonTracker
            skeleton = SkeletonTracker()
            if skeleton.mediapipe_working:
                self.root.after(0, self.update_loading_ui, "MediaPipe Pose ready.", 50, 1, 2)
            else:
                self.root.after(0, self.update_loading_ui, "MediaPipe failed — YOLO fallback active.", 50, None, 2)
                self.root.after(0, lambda: self._set_step(1, 'error'))

            # Step 2 — Tracking modules
            from modules.player_id_manager import PlayerIDManager
            tracker_modules = {
                'skeleton': skeleton,
                'id_manager': PlayerIDManager(),
            }
            self.root.after(0, self.update_loading_ui, "Tracking modules ready.", 75, 2, 3)

            # Step 3 — Video source
            video_path = str(ASSETS_DIR / self.selected_video_var.get())
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError("Failed to open video source.")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            dur = f"{int(total / fps)}s" if total > 0 else "?"
            self.root.after(0, self.update_loading_ui,
                            f"Video ready  {total} frames  {dur}", 100, 3, None)

            self.root.after(600, lambda: self.show_tracking_page(yolo_model, tracker_modules, cap))

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Loading Error", str(e)))
            self.root.after(0, self.show_home)
            
    def show_tracking_page(self, yolo_model, tracker_modules, cap):
        self.current_view = "tracking"
        self.tracking_active = True
        self.clear_container()
        
        # Sidebar
        sidebar = tk.Frame(self.main_container, bg='#1a1a1a', width=280)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)
        
        tk.Label(sidebar, text="LIVE DATA", font=('Segoe UI', 16, 'bold'), 
                bg='#1a1a1a', fg='#3498db').pack(pady=20)
        
        stats_container = tk.Frame(sidebar, bg='#1a1a1a')
        stats_container.pack(fill=tk.BOTH, expand=True, padx=15)
        
        self.stat_labels = {}
        stats = [("FPS", "fps"), ("Players", "players"),
                ("Violations", "violations"), ("Frame", "frame")]
        
        for label, key in stats:
            card = tk.Frame(stats_container, bg='#252525', relief=tk.FLAT)
            card.pack(fill=tk.X, pady=8)
            tk.Label(card, text=label, font=('Segoe UI', 12), 
                    bg='#252525', fg='#aaaaaa').pack(anchor='w', padx=15, pady=(10, 2))
            value_label = tk.Label(card, text="0", font=('Segoe UI', 24, 'bold'), 
                                  bg='#252525', fg='#00ff88')
            value_label.pack(anchor='w', padx=15, pady=(0, 10))
            self.stat_labels[key] = value_label
        
        btn_frame = tk.Frame(sidebar, bg='#1a1a1a')
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=20, padx=15)
        
        tk.Button(btn_frame, text="Stop Tracking", font=('Segoe UI', 12, 'bold'),
                 bg='#e74c3c', fg='#ffffff', relief=tk.FLAT, cursor='hand2', height=2,
                 command=self.stop_tracking).pack(fill=tk.X)
        
        # Video area
        video_container = tk.Frame(self.main_container, bg='#000000')
        video_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.video_label = tk.Label(video_container, bg='#000000')
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.root.update_idletasks()  # Ensure widget sizes are computed before tracking starts
        
        # Start processing loop
        threading.Thread(target=self.run_tracking, args=(yolo_model, tracker_modules, cap), daemon=True).start()
    

    def run_tracking(self, yolo_model, tracker_modules, cap):
        from datetime import datetime
        from collections import deque
        import time
        from player_tracker import PlayerTracker

        # Initialize the enhanced player tracker
        self.current_tracker = PlayerTracker()
        
        frame_count = 0
        fps_counter = 0
        fps_time = time.time()
        live_fps = 0

        ret, first_frame = cap.read()
        if not ret:
            self.root.after(0, self.stop_tracking)
            return

        orig_h, orig_w = first_frame.shape[:2]
        target_width = 1280
        target_height = int(orig_h * (target_width / float(orig_w)))
        scale_factor = target_width / float(orig_w)

        # Scale boundary points for the tracker
        self.current_tracker.scale_boundary_points(scale_factor)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Optimize video capture for speed
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

        def push_frame(img_tk, stats_dict, frame_num, fps):
            """Thread-safe UI update via root.after."""
            try:
                self._current_img_tk = img_tk  # prevent garbage collection
                self.video_label.configure(image=img_tk)
                self.video_label.image = img_tk
                self.stat_labels['fps'].config(text=str(fps))
                self.stat_labels['players'].config(text=str(stats_dict.get('active_players', 0)))
                self.stat_labels['violations'].config(text=str(len(stats_dict.get('current_violations', []))))
                self.stat_labels['frame'].config(text=str(frame_num))
            except tk.TclError:
                pass

        while self.tracking_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame_count += 1
            fps_counter += 1
            now = time.time()
            if now - fps_time >= 1.0:
                live_fps = fps_counter
                fps_counter = 0
                fps_time = now

            # Fast resize with optimized interpolation
            frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
            
            # Use the fast player tracker
            frame = self.current_tracker.draw_boundary(frame)
            processed_frame, current_violations = self.current_tracker.process_frame(frame)
            
            # Get tracking statistics
            tracking_stats = self.current_tracker.get_tracking_stats()
            tracking_stats['current_violations'] = current_violations

            # Fast display update - reduced frequency for better performance
            if frame_count % 2 == 0:  # Update every 2nd frame
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                dw = max(self.video_label.winfo_width(), 100)
                dh = max(self.video_label.winfo_height(), 100)
                s = min(dw / target_width, dh / target_height)
                disp_w, disp_h = int(target_width * s), int(target_height * s)
                frame_disp = cv2.resize(frame_rgb, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                img_tk = ImageTk.PhotoImage(image=Image.fromarray(frame_disp))
                
                self.root.after(0, push_frame, img_tk, tracking_stats, frame_count, live_fps)

        cap.release()
    
    def stop_tracking(self):
        self.tracking_active = False
        
        # Gracefully shutdown tracker to ensure all videos complete
        if hasattr(self, 'current_tracker') and self.current_tracker:
            print("[MAIN] Initiating graceful tracker shutdown...")
            self.current_tracker.shutdown_gracefully()
        
        self.root.after(500, self.show_home)
    
    def show_violations(self):
        self.current_view = "violations"
        self.clear_container()
        
        # Header with improved layout
        header = tk.Frame(self.main_container, bg='#2a2a2a', height=90)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        tk.Label(header, text="Violation Gallery & Reports", 
                font=('Segoe UI', 24, 'bold'), bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=40, pady=25)
        
        # Navigation buttons with consistent styling
        nav_frame = tk.Frame(header, bg='#2a2a2a')
        nav_frame.pack(side=tk.RIGHT, padx=20, pady=20)
        
        # View Reports button
        tk.Button(nav_frame, text="📊 View Reports", command=self.show_violation_reports,
                 bg='#3498db', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                 padx=20, pady=8, relief=tk.FLAT, cursor='hand2',
                 activebackground='#2980b9', activeforeground='#ffffff').pack(side=tk.LEFT, padx=5)
        
        # Delete All button
        tk.Button(nav_frame, text="🗑️ Delete All", command=self.delete_all_violations,
                 bg='#e67e22', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                 padx=20, pady=8, relief=tk.FLAT, cursor='hand2',
                 activebackground='#d35400', activeforeground='#ffffff').pack(side=tk.LEFT, padx=5)
        
        # Back to Home button
        tk.Button(nav_frame, text="← Back to Home", command=self.show_home,
                 bg='#e74c3c', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                 padx=25, pady=8, relief=tk.FLAT, cursor='hand2',
                 activebackground='#c0392b', activeforeground='#ffffff').pack(side=tk.LEFT, padx=5)
        
        # Get violation files
        screenshots_dir = BASE_DIR / "violations" / "screenshots"
        videos_dir = BASE_DIR / "violations" / "videos"
        
        screenshots = sorted(screenshots_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True) if screenshots_dir.exists() else []
        videos = sorted(videos_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True) if videos_dir.exists() else []
        
        # Statistics panel
        stats_frame = tk.Frame(self.main_container, bg='#2a2a2a', height=70)
        stats_frame.pack(fill=tk.X, pady=10, padx=40)
        stats_frame.pack_propagate(False)
        
        tk.Label(stats_frame, text=f"📷 Screenshots: {len(screenshots)}", 
                font=('Segoe UI', 16, 'bold'), bg='#2a2a2a', fg='#00d4ff').pack(side=tk.LEFT, padx=40, pady=20)
        tk.Label(stats_frame, text=f"🎥 Videos: {len(videos)}", 
                font=('Segoe UI', 16, 'bold'), bg='#2a2a2a', fg='#00d4ff').pack(side=tk.LEFT, padx=40)
        
        # Show message if no violations found
        if not screenshots and not videos:
            no_data_frame = tk.Frame(self.main_container, bg='#1a1a1a')
            no_data_frame.pack(fill=tk.BOTH, expand=True)
            
            tk.Label(no_data_frame, text="📋 No Violations Found", 
                    font=('Segoe UI', 24, 'bold'), bg='#1a1a1a', fg='#888888').pack(pady=(100, 20))
            tk.Label(no_data_frame, text="Start tracking to capture violations", 
                    font=('Segoe UI', 14), bg='#1a1a1a', fg='#666666').pack()
            
            tk.Button(no_data_frame, text="Start Tracking", command=self.show_home,
                     bg='#2ecc71', fg='#ffffff', font=('Segoe UI', 16, 'bold'),
                     padx=40, pady=15, relief=tk.FLAT, cursor='hand2').pack(pady=30)
            return
        
        # Configure notebook style
        style = ttk.Style()
        style.theme_use('default')
        style.configure('ViolationTabs.TNotebook', background='#1a1a1a', borderwidth=0)
        style.configure('ViolationTabs.TNotebook.Tab', 
                       background='#2a2a2a', foreground='#ffffff', 
                       padding=[30, 15], font=('Segoe UI', 13, 'bold'))
        style.map('ViolationTabs.TNotebook.Tab', 
                 background=[('selected', '#3498db')], 
                 foreground=[('selected', '#ffffff')])
        
        # Create tabbed interface
        notebook = ttk.Notebook(self.main_container, style='ViolationTabs.TNotebook')
        notebook.pack(fill=tk.BOTH, expand=True, padx=40, pady=10)
        
        # Screenshots tab
        if screenshots:
            screenshots_tab = tk.Frame(notebook, bg='#1a1a1a')
            notebook.add(screenshots_tab, text=f'📷 Screenshots ({len(screenshots)})')
            self.create_gallery(screenshots_tab, screenshots, "image")
        
        # Videos tab
        if videos:
            videos_tab = tk.Frame(notebook, bg='#1a1a1a')
            notebook.add(videos_tab, text=f'🎥 Videos ({len(videos)})')
            self.create_gallery(videos_tab, videos, "video")
    
    def show_violation_reports(self):
        """Show violation reports and logs"""
        self.current_view = "reports"
        self.clear_container()
        
        # Import violation viewer
        try:
            from violation_viewer import ViolationViewer
            
            # Create violation viewer with callback to return to violations page
            viewer = ViolationViewer(self.main_container, on_exit_callback=self.show_violations)
            viewer.create_violation_log_view()
            
        except ImportError as e:
            # Fallback if violation viewer is not available
            tk.Label(self.main_container, text="Violation Reports", 
                    font=('Segoe UI', 24, 'bold'), bg='#1a1a1a', fg='#ffffff').pack(pady=50)
            tk.Label(self.main_container, text="Violation viewer module not available", 
                    font=('Segoe UI', 14), bg='#1a1a1a', fg='#ff0000').pack()
            tk.Button(self.main_container, text="← Back to Violations", command=self.show_violations,
                     bg='#e74c3c', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                     padx=30, pady=10, relief=tk.FLAT, cursor='hand2').pack(pady=20)
    
    def create_gallery(self, parent, items, item_type):
        """Create gallery for violation items with improved layout"""
        if not items:
            # Show empty state
            empty_frame = tk.Frame(parent, bg='#1a1a1a')
            empty_frame.pack(fill=tk.BOTH, expand=True)
            
            icon = "📷" if item_type == "image" else "🎥"
            type_name = "Screenshots" if item_type == "image" else "Videos"
            
            tk.Label(empty_frame, text=f"{icon} No {type_name} Found", 
                    font=('Segoe UI', 20, 'bold'), bg='#1a1a1a', fg='#666666').pack(pady=(80, 20))
            tk.Label(empty_frame, text=f"No violation {type_name.lower()} have been captured yet", 
                    font=('Segoe UI', 12), bg='#1a1a1a', fg='#555555').pack()
            return
        
        # Create scrollable gallery
        canvas = tk.Canvas(parent, bg='#1a1a1a', highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview, width=25,
                                bg='#2a2a2a', troughcolor='#1a1a1a', activebackground='#3498db')
        scrollable_frame = tk.Frame(canvas, bg='#1a1a1a')
        
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Mouse wheel scrolling
        def on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        # Create gallery items in rows of 3
        row_frame = None
        items_per_row = 3
        
        for i, item_path in enumerate(items):
            if i % items_per_row == 0:
                row_frame = tk.Frame(scrollable_frame, bg='#1a1a1a')
                row_frame.pack(fill=tk.X, pady=15)
            
            try:
                # Load and process image/video thumbnail
                if item_type == "image":
                    img = cv2.imread(str(item_path))
                    if img is not None:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    else:
                        continue
                else:
                    cap = cv2.VideoCapture(str(item_path))
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    else:
                        continue
                
                # Resize image for thumbnail
                h, w = img_rgb.shape[:2]
                thumbnail_size = 350  # Consistent thumbnail size
                scale = min(thumbnail_size / w, thumbnail_size / h)
                new_w, new_h = int(w * scale), int(h * scale)
                img_resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                
                img_pil = Image.fromarray(img_resized)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                
                # Create item card
                card = tk.Frame(row_frame, bg='#2a2a2a', relief=tk.RIDGE, bd=2)
                card.pack(side=tk.LEFT, padx=20, pady=10)
                
                # Image display
                img_label = tk.Label(card, image=img_tk, bg='#2a2a2a', cursor='hand2')
                img_label.image = img_tk  # Keep reference
                img_label.pack(padx=10, pady=10)
                
                # Bind click event
                img_label.bind("<Button-1>", lambda e, path=str(item_path), t=item_type: self.show_preview(path, t))
                
                # Extract info from filename
                filename = item_path.stem
                parts = filename.split('_')
                
                # Info panel
                info_frame = tk.Frame(card, bg='#2a2a2a')
                info_frame.pack(fill=tk.X, pady=(0, 10))
                
                if len(parts) >= 4:
                    player_id = parts[1]
                    frame_num = parts[3]
                    
                    # Player and frame info
                    tk.Label(info_frame, text=f"Player {player_id} | Frame {frame_num}", 
                            font=('Segoe UI', 12, 'bold'), bg='#2a2a2a', fg='#ffffff').pack()
                    
                    # File info
                    file_size = item_path.stat().st_size / 1024  # KB
                    size_text = f"{file_size:.1f} KB" if file_size < 1024 else f"{file_size/1024:.1f} MB"
                    
                    tk.Label(info_frame, text=f"Size: {size_text}", 
                            font=('Segoe UI', 9), bg='#2a2a2a', fg='#888888').pack()
                else:
                    # Fallback info
                    tk.Label(info_frame, text=filename[:20] + "..." if len(filename) > 20 else filename, 
                            font=('Segoe UI', 10, 'bold'), bg='#2a2a2a', fg='#ffffff').pack()
                
                # Action hint
                icon = "🔍 Click to view" if item_type == "image" else "▶️ Click to play"
                tk.Label(info_frame, text=icon, 
                        font=('Segoe UI', 10), bg='#2a2a2a', fg='#00d4ff').pack(pady=(5, 0))
                
            except (cv2.error, OSError, Exception) as e:
                print(f"[WARNING] Failed to load {item_path}: {e}")
                continue
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def show_preview(self, path, item_type):
        self.current_view = "preview"
        self.clear_container()
        
        header = tk.Frame(self.main_container, bg='#2a2a2a', height=80)
        header.pack(fill=tk.X)
        
        title = "Image Preview" if item_type == "image" else "Video Preview"
        tk.Label(header, text=title, 
                font=('Segoe UI', 22, 'bold'), bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=40, pady=15)
        
        tk.Button(header, text="← Back to Gallery", command=self.show_violations,
                 bg='#e74c3c', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                 padx=30, pady=10, relief=tk.FLAT, cursor='hand2').pack(side=tk.RIGHT, padx=40)
        
        tk.Label(header, text="ESC: Back to Gallery", 
                font=('Segoe UI', 11), bg='#2a2a2a', fg='#888888').pack(side=tk.RIGHT, padx=20)
        
        preview_frame = tk.Frame(self.main_container, bg='#000000')
        preview_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.preview_label = tk.Label(preview_frame, bg='#000000')
        self.preview_label.pack(fill=tk.BOTH, expand=True)
        
        if item_type == "image":
            self.show_image_preview(path)
        else:
            self.show_video_preview(path)
    
    def show_image_preview(self, path):
        img = cv2.imread(path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            screen_w = self.root.winfo_screenwidth() - 100
            screen_h = self.root.winfo_screenheight() - 200
            scale = min(screen_w / w, screen_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            img_resized = cv2.resize(img_rgb, (new_w, new_h))
            
            img_pil = Image.fromarray(img_resized)
            img_tk = ImageTk.PhotoImage(image=img_pil)
            
            self.preview_label.configure(image=img_tk)
            self.preview_label.image = img_tk
    
    def delete_all_violations(self):
        """Delete all violation screenshots, videos, and logs"""
        if not messagebox.askyesno("Confirm Delete All", 
                                  "Are you sure you want to delete ALL violation data?\n\nThis includes:\n• Screenshots\n• Videos\n• Violation logs\n\nThis action cannot be undone."):
            return
        
        try:
            screenshots_dir = BASE_DIR / "violations" / "screenshots"
            videos_dir = BASE_DIR / "violations" / "videos"
            
            deleted_count = 0
            
            # Delete all screenshots
            if screenshots_dir.exists():
                for file in screenshots_dir.glob("*.jpg"):
                    file.unlink()
                    deleted_count += 1
            
            # Delete all videos
            if videos_dir.exists():
                for file in videos_dir.glob("*.mp4"):
                    file.unlink()
                    deleted_count += 1
            
            # Clear violation logs
            try:
                from violation_logger import get_violation_logger
                logger = get_violation_logger()
                logger.clear_logs()
                print("[INFO] Violation logs cleared")
            except Exception as e:
                print(f"[WARNING] Could not clear violation logs: {e}")
            
            messagebox.showinfo("Delete Complete", 
                              f"Successfully deleted {deleted_count} violation files and cleared all logs.")
            self.show_violations()  # Refresh the gallery
            
        except Exception as e:
            messagebox.showerror("Delete Error", f"Failed to delete files: {str(e)}")
    
    def show_video_preview(self, path):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        delay = max(1, int(1000 / fps))
        screen_w = self.root.winfo_screenwidth() - 100
        screen_h = self.root.winfo_screenheight() - 200

        def next_frame():
            if self.current_view != "preview":
                cap.release()
                return
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.root.after(delay, next_frame)
                return
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]
            scale = min(screen_w / w, screen_h / h)
            frame_resized = cv2.resize(frame_rgb, (int(w * scale), int(h * scale)))
            img_tk = ImageTk.PhotoImage(image=Image.fromarray(frame_resized))
            try:
                self.preview_label.configure(image=img_tk)
                self.preview_label.image = img_tk
            except tk.TclError:
                cap.release()
                return
            self.root.after(delay, next_frame)

        self.root.after(0, next_frame)
    
    def run(self):
        self.show_home()
        self.root.mainloop()

def main():
    """Main entry point with startup checks"""
    # Check dependencies first
    if not check_dependencies():
        return
    
    # Setup directories
    setup_directories()
    
    # Download models
    download_models()
    
    # Start the application
    app = KabadiApp()
    app.run()

if __name__ == "__main__":
    main()