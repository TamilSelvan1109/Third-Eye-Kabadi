import cv2
import json
import numpy as np
import os
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageTk

_BASE_DIR = Path(__file__).resolve().parent

class FrameSelectorGUI:
    def __init__(self, vid_path):
        self.video_path = vid_path
        self.root = tk.Tk()
        self.root.title("Boundary Configuration")
        self.root.state('zoomed')  # Fullscreen
        self.root.configure(bg='#1a1a1a')
        
        self.cap = cv2.VideoCapture(vid_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Cannot open video: {vid_path}")
            self.root.destroy()
            return
            
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.current_frame = 0
        self.selected_frame = None
        self.is_playing = False
        self.current_img = None
        
        # Drawing State Variables
        self.detection_method = None
        self.draw_mode = "IDLE" 
        self.points = []
        self.hough_lines = []
        self.selected_line_idx = -1
        self.hough_anim_step = 0
        
        self.action_instruction = tk.StringVar()
        self.action_instruction.set("Ready")

        self.setup_ui()
        self.show_frame(0)
        
    def setup_ui(self):
        # Header
        header = tk.Frame(self.root, bg='#2a2a2a', height=60)
        header.pack(fill=tk.X)
        
        tk.Label(header, text="Boundary Configuration", 
                font=('Segoe UI', 20, 'bold'), bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=20, pady=12)
        
        tk.Button(header, text="Exit", command=self.on_close,
                 bg='#f44336', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                 padx=20, pady=6, relief=tk.FLAT, cursor='hand2').pack(side=tk.RIGHT, padx=20)
        
        # Main content
        content = tk.Frame(self.root, bg='#1a1a1a')
        content.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Video
        left_panel = tk.Frame(content, bg='#242424', relief=tk.RIDGE, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        
        video_header = tk.Frame(left_panel, bg='#2a2a2a')
        video_header.pack(fill=tk.X)
        tk.Label(video_header, text="Video Preview", font=('Segoe UI', 12, 'bold'),
                bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=12, pady=8)
        
        video_name = os.path.basename(self.video_path)
        tk.Label(video_header, text=f"Source: {video_name}", font=('Segoe UI', 9),
                bg='#2a2a2a', fg='#888888').pack(side=tk.RIGHT, padx=12)
        
        self.canvas = tk.Canvas(left_panel, bg='#000000', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        self._canvas_image_id = None
        
        # Bind Mouse Clicks for drawing on canvas
        self.canvas.bind('<Button-1>', self.on_canvas_click)
        self.canvas.bind('<Button-3>', self.on_canvas_right_click)
        self.root.bind('<Key>', self.key_pressed)
        
        # Set initial cursor
        self.canvas.config(cursor="arrow")
        self._slider_updating = False
        
        # Info bar
        info_bar = tk.Frame(left_panel, bg='#2a2a2a', height=35)
        info_bar.pack(fill=tk.X)
        
        self.frame_label = tk.Label(info_bar, text="Frame: 0 / 0", 
                                    font=('Segoe UI', 10, 'bold'), bg='#2a2a2a', fg='#ffffff')
        self.frame_label.pack(side=tk.LEFT, padx=12, pady=6)
        
        self.time_label = tk.Label(info_bar, text="Time: 00:00", 
                                   font=('Segoe UI', 10, 'bold'), bg='#2a2a2a', fg='#ffffff')
        self.time_label.pack(side=tk.RIGHT, padx=12, pady=6)
        
        # Right panel - Controls
        right_panel = tk.Frame(content, bg='#242424', width=380, relief=tk.RIDGE, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)
        
        # Instructions
        tk.Label(right_panel, text="Instructions", font=('Segoe UI', 11, 'bold'),
                bg='#2a2a2a', fg='#ffffff').pack(fill=tk.X, pady=(10, 8))
        
        inst_frame = tk.Frame(right_panel, bg='#2a2a2a')
        inst_frame.pack(fill=tk.X, padx=12, pady=(0, 10))
        
        for inst in ["1. Navigate to a clear frame", "2. Avoid frames with people", 
                     "3. Select detection method below", "4. Draw directly on the video preview"]:
            tk.Label(inst_frame, text=inst, font=('Segoe UI', 9), bg='#2a2a2a', 
                    fg='#cccccc', anchor='w').pack(fill=tk.X, pady=1)
        
        tk.Frame(right_panel, bg='#555555', height=1).pack(fill=tk.X, padx=12, pady=8)
        
        # Playback controls
        tk.Label(right_panel, text="Playback Controls", font=('Segoe UI', 10, 'bold'),
                bg='#242424', fg='#ffffff').pack(pady=(5, 8))
        
        playback_frame = tk.Frame(right_panel, bg='#242424')
        playback_frame.pack(pady=5)
        
        btn_style = {'font': ('Segoe UI', 9, 'bold'), 'width': 4, 'relief': tk.FLAT, 
                    'cursor': 'hand2', 'bg': '#3a3a3a', 'fg': '#ffffff', 'pady': 8}
        
        tk.Button(playback_frame, text="|◄◄", command=self.first_frame, **btn_style).grid(row=0, column=0, padx=2)
        tk.Button(playback_frame, text="◄◄", command=lambda: self.jump_frames(-10), **btn_style).grid(row=0, column=1, padx=2)
        tk.Button(playback_frame, text="◄", command=self.prev_frame, **btn_style).grid(row=0, column=2, padx=2)
        self.play_btn = tk.Button(playback_frame, text="▶", command=self.toggle_play, **btn_style)
        self.play_btn.grid(row=0, column=3, padx=2)
        tk.Button(playback_frame, text="►", command=self.next_frame, **btn_style).grid(row=0, column=4, padx=2)
        tk.Button(playback_frame, text="►►", command=lambda: self.jump_frames(10), **btn_style).grid(row=0, column=5, padx=2)
        tk.Button(playback_frame, text="►►|", command=self.last_frame, **btn_style).grid(row=0, column=6, padx=2)
        
        # Frame slider
        tk.Label(right_panel, text="Frame Position", font=('Segoe UI', 9, 'bold'),
                bg='#242424', fg='#cccccc').pack(pady=(10, 3))
        
        self.slider = tk.Scale(right_panel, from_=0, to=self.total_frames-1, 
                              orient=tk.HORIZONTAL, command=self.on_slider_change,
                              bg='#2a2a2a', fg='#ffffff', highlightthickness=0,
                              length=350, sliderlength=20, showvalue=False)
        self.slider.pack(pady=5, padx=12)
        
        tk.Frame(right_panel, bg='#555555', height=1).pack(fill=tk.X, padx=12, pady=10)
        
        # Dynamic Container for Methods or Drawing Actions
        self.controls_container = tk.Frame(right_panel, bg='#242424')
        self.controls_container.pack(fill=tk.BOTH, expand=True)

        # Method Selection Sub-Frame
        self.method_frame = tk.Frame(self.controls_container, bg='#242424')
        self.method_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(self.method_frame, text="Detection Method", font=('Segoe UI', 11, 'bold'),
                bg='#242424', fg='#ffffff').pack(pady=(5, 8))
        
        method_btn_style = {'font': ('Segoe UI', 10, 'bold'), 'relief': tk.FLAT,
                           'cursor': 'hand2', 'fg': '#ffffff', 'pady': 10}
        
        tk.Button(self.method_frame, text="Two Points Line", command=lambda: self.select_method("TWO_POINTS"),
                 bg='#2196F3', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)
        tk.Button(self.method_frame, text="Multi Points Line", command=lambda: self.select_method("MULTIPOINTS"),
                 bg='#FF9800', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)
        tk.Button(self.method_frame, text="Auto Detect (Hough)", command=lambda: self.select_method("HOUGH"),
                 bg='#4CAF50', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)

        # Drawing Action Sub-Frame (Hidden Initially)
        self.action_frame = tk.Frame(self.controls_container, bg='#242424')
        
        tk.Label(self.action_frame, text="Drawing Mode Active", font=('Segoe UI', 11, 'bold'),
                bg='#242424', fg='#00FF00').pack(pady=(5, 8))
                
        tk.Label(self.action_frame, textvariable=self.action_instruction, font=('Segoe UI', 9),
                bg='#242424', fg='#FFEB3B', wraplength=340).pack(pady=(0, 15))
        
        tk.Button(self.action_frame, text="SAVE BOUNDARY", command=self.save_line,
                 bg='#4CAF50', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)
        tk.Button(self.action_frame, text="RESET DRAWING", command=self.reset_drawing,
                 bg='#f44336', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)
        tk.Button(self.action_frame, text="CANCEL", command=self.cancel_drawing,
                 bg='#888888', **method_btn_style).pack(fill=tk.X, padx=12, pady=3)

        # Keyboard bindings
        self.root.bind('<Left>', lambda e: self.prev_frame())
        self.root.bind('<Right>', lambda e: self.next_frame())
        self.root.bind('<space>', lambda e: self.toggle_play())
        self.root.bind('<Home>', lambda e: self.first_frame())
        self.root.bind('<End>', lambda e: self.last_frame())
        self.root.bind('<Escape>', lambda e: self.cancel_drawing())
    
    # ------------------- Navigation Functions -------------------
    def on_slider_change(self, value):
        if self.detection_method: return
        if self._slider_updating: return
        self.current_frame = int(value)
        self._show_frame_internal(self.current_frame)
    
    def show_frame(self, frame_num):
        if self.detection_method: return
        frame_num = max(0, min(frame_num, self.total_frames - 1))
        self.current_frame = frame_num
        self._slider_updating = True
        self.slider.set(frame_num)
        self._slider_updating = False
        self._show_frame_internal(frame_num)

    def _show_frame_internal(self, frame_num):
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        if ret:
            self.selected_frame = frame.copy()
            self.refresh_canvas()
            self.frame_label.config(text=f"Frame: {frame_num} / {self.total_frames}")
            time_sec = frame_num / self.fps if self.fps > 0 else 0
            mins = int(time_sec // 60)
            secs = int(time_sec % 60)
            self.time_label.config(text=f"Time: {mins:02d}:{secs:02d}")
            
    def refresh_canvas(self, custom_frame=None):
        if self.selected_frame is None: return

        if custom_frame is not None:
            frame_to_draw = custom_frame.copy()
        else:
            frame_to_draw = self.selected_frame.copy()
            self.apply_drawings(frame_to_draw)

        h, w = frame_to_draw.shape[:2]

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10: canvas_w, canvas_h = 900, 650

        scale = min(canvas_w / w, canvas_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        self.current_scale = scale
        self.img_offset_x = max(0, (canvas_w - new_w) // 2)
        self.img_offset_y = max(0, (canvas_h - new_h) // 2)

        frame_resized = cv2.resize(frame_to_draw, (new_w, new_h))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        img = Image.fromarray(frame_rgb)
        self.current_img = ImageTk.PhotoImage(image=img)

        if self._canvas_image_id is None:
            self._canvas_image_id = self.canvas.create_image(
                self.img_offset_x, self.img_offset_y, anchor='nw', image=self.current_img
            )
        else:
            self.canvas.itemconfig(self._canvas_image_id, image=self.current_img)
            self.canvas.coords(self._canvas_image_id, self.img_offset_x, self.img_offset_y)

    # ------------------- Playback -------------------
    def first_frame(self):
        self.is_playing = False
        self.play_btn.config(text="▶")
        self.show_frame(0)
    
    def last_frame(self):
        self.is_playing = False
        self.play_btn.config(text="▶")
        self.show_frame(self.total_frames - 1)
    
    def prev_frame(self):
        self.is_playing = False
        self.play_btn.config(text="▶")
        self.show_frame(self.current_frame - 1)
    
    def next_frame(self):
        self.is_playing = False
        self.play_btn.config(text="▶")
        self.show_frame(self.current_frame + 1)
    
    def jump_frames(self, delta):
        self.is_playing = False
        self.play_btn.config(text="▶")
        self.show_frame(self.current_frame + delta)
    
    def toggle_play(self):
        if self.detection_method: return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_btn.config(text="■")
            self.play_video()
        else:
            self.play_btn.config(text="▶")
    
    def play_video(self):
        if self.is_playing and self.current_frame < self.total_frames - 1:
            next_frame = self.current_frame + 1
            self.current_frame = next_frame
            self._slider_updating = True
            self.slider.set(next_frame)
            self._slider_updating = False
            self._show_frame_internal(next_frame)
            delay = int(1000 / self.fps) if self.fps > 0 else 33
            self.root.after(delay, self.play_video)
        else:
            self.is_playing = False
            self.play_btn.config(text="▶")

    # ------------------- Drawing & Mouse Logic -------------------
    def select_method(self, method):
        if self.selected_frame is None: return
        self.is_playing = False
        self.play_btn.config(text="▶")
        
        # UI Swap
        self.method_frame.pack_forget()
        self.action_frame.pack(fill=tk.BOTH, expand=True)
        
        self.detection_method = method
        self.points = []
        self.hough_lines = []
        self.selected_line_idx = -1
        
        if method == "HOUGH":
            self.start_hough_animation()
        else:
            self.draw_mode = "DRAWING"
            self.canvas.config(cursor="crosshair")
            self.action_instruction.set("Click directly on the video screen to place points.\nRight-click to finish (Multi).")
            self.refresh_canvas()

    def reset_drawing(self):
        self.points = []
        self.hough_lines = []
        self.selected_line_idx = -1
        if self.detection_method == "HOUGH":
            self.start_hough_animation()
        else:
            self.draw_mode = "DRAWING"
            self.canvas.config(cursor="crosshair")
            self.refresh_canvas()

    def cancel_drawing(self):
        self.detection_method = None
        self.draw_mode = "IDLE"
        self.canvas.config(cursor="arrow")
        self.action_frame.pack_forget()
        self.method_frame.pack(fill=tk.BOTH, expand=True)
        self.refresh_canvas()
        
    def on_canvas_click(self, event):
        if self.detection_method is None or self.draw_mode == "ANIMATING": return
        
        # Map Tkinter click to Original Image Coordinates
        img_x = event.x - self.img_offset_x
        img_y = event.y - self.img_offset_y
        
        # Ignore clicks outside the scaled image bounds
        if img_x < 0 or img_y < 0: return
        
        real_x = int(img_x / self.current_scale)
        real_y = int(img_y / self.current_scale)
        
        h, w = self.selected_frame.shape[:2]
        if real_x >= w or real_y >= h: return

        if self.detection_method == "TWO_POINTS":
            if len(self.points) < 2:
                self.points.append((real_x, real_y))
                if len(self.points) == 2:
                    self.draw_mode = "DONE"
                    self.action_instruction.set("Line Complete. Click SAVE BOUNDARY.")
                    
        elif self.detection_method == "MULTIPOINTS":
            if self.draw_mode != "DONE":
                self.points.append((real_x, real_y))
                
        elif self.detection_method == "HOUGH" and self.draw_mode == "HOUGH_SELECT":
            self.select_hough_line_click(real_x, real_y)
            
        self.refresh_canvas()

    def on_canvas_right_click(self, event):
        if self.detection_method == "MULTIPOINTS" and len(self.points) > 1:
            self.draw_mode = "DONE"
            self.action_instruction.set("Line Complete. Click SAVE BOUNDARY.")
            self.refresh_canvas()

    def key_pressed(self, event):
        if self.detection_method == "HOUGH" and self.draw_mode == "HOUGH_SELECT":
            if event.char in "12345678":
                idx = int(event.char) - 1
                if idx < len(self.hough_lines):
                    self.selected_line_idx = idx
                    self.draw_mode = "DONE"
                    self.action_instruction.set(f"Line {idx+1} Selected. Click SAVE BOUNDARY.")
                    self.refresh_canvas()

    def select_hough_line_click(self, x, y):
        h, w = self.selected_frame.shape[:2]
        for i, line in enumerate(self.hough_lines[:8]):
            rho, theta = line[0]
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho, b * rho
            
            if abs(b) > 0.001:
                x1, y1 = 0, int(y0 - (x0 * a / b))
                x2, y2 = w, int(y0 + ((w - x0) * a / b))
            else:
                x1, y1 = int(x0), 0
                x2, y2 = int(x0), h
            
            center_x, center_y = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5 <= 40:
                self.selected_line_idx = i
                self.draw_mode = "DONE"
                self.action_instruction.set(f"Line {i+1} Selected. Click SAVE BOUNDARY.")
                self.refresh_canvas()
                break

    def apply_drawings(self, frame):
        h, w = frame.shape[:2]
        
        # Draw Manual Points
        if self.detection_method in ["TWO_POINTS", "MULTIPOINTS"]:
            for i in range(len(self.points) - 1):
                cv2.line(frame, self.points[i], self.points[i+1], (0, 0, 255), 3)
                cv2.circle(frame, self.points[i], 6, (0, 255, 0), -1)
            if self.points:
                cv2.circle(frame, self.points[-1], 6, (0, 255, 0), -1)
            if self.detection_method == "TWO_POINTS" and len(self.points) == 2:
                cv2.line(frame, self.points[0], self.points[1], (0, 255, 0), 3)

        # Draw Hough Results
        elif self.detection_method == "HOUGH" and self.draw_mode in ["HOUGH_SELECT", "DONE"]:
            for i, line in enumerate(self.hough_lines[:8]):
                rho, theta = line[0]
                a, b = np.cos(theta), np.sin(theta)
                x0, y0 = a * rho, b * rho
                
                if abs(b) > 0.001:
                    x1, y1 = 0, int(y0 - (x0 * a / b))
                    x2, y2 = w, int(y0 + ((w - x0) * a / b))
                else:
                    x1, y1 = int(x0), 0
                    x2, y2 = int(x0), h
                
                x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
                x2, y2 = max(0, min(w, x2)), max(0, min(h, y2))
                
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                
                if i == self.selected_line_idx:
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 6)
                    cv2.circle(frame, (cx, cy), 35, (0, 255, 0), -1)
                else:
                    cv2.line(frame, (x1, y1), (x2, y2), (150, 150, 150), 2)
                    cv2.circle(frame, (cx, cy), 35, (0, 255, 255), 3)
                
                cv2.putText(frame, str(i+1), (cx-15, cy+15), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    # ------------------- Hough Slideshow Animation -------------------
    def start_hough_animation(self):
        self.draw_mode = "ANIMATING"
        self.hough_anim_step = 0
        self.action_instruction.set("Scanning image automatically...")
        self.animate_hough_step()

    def animate_hough_step(self):
        if self.draw_mode != "ANIMATING": return
        
        frame = self.selected_frame.copy()
        h, w = frame.shape[:2]
        scan_y_start = int(h * 0.4)
        
        # Stage 1: The Scanner (20 frames)
        if self.hough_anim_step <= 20:
            progress = self.hough_anim_step / 20.0
            current_y = int(scan_y_start + (h - scan_y_start) * progress)
            
            # Draw blue overlay for scanned zone
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, scan_y_start), (w, current_y), (255, 0, 0), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # Laser Line
            cv2.line(frame, (0, current_y), (w, current_y), (0, 0, 255), 4)
            cv2.putText(frame, "HOUGH SCANNING IN PROGRESS...", (50, current_y - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                        
            self.refresh_canvas(frame)
            self.hough_anim_step += 1
            self.root.after(40, self.animate_hough_step)
            
        # Stage 2: Show Edge Detection Filter (1 frame, pause)
        elif self.hough_anim_step == 21:
            bottom_region = frame[scan_y_start:, :]
            gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            edges = cv2.Canny(cv2.GaussianBlur(clahe.apply(gray), (3, 3), 0), 40, 120)
            
            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            frame[scan_y_start:, :] = edges_bgr
            cv2.putText(frame, "APPLYING CANNY EDGE DETECTION...", (50, scan_y_start + 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            self.refresh_canvas(frame)
            self.hough_anim_step += 1
            self.root.after(700, self.animate_hough_step)
            
        # Stage 3: Detect and render final lines
        elif self.hough_anim_step == 22:
            self.detect_real_hough_lines(self.selected_frame)
            self.draw_mode = "HOUGH_SELECT"
            self.canvas.config(cursor="crosshair")
            self.action_instruction.set("Press number keys (1-8) or click a circle to select the correct line.")
            self.refresh_canvas()

    def detect_real_hough_lines(self, image):
        h, w = image.shape[:2]
        bottom_region = image[int(h*0.4):, :]
        gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        edges = cv2.Canny(cv2.GaussianBlur(clahe.apply(gray), (3, 3), 0), 40, 120, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=50)
        
        self.hough_lines = []
        if lines is not None:
            for line in lines[:8]:
                rho, theta = line[0]
                adjusted_rho = rho + (int(h*0.4)) * np.sin(theta)
                self.hough_lines.append([[adjusted_rho, theta]])

    # ------------------- Save Config -------------------
    def save_line(self):
        real_points = []
        if self.detection_method == "HOUGH" and self.selected_line_idx >= 0:
            line = self.hough_lines[self.selected_line_idx]
            rho, theta = line[0]
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho, b * rho
            x1 = int(x0 + 1500 * (-b))
            y1 = int(y0 + 1500 * (a))
            x2 = int(x0 - 1500 * (-b))
            y2 = int(y0 - 1500 * (a))
            real_points = [(x1, y1), (x2, y2)]
        elif self.detection_method in ["TWO_POINTS", "MULTIPOINTS"] and len(self.points) >= 2:
            real_points = self.points
        else:
            messagebox.showwarning("Warning", "Please complete the line selection first!")
            return
            
        data = {"boundary_points": real_points, "method": self.detection_method}
        config_path = str(_BASE_DIR / "config.json")
        with open(config_path, "w") as f:
            json.dump(data, f)
        
        print(f"Boundary saved: {self.detection_method}")
        self.on_close()

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()
    
    def on_close(self):
        self.is_playing = False
        self.cap.release()
        self.root.destroy()

def main():
    import sys
    if len(sys.argv) > 1:
        vid_path = sys.argv[1]
    else:
        vid_path = "video.mp4"  # Fallback
    
    gui = FrameSelectorGUI(vid_path)
    gui.run()

if __name__ == "__main__":
    main()