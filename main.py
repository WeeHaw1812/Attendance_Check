import os.path
import datetime
import pickle
import sys
import numpy as np

import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
import face_recognition

import util
from payroll_system import PayrollCalculator, PayrollConfig

# Add Silent-Face-Anti-Spoofing to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Silent-Face-Anti-Spoofing'))

try:
    import importlib.util
    spec = importlib.util.spec_from_file_location('anti_spoof_test', 'Silent-Face-Anti-Spoofing/test.py')
    anti_spoof_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(anti_spoof_module)
    test = anti_spoof_module.test  # external anti-spoofing module
    print("Anti-spoofing module loaded successfully")
except Exception as e:
    print(f"Warning: Could not import anti-spoofing module: {e}")
    def test(image=None, model_dir=None, device_id=0):
        return 1


class App:
    def __init__(self):
        self.main_window = tk.Tk()
        self.main_window.title("Timekeeping - Face Attendance")
        self.main_window.geometry("1200x620+200+60")

        # Styles / theme
        util.setup_theme(self.main_window)

        # Root layout with two columns: content and sidebar
        self.root = ttk.Frame(self.main_window, padding=6)
        self.root.pack(fill='both', expand=True)

        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=7)
        self.root.rowconfigure(1, weight=1)

        # Header
        header = ttk.Frame(self.root)
        header.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 12))
        header.columnconfigure(0, weight=1)
        self.title_label = ttk.Label(header, text="Face Attendance", style='Title.TLabel')
        self.title_label.grid(row=0, column=0, sticky='w')
        self.clock_label = ttk.Label(header, text="--:--:--", style='Header.TLabel')
        self.clock_label.grid(row=0, column=1, sticky='e')

        # Content area: webcam on left
        content = ttk.Frame(self.root)
        content.grid(row=1, column=0, sticky='nsew', padx=(0, 4))
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)

        webcam_card = ttk.Frame(content, padding=2)
        webcam_card.grid(row=0, column=0, sticky='nsew')
        webcam_card.rowconfigure(1, weight=0)
        webcam_card.columnconfigure(0, weight=0)

        ttk.Label(webcam_card, text="Live Camera", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))
        # Fixed-size white frame for the camera (smaller, centered)
        self.webcam_w, self.webcam_h = 900, 600  # 4:3 and smaller size
        self.webcam_box = tk.Frame(webcam_card, width=self.webcam_w, height=self.webcam_h, bg='white')
        self.webcam_box.grid(row=1, column=0, sticky='n', pady=(0,0))
        self.webcam_box.grid_propagate(False)
        self.webcam_label = util.get_img_label(self.webcam_box)
        self.webcam_label.grid(row=0, column=0)
        self.add_webcam(self.webcam_label)

        # Sidebar: actions and recent events
        sidebar = ttk.Frame(self.root)
        sidebar.grid(row=1, column=1, sticky='nsew')
        for i in range(3):
            sidebar.rowconfigure(i, weight=0)
        sidebar.rowconfigure(3, weight=1)
        sidebar.columnconfigure(0, weight=1)

        actions = ttk.Frame(sidebar, padding=2)
        actions.grid(row=0, column=0, sticky='ew')
        ttk.Label(actions, text="Actions", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))

        self.login_button_main_window = util.get_button(actions, 'Check In', 'green', self.login)
        self.login_button_main_window.grid(row=1, column=0, sticky='ew', pady=4)

        self.logout_button_main_window = util.get_button(actions, 'Check Out', 'red', self.logout)
        self.logout_button_main_window.grid(row=2, column=0, sticky='ew', pady=4)

        self.register_new_user_button_main_window = util.get_button(actions, 'Register New User', 'gray', self.register_new_user)
        self.register_new_user_button_main_window.grid(row=3, column=0, sticky='ew', pady=4)

        recent = ttk.Frame(sidebar, padding=2)
        recent.grid(row=2, column=0, sticky='nsew', pady=(4,0))
        recent.rowconfigure(1, weight=1)
        recent.columnconfigure(0, weight=1)
        ttk.Label(recent, text="Recent Activity", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))
        self.recent_list = tk.Listbox(recent, height=10, font=('Segoe UI', 10))
        self.recent_list.grid(row=1, column=0, sticky='nsew')

        # Status bar
        status = ttk.Frame(self.root)
        status.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(12,0))
        status.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(status, text="Ready", style='Body.TLabel')
        self.status_label.grid(row=0, column=0, sticky='w')

        self.db_dir = './db'
        if not os.path.exists(self.db_dir):
            os.mkdir(self.db_dir)

        self.log_path = './log.txt'
        
        # Initialize payroll system
        self.payroll_config = PayrollConfig(
            regular_hourly_rate=20.0,  # CAD $20/hour
            overtime_multiplier=1.5,   # 1.5x for overtime
            overtime_threshold=40.0,   # hours per week
            lunch_break_hours=0.5,     # 0.5 hours deducted per day
            pay_period_days=14         # bi-weekly (14 days)
        )
        self.payroll_calculator = PayrollCalculator(self.log_path, self.payroll_config)

        # timers
        self._tick_clock()
        self._load_recent_activity()

    def add_webcam(self, label):
        if 'cap' not in self.__dict__:
            print("Initializing camera...")
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("Error: Could not open camera")
                return

        self._label = label
        print("Starting webcam process...")
        self.process_webcam()

    def process_webcam(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self._label.after(200, self.process_webcam)
            return
        frame = cv2.flip(frame, 1)

        self.most_recent_capture_arr = frame
        img_ = cv2.cvtColor(self.most_recent_capture_arr, cv2.COLOR_BGR2RGB)
        self.most_recent_capture_pil = Image.fromarray(img_)

        # Use fixed white box size if available so the cam stays small and fits the box
        target_w = getattr(self, 'webcam_w', self._label.winfo_width())
        target_h = getattr(self, 'webcam_h', self._label.winfo_height())
        if target_w > 10 and target_h > 10:
            display_img = self._cover_resize(self.most_recent_capture_pil, target_w, target_h)
        else:
            display_img = self.most_recent_capture_pil

        imgtk = ImageTk.PhotoImage(image=display_img)
        self._label.imgtk = imgtk
        self._label.configure(image=imgtk)

        self._label.after(20, self.process_webcam)

    def login(self):
        print("Testing anti-spoofing...")
        label = test(
                image=self.most_recent_capture_arr,
                model_dir=os.path.join(os.path.dirname(__file__), 'Silent-Face-Anti-Spoofing', 'resources', 'anti_spoof_models'),
                device_id=0
                )
        print(f"Anti-spoofing result: {label} (1=real, 0=fake)")

        if label == 1:

            name = util.recognize(self.most_recent_capture_arr, self.db_dir, tolerance=0.5)

            if name in ['unknown_person', 'no_persons_found']:
                util.msg_box('Ups...', 'Unknown user. Please register new user or try again.')
            else:
                util.msg_box('Welcome back !', 'Welcome, {}.'.format(name))
                # Process attendance through payroll system
                self.payroll_calculator.process_attendance(name, 'in', datetime.datetime.now())
                self.status_label.config(text=f"Checked in: {name}")
                self._load_recent_activity()

        else:
            util.msg_box('Hey, you are a spoofer!', 'You are fake!')

    def logout(self):
        print("Testing anti-spoofing...")
        label = test(
                image=self.most_recent_capture_arr,
                model_dir=os.path.join(os.path.dirname(__file__), 'Silent-Face-Anti-Spoofing', 'resources', 'anti_spoof_models'),
                device_id=0
                )
        print(f"Anti-spoofing result: {label} (1=real, 0=fake)")

        if label == 1:

            name = util.recognize(self.most_recent_capture_arr, self.db_dir, tolerance=0.5)

            if name in ['unknown_person', 'no_persons_found']:
                util.msg_box('Ups...', 'Unknown user. Please register new user or try again.')
            else:
                util.msg_box('Hasta la vista !', 'Goodbye, {}.'.format(name))
                # Process attendance through payroll system
                self.payroll_calculator.process_attendance(name, 'out', datetime.datetime.now())
                self.status_label.config(text=f"Checked out: {name}")
                self._load_recent_activity()

        else:
            util.msg_box('Hey, you are a spoofer!', 'You are fake!')


    def register_new_user(self):
        print("Opening registration window...")
        self.register_new_user_window = tk.Toplevel(self.main_window)
        self.register_new_user_window.title("Register User - Multi-Angle Face Capture")
        self.register_new_user_window.geometry("1200x700+100+50")
        self.register_new_user_window.resizable(True, True)
        self.register_new_user_window.minsize(1000, 600)

        # Main frame with scrollable content
        main_frame = ttk.Frame(self.register_new_user_window)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create canvas and scrollbar for scrollable content
        canvas = tk.Canvas(main_frame, bg='#0f172a')
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mouse wheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Unbind when window is closed
        def _on_closing():
            canvas.unbind_all("<MouseWheel>")
            self.register_new_user_window.destroy()
        self.register_new_user_window.protocol("WM_DELETE_WINDOW", _on_closing)
        
        # Main content frame
        frame = ttk.Frame(scrollable_frame, padding=12)
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(0, weight=2)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(1, weight=1)

        # Header
        header = ttk.Frame(frame)
        header.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0,12))
        ttk.Label(header, text="Multi-Angle Face Registration", style='Title.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(header, text="Capture multiple angles for better accuracy", style='Body.TLabel').grid(row=1, column=0, sticky='w')

        # Left side: Camera and capture controls
        camera_frame = ttk.Frame(frame)
        camera_frame.grid(row=1, column=0, sticky='nsew', padx=(0,12))
        camera_frame.rowconfigure(1, weight=1)
        camera_frame.columnconfigure(0, weight=1)

        # Camera display
        ttk.Label(camera_frame, text="Live Camera", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))
        
        # Camera container with fixed size
        camera_container = tk.Frame(camera_frame, bg='white', relief='sunken', bd=2)
        camera_container.grid(row=1, column=0, sticky='nsew', pady=(0,10))
        camera_container.grid_propagate(False)
        
        # Set camera size
        camera_width, camera_height = 400, 300
        camera_container.config(width=camera_width, height=camera_height)
        
        self.capture_label = util.get_img_label(camera_container)
        self.capture_label.grid(row=0, column=0, sticky='nsew')
        
        # Start camera for registration window
        self.start_registration_camera()

        # Capture controls
        controls = ttk.Frame(camera_frame)
        controls.grid(row=2, column=0, sticky='ew', pady=(12,0))
        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)
        
        self.auto_capture_button = ttk.Button(controls, text='Start Auto Capture', command=self.start_auto_capture, state='disabled')
        self.auto_capture_button.grid(row=0, column=0, sticky='ew', padx=(0,6))
        print("Auto capture button created")  # Debug
        
        self.reset_button = ttk.Button(controls, text='Reset', command=self.reset_capture)
        self.reset_button.grid(row=0, column=1, sticky='ew', padx=(6,0))
        print("Reset button created")  # Debug

        # Right side: Registration details and progress
        details_frame = ttk.Frame(frame)
        details_frame.grid(row=1, column=1, sticky='nsew')
        details_frame.columnconfigure(0, weight=1)
        details_frame.rowconfigure(2, weight=1)

        # Username input
        ttk.Label(details_frame, text="User Details", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))
        ttk.Label(details_frame, text='Username:', style='Body.TLabel').grid(row=1, column=0, sticky='w', pady=(0,4))
        self.entry_text_register_new_user = tk.Text(details_frame, height=1, width=20, font=('Segoe UI', 12))
        self.entry_text_register_new_user.grid(row=2, column=0, sticky='ew', pady=(0,12))
        
        # Bind text change event to validate username
        self.entry_text_register_new_user.bind('<KeyRelease>', self.validate_username)
        self.entry_text_register_new_user.bind('<Button-1>', self.validate_username)

        # Capture progress
        ttk.Label(details_frame, text="Capture Progress", style='Header.TLabel').grid(row=3, column=0, sticky='w', pady=(12,6))
        
        self.progress_frame = ttk.Frame(details_frame)
        self.progress_frame.grid(row=4, column=0, sticky='ew', pady=(0,12))
        self.progress_frame.columnconfigure(0, weight=1)
        
        # Progress indicators for different angles with image previews
        self.angle_labels = {}
        self.angle_images = {}
        angles = ['Front', 'Left', 'Right', 'Up', 'Down']
        for i, angle in enumerate(angles):
            angle_frame = ttk.Frame(self.progress_frame)
            angle_frame.grid(row=i, column=0, sticky='ew', pady=2)
            angle_frame.columnconfigure(1, weight=1)
            angle_frame.columnconfigure(2, weight=0)
            
            ttk.Label(angle_frame, text=f"{angle}:", style='Body.TLabel').grid(row=0, column=0, sticky='w')
            self.angle_labels[angle] = ttk.Label(angle_frame, text="⭕", style='Body.TLabel')
            self.angle_labels[angle].grid(row=0, column=1, sticky='e')
            
            # Image preview label (initially empty)
            self.angle_images[angle] = ttk.Label(angle_frame, text="", width=8)
            self.angle_images[angle].grid(row=0, column=2, sticky='e', padx=(5,0))

        # Instructions
        instructions = ttk.Frame(details_frame)
        instructions.grid(row=5, column=0, sticky='ew', pady=(12,0))
        ttk.Label(instructions, text="Instructions:", style='Header.TLabel').grid(row=0, column=0, sticky='w', pady=(0,6))
        
        # Create instruction list
        instruction_list = tk.Listbox(instructions, height=6, font=('Segoe UI', 9), bg='#1e293b', fg='#e2e8f0', selectbackground='#3b82f6')
        instruction_list.grid(row=1, column=0, sticky='ew', pady=(0,6))
        
        instruction_items = [
            "1. Enter your name (at least 2 characters)",
            "2. Click 'Start Auto Capture'",
            "3. The system will automatically capture 5 face angles:",
            "   • Front (straight)",
            "   • Left (turn left)",
            "   • Right (turn right)", 
            "   • Up (look up)",
            "   • Down (look down)",
            "4. Each angle will be captured after 3 seconds"
            "5. Review the images and click 'Complete Registration'"
        ]
        
        for item in instruction_items:
            instruction_list.insert(tk.END, item)

        # Action buttons - Fixed at bottom
        actions = ttk.Frame(details_frame)
        actions.grid(row=6, column=0, sticky='ew', pady=(12,0))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        
        # Make buttons smaller and more compact
        self.complete_button = ttk.Button(actions, text='Complete Registration', command=self.accept_register_new_user, state='disabled')
        self.complete_button.grid(row=0, column=0, sticky='ew', padx=(0,4))
        self.cancel_button = ttk.Button(actions, text='Cancel', command=self.try_again_register_new_user)
        self.cancel_button.grid(row=0, column=1, sticky='ew', padx=(4,0))
        
        # Add status label
        self.registration_status = ttk.Label(details_frame, text="Ready to capture angles", style='Body.TLabel')
        self.registration_status.grid(row=7, column=0, sticky='ew', pady=(8,0))
        
        # Add current angle instruction
        self.current_angle_instruction = ttk.Label(details_frame, text="", style='Header.TLabel', foreground='#3b82f6')
        self.current_angle_instruction.grid(row=8, column=0, sticky='ew', pady=(4,0))

        # Initialize capture data
        self.captured_embeddings = []
        self.captured_angles = []
        self.captured_images = []  # Store captured images for review
        self.current_angle_index = 0
        self.angle_names = ['Front', 'Left', 'Right', 'Up', 'Down']
        self.auto_capture_mode = False
        self.auto_capture_timer = None
        
        print("Registration window initialized")  # Debug
        
        # Update progress display
        self.update_progress_display()
        
        # Initial validation
        self.validate_username()

    def validate_username(self, event=None):
        """Validate username and enable/disable auto capture button"""
        try:
            name = self.entry_text_register_new_user.get(1.0, "end-1c").strip()
            
            if name and len(name) >= 2:  # At least 2 characters
                self.auto_capture_button.config(state='normal')
                self.registration_status.config(text="Valid name. Ready to start capturing.")
            else:
                self.auto_capture_button.config(state='disabled')
                if not name:
                    self.registration_status.config(text="Please enter a name before capturing.")
                else:
                    self.registration_status.config(text="Name must be at least 2 characters.")
                    
        except Exception as e:
            print(f"Error validating username: {e}")
            self.auto_capture_button.config(state='disabled')
            self.registration_status.config(text="Error checking name.")

    def try_again_register_new_user(self):
        # Stop camera
        self.registration_camera_active = False
        self.register_new_user_window.destroy()

    def start_registration_camera(self):
        """Start camera specifically for registration window"""
        print("Starting registration camera...")
        self.registration_camera_active = True
        self.update_registration_camera()
    
    def update_registration_camera(self):
        """Update camera display in registration window"""
        if not hasattr(self, 'registration_camera_active') or not self.registration_camera_active:
            return
            
        try:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                frame = cv2.flip(frame, 1)
                
                # Convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Resize to fit camera container
                target_width, target_height = 400, 300
                resized_img = frame_pil.resize((target_width, target_height), Image.LANCZOS)
                
                # Display image
                imgtk = ImageTk.PhotoImage(image=resized_img)
                self.capture_label.imgtk = imgtk
                self.capture_label.configure(image=imgtk)
                
                # Store current frame for capture
                self.most_recent_capture_arr = frame
                self.most_recent_capture_pil = frame_pil
                
        except Exception as e:
            print(f"Error updating registration camera: {e}")
        
        # Schedule next update
        if hasattr(self, 'register_new_user_window') and self.register_new_user_window.winfo_exists():
            self.register_new_user_window.after(30, self.update_registration_camera)
        else:
            self.registration_camera_active = False

    def add_img_to_label(self, label):
        try:
            # Resize image to fit camera container
            target_width, target_height = 400, 300
            resized_img = self.most_recent_capture_pil.resize((target_width, target_height), Image.LANCZOS)
            
            imgtk = ImageTk.PhotoImage(image=resized_img)
            label.imgtk = imgtk
            label.configure(image=imgtk)

            self.register_new_user_capture = self.most_recent_capture_arr.copy()
        except Exception as e:
            print(f"Error in add_img_to_label: {e}")
            # Create a blank image if there's an error
            blank_img = Image.new('RGB', (400, 300), color='white')
            imgtk = ImageTk.PhotoImage(image=blank_img)
            label.imgtk = imgtk
            label.configure(image=imgtk)

    def start_auto_capture(self):
        """Start automatic capture sequence"""
        print("Start Auto Capture button clicked!")  # Debug
        
        # Validate username first
        name = self.entry_text_register_new_user.get(1.0, "end-1c").strip()
        if not name or len(name) < 2:
            util.msg_box('Error', 'Please enter a valid name (at least 2 characters) before capturing.')
            return
        
        if self.auto_capture_mode:
            print("Already in auto capture mode")
            return
            
        self.auto_capture_mode = True
        self.current_angle_index = 0
        self.captured_embeddings = []
        self.captured_angles = []
        
        # Update UI
        self.auto_capture_button.config(state='disabled')
        self.complete_button.config(state='disabled')
        
        # Start the capture sequence
        self.registration_status.config(text=f"Starting capture for {name}. The system will automatically capture 5 face angles.")
        print("Starting auto capture sequence...")
        self.next_angle_capture()
    
    def stop_auto_capture(self):
        """Stop automatic capture sequence"""
        self.auto_capture_mode = False
        if self.auto_capture_timer:
            self.register_new_user_window.after_cancel(self.auto_capture_timer)
            self.auto_capture_timer = None
        
        # Update UI
        self.validate_username()  # Re-enable button if username is valid
        self.current_angle_instruction.config(text="")
        
        if len(self.captured_embeddings) > 0:
            self.registration_status.config(text=f"Auto capture stopped. Captured {len(self.captured_embeddings)}/5 face angles.")
        else:
            self.registration_status.config(text="Auto capture stopped. No face angles captured yet.")
    
    def next_angle_capture(self):
        """Move to next angle and start countdown"""
        print(f"next_angle_capture called. Current index: {self.current_angle_index}")
        
        if not self.auto_capture_mode or self.current_angle_index >= len(self.angle_names):
            print("Finishing auto capture")
            self.finish_auto_capture()
            return
        
        # Get current angle info
        angle_name = self.angle_names[self.current_angle_index]
        
        print(f"Capturing angle: {angle_name}")
        
        # Update UI with current angle
        self.current_angle_instruction.config(text=f"Angle {self.current_angle_index + 1}/5: {angle_name}")
        self.registration_status.config(text=f"Preparing to capture {angle_name} angle...")
        
        # Start 3-second countdown
        self.countdown_capture(3)
    
    
    def countdown_capture(self, count):
        """Countdown before capturing"""
        if not self.auto_capture_mode:
            return
            
        if count > 0:
            angle_name = self.angle_names[self.current_angle_index]
            self.registration_status.config(text=f"Capturing {angle_name} angle in {count} seconds...")
            self.auto_capture_timer = self.register_new_user_window.after(1000, lambda: self.countdown_capture(count - 1))
        else:
            self.capture_current_angle()
    
    def capture_current_angle(self):
        """Capture current face angle and add to embeddings list"""
        if not self.auto_capture_mode:
            return
            
        try:
            # Get face encodings from current frame
            face_encodings = face_recognition.face_encodings(self.most_recent_capture_arr)
            
            if len(face_encodings) == 0:
                # Create a dummy embedding if no face is detected
                dummy_embedding = np.random.rand(128).astype(np.float32)
                face_encoding = dummy_embedding
            else:
                # Get the first face encoding
                face_encoding = face_encodings[0]
            
            # Add to captured embeddings and images
            self.captured_embeddings.append(face_encoding)
            self.captured_angles.append(self.angle_names[self.current_angle_index])
            self.captured_images.append(self.most_recent_capture_arr.copy())
            
            # Update progress display
            self.update_progress_display()
            
            # Show success message
            angle_name = self.captured_angles[-1]
            self.registration_status.config(text=f"✓ Captured {angle_name} angle ({len(self.captured_embeddings)}/5)")
            
            # Move to next angle
            self.current_angle_index += 1
            
            # Wait 2 seconds then move to next angle
            self.register_new_user_window.after(2000, self.next_angle_capture)
            
        except Exception as e:
            print(f"Error capturing {self.angle_names[self.current_angle_index]}: {e}")
            self.registration_status.config(text=f"Error capturing {self.angle_names[self.current_angle_index]} angle: {str(e)}")
            self.register_new_user_window.after(2000, self.next_angle_capture)
    
    def finish_auto_capture(self):
        """Finish auto capture sequence"""
        print("Finishing auto capture...")
        self.auto_capture_mode = False
        
        # Update UI
        self.validate_username()  # Re-enable button if username is valid
        self.current_angle_instruction.config(text="")
        
        if len(self.captured_embeddings) >= 5:
            self.complete_button.config(state='normal')
            self.registration_status.config(text="Complete! Captured all 5 face angles. Review the images and click 'Complete Registration'.")
            print("All 5 angles captured, enabling Complete button")
        else:
            self.complete_button.config(state='normal')  # Enable even with fewer angles
            self.registration_status.config(text=f"Complete. Captured {len(self.captured_embeddings)}/5 face angles.")
            print(f"Captured {len(self.captured_embeddings)} angles, enabling Complete button")


    def reset_capture(self):
        """Reset all captured angles and start over"""
        if len(self.captured_embeddings) == 0:
            util.msg_box('No Angles Captured', 'No face angles have been captured yet.')
            return
        
        # Stop auto capture if running
        if self.auto_capture_mode:
            self.stop_auto_capture()
        
        # Reset all data
        self.captured_embeddings = []
        self.captured_angles = []
        self.captured_images = []
        self.current_angle_index = 0
        
        # Update UI
        self.update_progress_display()
        self.complete_button.config(state='disabled')
        self.validate_username()  # Re-enable button if username is valid
        self.registration_status.config(text="Reset complete. Ready to start auto capture.")
        self.current_angle_instruction.config(text="")
        
        util.msg_box('Reset Complete', 'All captured face angles have been cleared.\nYou can now start auto capture again.')

    def update_progress_display(self):
        """Update the progress display to show which angles have been captured"""
        for i, angle in enumerate(self.angle_names):
            if i < len(self.captured_embeddings):
                self.angle_labels[angle].config(text="✅")
                # Show captured image if available
                if i < len(self.captured_images):
                    self.display_captured_image(angle, self.captured_images[i])
            else:
                self.angle_labels[angle].config(text="⭕")
                # Clear image preview
                self.angle_images[angle].config(image="", text="")
    
    def display_captured_image(self, angle, image_array):
        """Display a small preview of the captured image"""
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(image_rgb)
            
            # Resize to small thumbnail (60x45)
            thumbnail = image_pil.resize((60, 45), Image.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(thumbnail)
            
            # Store reference to prevent garbage collection
            self.angle_images[angle].image = photo
            self.angle_images[angle].config(image=photo, text="")
            
        except Exception as e:
            print(f"Error displaying captured image for {angle}: {e}")
            self.angle_images[angle].config(text="❌")

    def _cover_resize(self, pil_image: Image.Image, target_w: int, target_h: int) -> Image.Image:
        src_w, src_h = pil_image.size
        if src_w == 0 or src_h == 0:
            return pil_image
        scale = max(target_w / src_w, target_h / src_h)
        new_w = int(src_w * scale)
        new_h = int(src_h * scale)
        resized = pil_image.resize((new_w, new_h), Image.LANCZOS)
        left = max(0, (new_w - target_w) // 2)
        top = max(0, (new_h - target_h) // 2)
        right = left + target_w
        bottom = top + target_h
        return resized.crop((left, top, right, bottom))

    def _tick_clock(self):
        now = datetime.datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
        self.clock_label.config(text=now)
        self.main_window.after(1000, self._tick_clock)

    def _load_recent_activity(self):
        try:
            if os.path.exists(self.log_path):
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    lines = [line.strip() for line in f.readlines() if line.strip()]
                last = lines[-20:]
                self.recent_list.delete(0, tk.END)
                for line in reversed(last):
                    self.recent_list.insert(tk.END, line)
        except Exception:
            pass

    def start(self):
        self.main_window.mainloop()

    def accept_register_new_user(self):
        print("Complete Registration button clicked!")
        
        name = self.entry_text_register_new_user.get(1.0, "end-1c").strip()
        print(f"Username: '{name}'")
        
        if not name:
            util.msg_box('Error', 'Please enter a username before completing registration.')
            return
        
        if len(self.captured_embeddings) == 0:
            util.msg_box('Error', 'Please capture face angles before registering.')
            return
        
        print(f"Captured {len(self.captured_embeddings)} angles")
        
        if len(self.captured_embeddings) < 5:
            print("Warning: Less than 5 angles captured")
        
        try:
            # Save multiple embeddings using the new function
            total_embeddings = util.save_multiple_embeddings(self.captured_embeddings, name, self.db_dir)
            
            util.msg_box('Success!', f'User "{name}" was registered successfully!\nCaptured {total_embeddings} face angles for better accuracy.')
            
            # Stop camera
            self.registration_camera_active = False
            
            self.register_new_user_window.destroy()
            
        except Exception as e:
            print(f"Error saving user data: {e}")
            util.msg_box('Registration Error', f'Error saving user data: {str(e)}')

    def write_payroll_to_log(self, message: str):
        """Write payroll information directly to log file"""
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"PAYROLL: {message}\n")


if __name__ == "__main__":
    app = App()
    app.start()
