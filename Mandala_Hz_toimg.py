import contextlib
import ctypes
from datetime import datetime
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from tkinter import ttk
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, simpledialog

import imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageTk

try:
    import torch
    from fast_neural_style.neural_style.transformer_net import TransformerNet
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None  # optional: only the style scenes need it, see select_renderer

try:
    import winsound
except ImportError:
    winsound = None

PROCEDURAL_SCENE_NAMES = ("Mandala", "Perlin Noise", "Cymatics")
STYLE_SCENES = (
    ("Mosaic", "mosaic.pth", "amber-mosaic.jpg"),
    ("Candy", "candy.pth", "amber-candy.jpg"),
    ("Rain Princess", "rain_princess.pth", "amber-rain-princess.jpg"),
    ("Udnie", "udnie.pth", "amber-udnie.jpg"),
)
SCENE_STYLE_CONFIGS = tuple(
    (style_index, base_engine)
    for base_engine in (0, 1)
    for style_index in range(len(STYLE_SCENES))
)
SCENE_NAMES = PROCEDURAL_SCENE_NAMES + tuple(
    f"{STYLE_SCENES[style_index][0]} ({PROCEDURAL_SCENE_NAMES[base_engine]})"
    for style_index, base_engine in SCENE_STYLE_CONFIGS
)
SCENE_BUTTON_COLUMNS = 4
FAVORITE_PRESET_COUNT = 10
APP_NAME = "FractalS0ul"
EXPORT_DIRECTORY_NAME = APP_NAME  # subfolder of the pictures folder
EXPORT_FILE_PREFIX = "fractals0ul"  # start of every export file name
WINDOWS_PICTURES_FOLDER_ID = "33E28130-4E1E-4676-835A-98395C3BC3BB"  # FOLDERID_Pictures
WINDOWS_UI_FONT_FAMILY = "Segoe UI"
SCENE_TRANSITION_SECONDS = 1.0
# Players for systems without winsound, in order of preference. The path of the
# WAV file is appended to the command.
AUDIO_PLAYER_COMMANDS = (
    ("afplay",),  # part of macOS
    ("paplay",),  # PulseAudio and PipeWire
    ("ffplay", "-nodisp", "-autoexit", "-nostats", "-loglevel", "error"),
)
AUDIO_PLAYER_STOP_TIMEOUT_SECONDS = 1.0
LFO_RATE_HZ = 0.1
EXPORT_FPS = 30  # frame rate of exported videos; the preview aims at it too
EXPORT_PROGRESS_INTERVAL_SECONDS = 0.1  # how often an export updates its dialog
TIME_STEP_PER_FRAME_AND_SPEED = 0.0015  # animation time per export frame and unit of speed
PREVIEW_MIN_DELAY_MS = 1  # shortest wait between preview frames, keeps Tk responsive
LFO_PHASES = {
    "zoom": 0.0,
    "speed": 2.0 * math.pi / 3.0,
    "color": 4.0 * math.pi / 3.0,
    "style": math.pi,
}


class ExportCancelled(Exception):
    """Raised inside an export when the user has cancelled it."""


class ExportProgressDialog:
    """Modal window with the progress of a video export and a Cancel button.

    Exports render on the Tk main thread, so they have to call update() after
    every frame; this also keeps the windows responsive. The dialog grabs all
    input: exports read the sliders and the active scene for every frame, so
    nothing but Cancel may be used until the export has ended.
    """

    def __init__(self, parent, total_frames):
        self.total_frames = total_frames
        self.started_at = time.monotonic()
        self.updated_at = self.started_at
        self.cancelled = False

        self.window = tk.Toplevel(parent)
        self.window.title("Exporting Video")
        self.window.configure(bg="#141414", padx=20, pady=16)
        self.window.resizable(False, False)
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)

        self.status_var = tk.StringVar()
        tk.Label(
            self.window,
            textvariable=self.status_var,
            bg="#141414",
            fg="#eeeeee",
            width=52,
        ).pack()
        self.progress_bar = ttk.Progressbar(
            self.window,
            maximum=total_frames,
            length=400,
        )
        self.progress_bar.pack(pady=12)
        self.cancel_button = tk.Button(
            self.window,
            text="Cancel",
            command=self.cancel,
            bg="#555555",
            fg="white",
            padx=16,
            pady=5,
            relief="flat",
        )
        self.cancel_button.pack()

        self.show_frame_count(0)
        # a window can only grab the input once it is visible
        self.window.wait_visibility()
        self.window.grab_set()
        self.window.focus_set()

    def show_frame_count(self, frames_done):
        """Show the number of rendered frames, elapsed and remaining time."""
        elapsed = time.monotonic() - self.started_at
        text = (
            f"Frame {frames_done} of {self.total_frames}"
            f" - elapsed {format_track_length(elapsed)}"
        )
        if frames_done > 0:
            remaining = (
                elapsed / frames_done * (self.total_frames - frames_done)
            )
            text += f", about {format_track_length(remaining)} left"
        self.status_var.set(text)
        self.progress_bar.configure(value=frames_done)

    def update(self, frames_done):
        """Report the number of rendered frames and process user input.

        Does nothing if the last update was only a moment ago, so fast
        exports are not slowed down. Raises ExportCancelled if the user has
        cancelled the export.
        """
        now = time.monotonic()
        if now - self.updated_at < EXPORT_PROGRESS_INTERVAL_SECONDS:
            return
        self.updated_at = now
        self.show_frame_count(frames_done)
        self.process_events()

    def process_events(self):
        """Process user input; raise ExportCancelled if it was a cancel."""
        self.window.update()
        if self.cancelled:
            raise ExportCancelled

    def cancel(self):
        """Ask the export to stop; it does so at its next update."""
        self.cancelled = True
        self.status_var.set("Cancelling...")
        self.cancel_button.configure(state="disabled")

    def close(self):
        """Close the dialog and give the input back to the other windows."""
        self.window.grab_release()
        self.window.destroy()


def estimate_audio_bpm(audio_samples, sample_rate):
    envelope_rate = 50
    samples_per_envelope_frame = sample_rate // envelope_rate
    frame_count = len(audio_samples) // samples_per_envelope_frame
    if frame_count < envelope_rate * 8:
        return None

    frames = audio_samples[
        :frame_count * samples_per_envelope_frame
    ].reshape(frame_count, samples_per_envelope_frame)
    envelope_parts = []
    for start in range(0, frame_count, 8192):
        frame_batch = frames[start : start + 8192]
        envelope_parts.append(
            np.sqrt(np.mean(frame_batch * frame_batch, axis=1))
        )
    envelope = np.concatenate(envelope_parts)
    onset_strength = np.maximum(
        np.diff(envelope, prepend=envelope[0]),
        0.0,
    )
    onset_strength -= onset_strength.mean()
    if onset_strength.std() < 1e-7:
        return None

    fft_length = 1 << (2 * frame_count - 1).bit_length()
    spectrum = np.fft.rfft(onset_strength, n=fft_length)
    autocorrelation = np.fft.irfft(
        spectrum * np.conjugate(spectrum),
        n=fft_length,
    )[:frame_count]
    minimum_lag = max(1, round(envelope_rate * 60 / 240))
    maximum_lag = min(frame_count - 1, round(envelope_rate * 60 / 40))
    if maximum_lag < minimum_lag:
        return None
    best_lag = minimum_lag + int(
        np.argmax(autocorrelation[minimum_lag : maximum_lag + 1])
    )
    return round(envelope_rate * 60 / best_lag)


def format_track_length(duration_seconds):
    total_seconds = max(0, int(duration_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def find_audio_player_command():
    """Return the command of the first installed audio player, or None.

    Only needed where winsound does not exist (Linux, macOS). The players are
    optional system programs; without one, audio playback is unavailable.
    """
    for command in AUDIO_PLAYER_COMMANDS:
        if shutil.which(command[0]) is not None:
            return command
    return None


AUDIO_PLAYER_COMMAND = (
    find_audio_player_command() if winsound is None else None
)
AUDIO_PLAYBACK_AVAILABLE = (
    winsound is not None or AUDIO_PLAYER_COMMAND is not None
)


def get_xdg_pictures_directory():
    """Return the user's XDG pictures directory, or None if it is unknown.

    On Linux the pictures folder can have a localized name (for example
    ~/Bilder on a German system), so ask xdg-user-dir instead of assuming
    ~/Pictures. Returns None if xdg-user-dir is not installed, fails, or
    reports no pictures folder (it then prints the home directory itself).
    """
    try:
        result = subprocess.run(
            ["xdg-user-dir", "PICTURES"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        # xdg-user-dir is not installed
        return None
    if result.returncode != 0:
        return None

    directory = Path(result.stdout.strip())
    if not directory.is_absolute() or directory == Path.home():
        return None
    return directory


class WindowsGuid(ctypes.Structure):
    """GUID structure as the Windows API expects it."""

    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def get_windows_pictures_directory():
    """Return the user's Windows pictures folder, or None if it is unknown.

    Asks Windows for the "Pictures" known folder instead of assuming
    ~/Pictures, because the folder can be redirected, e.g. to OneDrive or
    another drive. Returns None if Windows reports an error.
    """
    success = 0  # S_OK
    default_flags = 0  # KF_FLAG_DEFAULT
    folder_id = WindowsGuid.from_buffer_copy(
        uuid.UUID(WINDOWS_PICTURES_FOLDER_ID).bytes_le
    )
    path_pointer = ctypes.c_wchar_p()
    result = ctypes.windll.shell32.SHGetKnownFolderPath(
        ctypes.byref(folder_id),
        default_flags,
        None,
        ctypes.byref(path_pointer),
    )
    try:
        if result != success:
            return None
        return Path(path_pointer.value)
    finally:
        # Windows allocates the path string; it must be freed even on error
        ctypes.windll.ole32.CoTaskMemFree(path_pointer)


def get_default_export_directory():
    """Return the default folder for exported pictures and videos.

    Exports go to a "FractalS0ul" folder inside the user's pictures folder,
    not next to this script, so they do not pile up in the repository.
    The folder is not created here; that happens on the first export.
    """
    if sys.platform == "win32":
        pictures_directory = get_windows_pictures_directory()
    elif sys.platform == "darwin":
        pictures_directory = None  # macOS always uses ~/Pictures
    else:
        pictures_directory = get_xdg_pictures_directory()
    if pictures_directory is None:
        pictures_directory = Path.home() / "Pictures"

    return pictures_directory / EXPORT_DIRECTORY_NAME


def get_ui_font_family():
    """Return the font family for all labels and buttons of the GUI.

    Windows uses "Segoe UI". It is usually missing on other platforms, where
    Tk would silently substitute some other font, so use the family of Tk's
    own default font there. Needs an existing Tk root window; raises
    RuntimeError without one.
    """
    if sys.platform == "win32":
        return WINDOWS_UI_FONT_FAMILY
    return tkfont.nametofont("TkDefaultFont").actual("family")


class CUDAPerlinMandalaStudio:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_NAME)
        self.root.configure(bg="#141414")
        self.ui_font_family = get_ui_font_family()

        self.select_renderer()
        self.style_models = (
            self.load_style_models() if torch is not None else ()
        )

        self.preview_w, self.preview_h = 1280, 720
        self.preview_grids = self.create_coordinate_grids(
            self.preview_w, self.preview_h
        )
        self.favorite_presets = [None] * FAVORITE_PRESET_COUNT
        self.favorite_buttons = []
        self.save_favorite_button = None
        self.audio_file_path = None
        self.audio_samples = None
        self.audio_bass_energies = []
        self.audio_treble_energies = []
        self.audio_sample_rate = 44100
        self.audio_duration_seconds = 0.0
        self.audio_playback_path = None
        self.audio_player_process = None  # only used without winsound
        self.audio_playback_started_at = None
        self.audio_playback_bpm = None
        self.audio_playback_interval = 1
        self.audio_preview_bar_index = -1
        self.audio_export_button = None
        self.audio_browse_button = None
        self.play_audio_button = None
        self.stop_audio_button = None
        self.time_step = 0.0
        self.lfo_start_time = time.monotonic()
        self.is_recording = False
        self.export_progress = None  # dialog of the running video export
        self.close_after_export = False
        # monotonic time of the last preview frame; None restarts the preview clock
        self.preview_frame_time = None
        self.active_engine = 0
        self.engine_settings = {}
        self.transition_state = None
        self.setting_engine_controls = False
        self.lfo_enabled = {
            key: tk.BooleanVar(master=root, value=False)
            for key in LFO_PHASES
        }
        self.lfo_buttons = {}
        self.lfo_leds = {}
        self.lfo_depth_sliders = {}
        self.lfo_ranges = {
            "zoom": (20.0, 250.0),
            "speed": (0.0, 500.0),
            "color": (0.0, 100.0),
            "style": (0.0, 100.0),
        }
        self.model_examples_window = None
        self.model_example_photos = []
        self.style_comparison_window = None
        self.style_comparison_photos = []

        self.preview_window = tk.Toplevel(root)
        self.preview_window.title(f"{APP_NAME} – Preview")
        self.preview_window.geometry(f"{self.preview_w}x{self.preview_h}")
        self.preview_fullscreen = False
        self.preview_window.protocol(
            "WM_DELETE_WINDOW",
            self.hide_preview,
        )
        self.canvas = tk.Canvas(
            self.preview_window,
            width=self.preview_w,
            height=self.preview_h,
            bg="#000000",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind(
            "<Double-Button-1>",
            self.toggle_preview_fullscreen,
        )

        controls = tk.Frame(root, bg="#141414")
        controls.pack(fill="x", padx=15, pady=(0, 15))

        scene_row = tk.Frame(controls, bg="#141414")
        scene_row.pack(fill="x", pady=5)
        self.scene_label = tk.Label(
            scene_row,
            text=f"Scene: {SCENE_NAMES[0]}",
            bg="#141414",
            fg="#00ffcc",
            font=(self.ui_font_family, 10, "bold"),
        )
        self.scene_label.pack(anchor="w", padx=6, pady=(0, 3))
        scene_buttons_frame = tk.Frame(scene_row, bg="#141414")
        scene_buttons_frame.pack(fill="x")
        self.scene_buttons = []
        for scene_index, scene_name in enumerate(SCENE_NAMES):
            button = tk.Button(
                scene_buttons_frame,
                text=scene_name,
                command=lambda selected=scene_index: self.request_engine_switch(
                    selected
                ),
                font=(self.ui_font_family, 9, "bold"),
                width=25,
                padx=8,
                pady=4,
                relief="flat",
                cursor="hand2",
            )
            button.grid(
                row=scene_index // SCENE_BUTTON_COLUMNS,
                column=scene_index % SCENE_BUTTON_COLUMNS,
                sticky="ew",
                padx=3,
                pady=2,
            )
            self.scene_buttons.append(button)
        for column in range(SCENE_BUTTON_COLUMNS):
            scene_buttons_frame.grid_columnconfigure(column, weight=1)
        self.update_scene_buttons()

        favorites_frame = tk.Frame(controls, bg="#141414")
        favorites_frame.pack(fill="x", pady=(5, 2))
        favorites_header = tk.Frame(favorites_frame, bg="#141414")
        favorites_header.pack(fill="x")
        tk.Label(
            favorites_header,
            text="Favorite Presets",
            bg="#141414",
            fg="#00ffcc",
            font=(self.ui_font_family, 9, "bold"),
        ).pack(side="left", padx=6)
        self.save_favorite_button = tk.Button(
            favorites_header,
            text="Save Current to Favorite...",
            command=self.save_favorite_preset,
            font=(self.ui_font_family, 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
            cursor="hand2",
        )
        self.save_favorite_button.pack(side="right", padx=6)
        favorite_slots = tk.Frame(favorites_frame, bg="#141414")
        favorite_slots.pack(fill="x")
        for favorite_index in range(FAVORITE_PRESET_COUNT):
            button = tk.Button(
                favorite_slots,
                text=f"Favorite {favorite_index + 1}: Empty",
                command=lambda selected=favorite_index: self.load_favorite_preset(
                    selected
                ),
                font=(self.ui_font_family, 8, "bold"),
                padx=4,
                pady=3,
                relief="flat",
                cursor="hand2",
                state="disabled",
            )
            button.grid(
                row=favorite_index // 5,
                column=favorite_index % 5,
                sticky="ew",
                padx=3,
                pady=2,
            )
            self.favorite_buttons.append(button)
        for column in range(5):
            favorite_slots.grid_columnconfigure(column, weight=1)

        audio_row = tk.Frame(controls, bg="#141414")
        audio_row.pack(fill="x", pady=(5, 2))
        self.audio_browse_button = tk.Button(
            audio_row,
            text="Browse Audio File...",
            command=self.browse_audio_file,
            font=(self.ui_font_family, 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
            cursor="hand2",
        )
        self.audio_browse_button.pack(side="left", padx=6)
        self.audio_status_var = tk.StringVar(
            master=root,
            value="No audio selected",
        )
        tk.Label(
            audio_row,
            textvariable=self.audio_status_var,
            bg="#141414",
            fg="#eeeeee",
            anchor="w",
        ).pack(side="left", expand=True, fill="x", padx=6)
        tk.Label(
            audio_row,
            text="BPM (editable):",
            bg="#141414",
            fg="#eeeeee",
        ).pack(side="left", padx=(6, 2))
        self.audio_bpm_var = tk.StringVar(master=root, value="")
        self.audio_bpm_spinbox = tk.Spinbox(
            audio_row,
            from_=30,
            to=300,
            textvariable=self.audio_bpm_var,
            width=5,
            state="disabled",
        )
        self.audio_bpm_spinbox.pack(side="left", padx=4)
        tk.Label(
            audio_row,
            text="Track length:",
            bg="#141414",
            fg="#eeeeee",
        ).pack(side="left", padx=(6, 2))
        self.audio_duration_var = tk.StringVar(master=root, value="--:--")
        tk.Label(
            audio_row,
            textvariable=self.audio_duration_var,
            bg="#141414",
            fg="#eeeeee",
        ).pack(side="left", padx=4)
        tk.Label(
            audio_row,
            text="Preset interval (bars):",
            bg="#141414",
            fg="#eeeeee",
        ).pack(side="left", padx=(6, 2))
        self.audio_bars_var = tk.StringVar(master=root, value="1")
        self.audio_bars_spinbox = tk.Spinbox(
            audio_row,
            from_=1,
            to=256,
            textvariable=self.audio_bars_var,
            width=4,
            state="disabled",
        )
        self.audio_bars_spinbox.pack(side="left", padx=4)
        self.play_audio_button = tk.Button(
            audio_row,
            text="Play",
            command=self.play_audio,
            font=(self.ui_font_family, 9, "bold"),
            padx=8,
            pady=3,
            relief="flat",
            cursor="hand2",
            state="disabled",
        )
        self.play_audio_button.pack(side="left", padx=3)
        self.stop_audio_button = tk.Button(
            audio_row,
            text="Stop",
            command=self.stop_audio,
            font=(self.ui_font_family, 9, "bold"),
            padx=8,
            pady=3,
            relief="flat",
            cursor="hand2",
            state="disabled",
        )
        self.stop_audio_button.pack(side="left", padx=3)
        self.audio_export_button = tk.Button(
            audio_row,
            text="Save Audio Video",
            command=self.save_audio_video,
            bg="#8b5cf6",
            fg="#ffffff",
            font=(self.ui_font_family, 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
            cursor="hand2",
            state="disabled",
        )
        self.audio_export_button.pack(side="left", padx=6)

        sensitivity_row = tk.Frame(controls, bg="#141414")
        sensitivity_row.pack(fill="x", pady=(2, 5))
        self.audio_sensitivity_slider = tk.Scale(
            sensitivity_row,
            from_=0,
            to=200,
            resolution=5,
            orient="horizontal",
            label="Audio Sensitivity (%)",
            length=320,
            bg="#1e1e1e",
            fg="#eeeeee",
            troughcolor="#333333",
            activebackground="#00ffcc",
            highlightthickness=0,
        )
        self.audio_sensitivity_slider.set(30)
        self.audio_sensitivity_slider.pack(side="left", padx=6)
        tk.Label(
            sensitivity_row,
            text="Sound affects:",
            bg="#141414",
            fg="#eeeeee",
        ).pack(side="left", padx=(12, 4))
        self.audio_influence_enabled = {
            "zoom": tk.BooleanVar(master=root, value=True),
            "frequency": tk.BooleanVar(master=root, value=True),
            "color": tk.BooleanVar(master=root, value=True),
        }
        self.audio_influence_checkboxes = []
        for key, label in (
            ("zoom", "Zoom (bass)"),
            ("frequency", "Detail (treble)"),
            ("color", "Color (treble)"),
        ):
            checkbox = tk.Checkbutton(
                sensitivity_row,
                text=label,
                variable=self.audio_influence_enabled[key],
                bg="#141414",
                fg="#eeeeee",
                activebackground="#141414",
                activeforeground="#00ffcc",
                selectcolor="#1e1e1e",
                highlightthickness=0,
            )
            checkbox.pack(side="left", padx=4)
            self.audio_influence_checkboxes.append(checkbox)

        row1 = tk.Frame(controls, bg="#141414")
        row1.pack(fill="x", pady=5)
        self.petals_slider = self.make_slider(row1, "Symmetry Petals", 3, 36, 9)
        self.freq_slider = self.make_slider(row1, "Detail / Frequency", 5, 60, 6)
        self.fold_slider = self.make_slider(row1, "Kaleidoscope Fold", 0, 12, 1)

        row2 = tk.Frame(controls, bg="#141414")
        row2.pack(fill="x", pady=5)
        self.zoom_slider = self.make_lfo_parameter_control(
            row2, "zoom", "Zoom / Scale", 20, 250, 100
        )
        self.color_slider = self.make_lfo_parameter_control(
            row2, "color", "Color Spectrum", 0, 100, 35
        )
        self.speed_slider = self.make_lfo_parameter_control(
            row2, "speed", "Evolution Speed", 0, 500, 25
        )

        row3 = tk.Frame(controls, bg="#141414")
        row3.pack(fill="x", pady=5)
        self.style_slider = self.make_lfo_parameter_control(
            row3, "style", "Neural Style Amount", 0, 100, 100
        )

        lfo_depth_row = tk.Frame(controls, bg="#141414")
        lfo_depth_row.pack(fill="x", pady=5)
        self.lfo_depth_sliders["zoom"] = self.make_slider(
            lfo_depth_row, "Zoom LFO Depth (%)", 0, 100, 50
        )
        self.lfo_depth_sliders["color"] = self.make_slider(
            lfo_depth_row, "Color LFO Depth (%)", 0, 100, 50
        )
        self.lfo_depth_sliders["speed"] = self.make_slider(
            lfo_depth_row, "Speed LFO Depth (%)", 0, 100, 50
        )
        self.lfo_depth_sliders["style"] = self.make_slider(
            lfo_depth_row, "Style LFO Depth (%)", 0, 100, 50
        )

        export_format_row = tk.Frame(controls, bg="#141414")
        export_format_row.pack(fill="x", pady=(8, 4))
        tk.Label(
            export_format_row,
            text="Export format:",
            bg="#141414",
            fg="#eeeeee",
            font=(self.ui_font_family, 9, "bold"),
        ).pack(side="left", padx=(6, 12))

        self.export_format = "monitor"
        self.export_format_buttons = {}
        # the chosen export folder is kept only while the app is running
        self.default_export_directory = get_default_export_directory()
        self.export_directory = self.default_export_directory
        self.tooltip_window = None
        self.tooltip_after_id = None
        self.tooltip_text = None
        self.tooltip_position = None
        self.make_export_format_option(
            export_format_row, "monitor", "Monitor"
        )
        self.make_export_format_option(
            export_format_row, "phone", "Phone"
        )
        self.make_export_format_option(
            export_format_row, "hdx2", "HDx2"
        )

        export_directory_row = tk.Frame(controls, bg="#141414")
        export_directory_row.pack(fill="x", pady=(4, 4))
        tk.Label(
            export_directory_row,
            text="Export folder:",
            bg="#141414",
            fg="#eeeeee",
            font=(self.ui_font_family, 9, "bold"),
        ).pack(side="left", padx=(6, 12))
        self.export_directory_button = tk.Button(
            export_directory_row,
            text="Change...",
            command=self.choose_export_directory,
            bg="#333333",
            fg="white",
            font=(self.ui_font_family, 9, "bold"),
            padx=12,
            relief="flat",
            cursor="hand2",
        )
        self.export_directory_button.pack(side="left")
        self.export_directory_var = tk.StringVar(
            value=str(self.export_directory)
        )
        tk.Label(
            export_directory_row,
            textvariable=self.export_directory_var,
            bg="#141414",
            fg="#aaaaaa",
            font=(self.ui_font_family, 9),
        ).pack(side="left", padx=12)

        action_bar = tk.Frame(controls, bg="#141414")
        action_bar.pack(fill="x", pady=(12, 0))
        tk.Label(
            action_bar,
            text=f"{self.device_label} | Audio: optional",
            bg="#141414",
            fg="#00ffcc",
            font=(self.ui_font_family, 9, "bold"),
        ).pack(side="left", padx=10)
        tk.Button(
            action_bar,
            text="Show Preview",
            command=self.show_preview,
            font=(self.ui_font_family, 9, "bold"),
            padx=10,
            pady=4,
            relief="flat",
            cursor="hand2",
        ).pack(side="left", padx=6)
        tk.Button(
            action_bar,
            text="Compare Styles on Scene",
            command=self.show_style_comparison,
            state="normal" if torch is not None else "disabled",
            bg="#00a98f",
            fg="#ffffff",
            font=(self.ui_font_family, 9, "bold"),
            padx=12,
            pady=4,
            relief="flat",
            cursor="hand2",
        ).pack(side="right", padx=6)
        tk.Button(
            action_bar,
            text="Style Model Examples",
            command=self.show_model_examples,
            bg="#d3d3d3",
            fg="#202020",
            font=(self.ui_font_family, 9, "bold"),
            padx=12,
            pady=4,
            relief="flat",
            cursor="hand2",
        ).pack(side="right", padx=10)

        export_durations = tk.Frame(controls, bg="#141414")
        export_durations.pack(fill="x", pady=(6, 12))
        self.export_buttons = []
        self.take_picture_button = tk.Button(
            export_durations,
            text="Take Picture (.png)",
            command=self.take_picture,
            bg="#3399ff",
            fg="white",
            font=(self.ui_font_family, 10, "bold"),
            padx=20,
            pady=6,
            relief="flat",
            cursor="hand2",
        )
        self.take_picture_button.pack(side="left", padx=10)
        for duration in (5, 30, 59):
            button = tk.Button(
                export_durations,
                text=f"Save {duration}s Segment",
                command=lambda seconds=duration: self.record_mp4(seconds),
                bg="#ff3366",
                fg="white",
                font=(self.ui_font_family, 10, "bold"),
                padx=20,
                pady=6,
                relief="flat",
                cursor="hand2",
            )
            button.pack(side="right", padx=10)
            self.export_buttons.append(button)

        initial_settings = self.capture_engine_settings()
        self.engine_settings = {
            engine: {
                "parameters": dict(initial_settings["parameters"]),
                "lfo_enabled": dict(initial_settings["lfo_enabled"]),
                "lfo_depths": dict(initial_settings["lfo_depths"]),
            }
            for engine in range(len(SCENE_NAMES))
        }
        self.favorite_presets = self.load_favorite_presets()
        self.update_favorite_buttons()
        self.root.protocol("WM_DELETE_WINDOW", self.close_application)
        self.update_loop()

    def select_renderer(self):
        """Choose what renders the procedural scenes: CUDA, OpenGL or the CPU.

        Sets `device` (PyTorch device, None without PyTorch), `opengl_renderer`
        (None if PyTorch renders the procedural scenes) and `device_label`.
        The style models always run on `device`.
        Raises RuntimeError if neither OpenGL nor PyTorch is usable.
        """
        self.device = None
        self.opengl_renderer = None
        if torch is not None:
            torch.set_grad_enabled(False)  # the app never trains a model
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                self.device_label = (
                    f"GPU Active: {torch.cuda.get_device_name(0)}"
                )
                return
            self.device = torch.device("cpu")

        try:
            # imported here because moderngl is not needed with CUDA
            from opengl_renderer import OpenGLRenderer

            self.opengl_renderer = OpenGLRenderer()
        except Exception as error:  # moderngl raises plain Exception
            if torch is None:
                raise RuntimeError(
                    "FractalS0ul needs OpenGL 3.3 or PyTorch to render, "
                    f"but PyTorch is not installed and OpenGL failed: {error}"
                ) from error
            print(f"OpenGL is not available: {error}", file=sys.stderr)
            self.device_label = "CPU (no CUDA GPU or OpenGL 3.3 found)"
            return
        self.device_label = f"OpenGL: {self.opengl_renderer.device_name}"

    def is_scene_available(self, scene):
        """Return whether a scene can be rendered; style scenes need PyTorch."""
        return scene < len(PROCEDURAL_SCENE_NAMES) or torch is not None

    def release_gpu_cache(self):
        """Give PyTorch's cached GPU memory back; does nothing without CUDA."""
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load_style_models(self):
        model_dir = (
            Path(__file__).resolve().parent
            / "fast_neural_style"
            / "saved_models"
        )
        models = []
        for scene_name, model_filename, _ in STYLE_SCENES:
            model_path = model_dir / model_filename
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Missing {scene_name} style model: {model_path}"
                )
            model = TransformerNet().to(self.device)
            state_dict = torch.load(
                model_path,
                map_location=self.device,
                weights_only=True,
            )
            for key in list(state_dict):
                if re.search(r"in\d+\.running_(mean|var)$", key):
                    del state_dict[key]
            model.load_state_dict(state_dict)
            model.eval()
            models.append(model)
        return tuple(models)

    def show_model_examples(self):
        if (
            self.model_examples_window is not None
            and self.model_examples_window.winfo_exists()
        ):
            self.model_examples_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title(f"{APP_NAME} – Model Examples")
        window.configure(bg="#141414")
        window.protocol("WM_DELETE_WINDOW", self.close_model_examples)
        self.model_examples_window = window
        self.model_example_photos = []

        tk.Label(
            window,
            text="Pre-rendered examples: the same amber photo transformed by each scene model",
            bg="#141414",
            fg="#eeeeee",
            font=(self.ui_font_family, 10, "bold"),
            wraplength=850,
        ).pack(padx=12, pady=12)

        examples = tk.Frame(window, bg="#141414")
        examples.pack(expand=True, fill="both", padx=12, pady=(0, 12))
        example_dir = (
            Path(__file__).resolve().parent
            / "fast_neural_style"
            / "images"
            / "output-images"
        )
        for index, (scene_name, _, example_filename) in enumerate(
            STYLE_SCENES
        ):
            row, column = divmod(index, 2)
            tile = tk.Frame(examples, bg="#1e1e1e")
            tile.grid(row=row, column=column, sticky="nsew", padx=8, pady=8)
            example_path = example_dir / example_filename
            with Image.open(example_path) as image:
                image.thumbnail((390, 350))
                photo = ImageTk.PhotoImage(image.copy())
            self.model_example_photos.append(photo)
            tk.Label(
                tile,
                image=photo,
                bg="#1e1e1e",
            ).pack(padx=8, pady=(8, 4))
            tk.Label(
                tile,
                text=f"{scene_name} model",
                bg="#1e1e1e",
                fg="#00ffcc",
                font=(self.ui_font_family, 10, "bold"),
            ).pack(pady=(0, 8))
        for index in range(2):
            examples.grid_columnconfigure(index, weight=1)
            examples.grid_rowconfigure(index, weight=1)

    def close_model_examples(self):
        if self.model_examples_window is not None:
            self.model_examples_window.destroy()
            self.model_examples_window = None
            self.model_example_photos = []

    def show_style_comparison(self):
        if (
            self.style_comparison_window is not None
            and self.style_comparison_window.winfo_exists()
        ):
            self.style_comparison_window.destroy()

        window = tk.Toplevel(self.root)
        window.title(f"{APP_NAME} – Style Comparison")
        window.configure(bg="#141414")
        window.geometry("1240x660")
        window.protocol("WM_DELETE_WINDOW", self.close_style_comparison)
        self.style_comparison_window = window
        self.style_comparison_photos = []

        status = tk.Label(
            window,
            text="Rendering current scene through each style model...",
            bg="#141414",
            fg="#eeeeee",
            font=(self.ui_font_family, 10, "bold"),
        )
        status.pack(padx=12, pady=12)
        window.update_idletasks()

        active_engine = self.active_engine
        if active_engine >= len(PROCEDURAL_SCENE_NAMES):
            _, base_engine = SCENE_STYLE_CONFIGS[
                active_engine - len(PROCEDURAL_SCENE_NAMES)
            ]
        else:
            base_engine = active_engine
        lfo_time = time.monotonic() - self.lfo_start_time
        parameters = self.get_active_engine_parameters(lfo_time)
        grids = self.create_coordinate_grids(512, 288)
        content = self.render_engine_tensor(
            base_engine, grids, self.time_step, parameters
        )

        comparisons = [
            (PROCEDURAL_SCENE_NAMES[base_engine], content),
        ]
        comparisons.extend(
            (
                scene_name,
                self.apply_style_model(content, style_index),
            )
            for style_index, (scene_name, _, _) in enumerate(STYLE_SCENES)
        )
        del grids
        self.release_gpu_cache()

        status.configure(
            text="Same input; each pretrained model rendered at full style strength"
        )
        gallery = tk.Frame(window, bg="#141414")
        gallery.pack(expand=True, fill="both", padx=10, pady=(0, 10))
        for index, (scene_name, frame) in enumerate(comparisons):
            row, column = divmod(index, 3)
            tile = tk.Frame(gallery, bg="#1e1e1e")
            tile.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
            pixels = (frame.clamp(0.0, 1.0) * 255).byte().cpu().numpy()
            image = Image.fromarray(pixels)
            image.thumbnail((360, 205))
            photo = ImageTk.PhotoImage(image)
            self.style_comparison_photos.append(photo)
            tk.Label(tile, image=photo, bg="#1e1e1e").pack(
                padx=6, pady=(6, 3)
            )
            tk.Label(
                tile,
                text=scene_name,
                bg="#1e1e1e",
                fg="#00ffcc",
                font=(self.ui_font_family, 9, "bold"),
            ).pack(pady=(0, 6))
        for column in range(3):
            gallery.grid_columnconfigure(column, weight=1)
        for row in range(2):
            gallery.grid_rowconfigure(row, weight=1)

    def close_style_comparison(self):
        if self.style_comparison_window is not None:
            self.style_comparison_window.destroy()
            self.style_comparison_window = None
            self.style_comparison_photos = []

    def make_export_format_option(self, parent, format_name, label):
        option = tk.Frame(parent, bg="#141414")
        option.pack(side="left", padx=6)

        icon = tk.Canvas(
            option,
            width=38,
            height=30,
            bg="#141414",
            highlightthickness=0,
        )
        icon.pack(side="left", padx=(4, 2))
        if format_name == "monitor":
            icon.create_rectangle(3, 2, 34, 21, outline="#00ffcc", width=2)
            icon.create_line(18, 21, 18, 26, fill="#00ffcc", width=2)
            icon.create_line(11, 27, 25, 27, fill="#00ffcc", width=2)
        elif format_name == "phone":
            icon.create_rectangle(10, 1, 28, 28, outline="#00ffcc", width=2)
            icon.create_line(15, 4, 23, 4, fill="#00ffcc", width=1)
            icon.create_oval(17, 23, 21, 27, outline="#00ffcc", width=1)
        else:
            icon.create_rectangle(2, 2, 36, 23, outline="#00ffcc", width=2)
            icon.create_line(18, 23, 18, 27, fill="#00ffcc", width=2)
            icon.create_line(11, 28, 25, 28, fill="#00ffcc", width=2)

        button = tk.Button(
            option,
            text=label,
            command=lambda selected=format_name: self.select_export_format(
                selected
            ),
            font=(self.ui_font_family, 9, "bold"),
            padx=10,
            pady=5,
            relief="flat",
            cursor="hand2",
        )
        button.pack(side="left")
        self.export_format_buttons[format_name] = button
        tooltip = {
            "monitor": "Export for Monitor (1920 x 1080)",
            "phone": "Export for Phone (1080 x 1920)",
            "hdx2": "Export at 4K UHD (3840 x 2160)",
        }[format_name]
        for widget in (option, icon, button):
            widget.bind(
                "<Enter>",
                lambda event, text=tooltip: self.schedule_tooltip(event, text),
            )
            widget.bind("<Leave>", self.schedule_hide_tooltip)
        for widget in (option, icon):
            widget.bind(
                "<Button-1>",
                lambda _event, selected=format_name: self.select_export_format(
                    selected
                ),
            )
        self.update_export_format_buttons()

    def select_export_format(self, format_name):
        self.export_format = format_name
        self.update_export_format_buttons()

    def update_export_format_buttons(self):
        for format_name, button in self.export_format_buttons.items():
            selected = format_name == self.export_format
            button.configure(
                bg="#00a98f" if selected else "#d3d3d3",
                fg="#ffffff" if selected else "#202020",
                activebackground="#00c4a6" if selected else "#eeeeee",
            )

    def schedule_tooltip(self, event, text):
        self.tooltip_text = text
        self.tooltip_position = (event.x_root + 12, event.y_root + 16)
        if self.tooltip_after_id is not None:
            self.root.after_cancel(self.tooltip_after_id)
        self.tooltip_after_id = self.root.after(
            350, self.show_tooltip
        )

    def show_tooltip(self):
        self.tooltip_after_id = None
        if self.tooltip_window is not None:
            self.tooltip_window.destroy()
        if self.tooltip_text is None or self.tooltip_position is None:
            return
        self.tooltip_window = tk.Toplevel(self.root)
        self.tooltip_window.wm_overrideredirect(True)
        x, y = self.tooltip_position
        self.tooltip_window.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self.tooltip_window,
            text=self.tooltip_text,
            bg="#fff8d6",
            fg="#202020",
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=3,
        ).pack()

    def schedule_hide_tooltip(self, _event=None):
        self.tooltip_text = None
        self.tooltip_position = None
        if self.tooltip_after_id is not None:
            self.root.after_cancel(self.tooltip_after_id)
            self.tooltip_after_id = None
        if self.tooltip_window is not None:
            self.tooltip_window.destroy()
            self.tooltip_window = None

    def make_slider(self, parent, label, min_val, max_val, default_val):
        slider = tk.Scale(
            parent,
            from_=min_val,
            to=max_val,
            resolution=1,
            orient="horizontal",
            label=label,
            length=240,
            bg="#1e1e1e",
            fg="#eeeeee",
            troughcolor="#333333",
            activebackground="#00ffcc",
            highlightthickness=0,
        )
        slider.set(default_val)
        slider.pack(side="left", expand=True, fill="x", padx=6)
        return slider

    def make_lfo_parameter_control(
        self, parent, key, label, min_val, max_val, default_val
    ):
        group = tk.Frame(parent, bg="#141414")
        group.pack(side="left", expand=True, fill="x", padx=6)
        slider = tk.Scale(
            group,
            from_=min_val,
            to=max_val,
            resolution=1,
            orient="horizontal",
            label=label,
            length=240,
            bg="#1e1e1e",
            fg="#eeeeee",
            troughcolor="#333333",
            activebackground="#00ffcc",
            highlightthickness=0,
        )
        slider.set(default_val)
        slider.pack(fill="x")

        lfo_row = tk.Frame(group, bg="#141414")
        lfo_row.pack(fill="x")
        button = tk.Button(
            lfo_row,
            text="LFO",
            command=lambda control=key: self.toggle_lfo(control),
            relief="flat",
            padx=12,
            pady=3,
        )
        button.pack(side="left", padx=(4, 6))
        led = tk.Canvas(
            lfo_row,
            width=18,
            height=18,
            bg="#141414",
            highlightthickness=0,
        )
        led.pack(side="left")
        led.create_oval(
            3,
            3,
            15,
            15,
            fill="#f3f3f3",
            outline="#888888",
            tags="indicator",
        )
        self.lfo_buttons[key] = button
        self.lfo_leds[key] = led
        self.update_lfo_indicator(key)
        return slider

    def toggle_lfo(self, key):
        self.lfo_enabled[key].set(not self.lfo_enabled[key].get())
        self.update_lfo_indicator(key)

    def update_lfo_indicator(self, key):
        enabled = self.lfo_enabled[key].get()
        self.lfo_buttons[key].configure(
            text="LFO ON" if enabled else "LFO OFF",
            bg="#ffbf00" if enabled else "#d3d3d3",
            fg="#202020",
            activebackground="#ffd633" if enabled else "#eeeeee",
        )
        self.lfo_leds[key].itemconfigure(
            "indicator",
            fill="#ff2020" if enabled else "#f3f3f3",
            outline="#a00000" if enabled else "#888888",
        )

    def capture_engine_settings(self):
        return {
            "parameters": {
                "petals": float(self.petals_slider.get()),
                "frequency": float(self.freq_slider.get()),
                "folds": float(self.fold_slider.get()),
                "zoom": float(self.zoom_slider.get()),
                "color": float(self.color_slider.get()),
                "speed": float(self.speed_slider.get()),
                "style": float(self.style_slider.get()),
            },
            "lfo_enabled": {
                key: bool(self.lfo_enabled[key].get())
                for key in LFO_PHASES
            },
            "lfo_depths": {
                key: float(self.lfo_depth_sliders[key].get())
                for key in LFO_PHASES
            },
        }

    def save_active_engine_settings(self):
        self.engine_settings[self.active_engine] = self.capture_engine_settings()

    def copy_engine_settings(self, settings):
        return {
            "parameters": dict(settings["parameters"]),
            "lfo_enabled": dict(settings["lfo_enabled"]),
            "lfo_depths": dict(settings["lfo_depths"]),
        }

    def get_favorite_presets_path(self):
        return Path.home() / ".mandala_hz_toimg" / "favorite_presets.json"

    def validate_favorite_settings(self, settings):
        parameter_keys = {
            "petals",
            "frequency",
            "folds",
            "zoom",
            "color",
            "speed",
            "style",
        }
        lfo_keys = set(LFO_PHASES)
        if not isinstance(settings, dict) or set(settings) != {
            "parameters",
            "lfo_enabled",
            "lfo_depths",
        }:
            raise ValueError("A favorite has an invalid settings structure.")

        parameters = settings["parameters"]
        lfo_enabled = settings["lfo_enabled"]
        lfo_depths = settings["lfo_depths"]
        if not isinstance(parameters, dict) or set(parameters) != parameter_keys:
            raise ValueError("A favorite has invalid scene parameters.")
        if not isinstance(lfo_enabled, dict) or set(lfo_enabled) != lfo_keys:
            raise ValueError("A favorite has invalid LFO toggles.")
        if not isinstance(lfo_depths, dict) or set(lfo_depths) != lfo_keys:
            raise ValueError("A favorite has invalid LFO depths.")

        for value in parameters.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("A favorite has a non-numeric parameter.")
        for value in lfo_enabled.values():
            if not isinstance(value, bool):
                raise ValueError("A favorite has an invalid LFO toggle.")
        for value in lfo_depths.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("A favorite has an invalid LFO depth.")

        return {
            "parameters": {
                key: float(value) for key, value in parameters.items()
            },
            "lfo_enabled": dict(lfo_enabled),
            "lfo_depths": {
                key: float(value) for key, value in lfo_depths.items()
            },
        }

    def load_favorite_presets(self):
        path = self.get_favorite_presets_path()
        if not path.exists():
            return [None] * FAVORITE_PRESET_COUNT
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or len(data) != FAVORITE_PRESET_COUNT:
                raise ValueError(
                    f"Expected exactly {FAVORITE_PRESET_COUNT} favorite slots."
                )
            presets = []
            for preset in data:
                if preset is None:
                    presets.append(None)
                    continue
                if (
                    not isinstance(preset, dict)
                    or set(preset) != {"scene", "settings"}
                    or type(preset["scene"]) is not int
                    or not 0 <= preset["scene"] < len(SCENE_NAMES)
                ):
                    raise ValueError("A favorite has an invalid scene.")
                presets.append(
                    {
                        "scene": preset["scene"],
                        "settings": self.validate_favorite_settings(
                            preset["settings"]
                        ),
                    }
                )
            return presets
        except (OSError, UnicodeError, ValueError) as error:
            messagebox.showerror(
                "Favorite Presets Load Failed",
                f"Could not load favorites from:\n{path}\n\n{error}",
                parent=self.root,
            )
            return [None] * FAVORITE_PRESET_COUNT

    def save_favorite_preset(self):
        if self.transition_state is not None:
            return
        favorite_number = simpledialog.askinteger(
            "Save Favorite Preset",
            f"Save the current scene and controls to a favorite slot (1-{FAVORITE_PRESET_COUNT}):",
            parent=self.root,
            minvalue=1,
            maxvalue=FAVORITE_PRESET_COUNT,
        )
        if favorite_number is None:
            return

        self.save_active_engine_settings()
        presets = list(self.favorite_presets)
        presets[favorite_number - 1] = {
            "scene": self.active_engine,
            "settings": self.capture_engine_settings(),
        }
        path = self.get_favorite_presets_path()
        temporary_path = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(presets, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError as error:
            messagebox.showerror(
                "Favorite Preset Save Failed",
                f"Could not save favorites to:\n{path}\n\n{error}",
                parent=self.root,
            )
            return

        self.favorite_presets = presets
        self.update_favorite_buttons()

    def load_favorite_preset(
        self,
        favorite_index,
        transition_seconds=None,
        transition_start_time=None,
    ):
        if self.transition_state is not None:
            return
        preset = self.favorite_presets[favorite_index]
        if preset is None:
            return

        scene = preset["scene"]
        self.save_active_engine_settings()
        self.engine_settings[scene] = self.copy_engine_settings(
            preset["settings"]
        )
        if scene == self.active_engine:
            self.load_engine_settings(scene)
            return
        self.request_engine_switch(
            scene,
            transition_seconds,
            transition_start_time,
        )

    def update_favorite_buttons(self):
        transitioning = self.transition_state is not None
        for favorite_index, button in enumerate(self.favorite_buttons):
            preset = self.favorite_presets[favorite_index]
            if preset is None:
                label = f"Favorite {favorite_index + 1}: Empty"
            else:
                label = (
                    f"Favorite {favorite_index + 1}: "
                    f"{SCENE_NAMES[preset['scene']]}"
                )
            button.configure(
                text=label,
                state=(
                    "normal"
                    if preset is not None
                    and self.is_scene_available(preset["scene"])
                    and not transitioning
                    else "disabled"
                ),
            )
        if self.save_favorite_button is not None:
            self.save_favorite_button.configure(
                state="disabled" if transitioning else "normal"
            )

    def load_engine_settings(self, engine):
        settings = self.engine_settings[engine]
        parameters = settings["parameters"]
        self.setting_engine_controls = True
        try:
            self.petals_slider.set(round(parameters["petals"]))
            self.freq_slider.set(round(parameters["frequency"]))
            self.fold_slider.set(round(parameters["folds"]))
            self.zoom_slider.set(round(parameters["zoom"]))
            self.color_slider.set(round(parameters["color"]))
            self.speed_slider.set(round(parameters["speed"]))
            self.style_slider.set(round(parameters["style"]))
            for key in LFO_PHASES:
                self.lfo_enabled[key].set(settings["lfo_enabled"][key])
                self.lfo_depth_sliders[key].set(
                    round(settings["lfo_depths"][key])
                )
                self.update_lfo_indicator(key)
        finally:
            self.setting_engine_controls = False

    def request_engine_switch(
        self,
        target_engine,
        transition_seconds=None,
        transition_start_time=None,
    ):
        target_engine = int(target_engine)
        if self.setting_engine_controls:
            return
        if target_engine == self.active_engine or self.transition_state is not None:
            return
        if transition_seconds is None:
            transition_seconds = SCENE_TRANSITION_SECONDS
        if not math.isfinite(transition_seconds) or transition_seconds <= 0.0:
            raise ValueError("Scene transition duration must be positive.")

        lfo_time = (
            time.monotonic() - self.lfo_start_time
            if transition_start_time is None
            else transition_start_time
        )
        self.save_active_engine_settings()
        source_engine = self.active_engine
        source_parameters = self.get_engine_parameters(source_engine, lfo_time)
        self.transition_state = {
            "source": source_engine,
            "target": target_engine,
            "start_time": lfo_time,
            "duration": transition_seconds,
            "start_parameters": source_parameters,
            "dissolve_order": np.random.default_rng().random(
                (self.preview_h, self.preview_w), dtype=np.float32
            ),
            "dissolve_masks": {},
        }
        self.active_engine = target_engine
        self.load_engine_settings(target_engine)
        self.update_scene_buttons()

    def update_scene_buttons(self):
        transitioning = self.transition_state is not None
        self.scene_label.configure(
            text=(
                f"Transitioning to {SCENE_NAMES[self.active_engine]}..."
                if transitioning
                else f"Scene: {SCENE_NAMES[self.active_engine]}"
            )
        )
        for scene_index, button in enumerate(self.scene_buttons):
            selected = scene_index == self.active_engine
            button.configure(
                state=(
                    "normal"
                    if self.is_scene_available(scene_index)
                    and not transitioning
                    else "disabled"
                ),
                bg="#00a98f" if selected else "#d3d3d3",
                fg="#ffffff" if selected else "#202020",
                activebackground="#00c4a6" if selected else "#eeeeee",
            )
        self.update_favorite_buttons()

    def get_engine_parameters(self, engine, lfo_time):
        settings = self.engine_settings[engine]
        parameters = dict(settings["parameters"])
        for key in LFO_PHASES:
            if not settings["lfo_enabled"][key]:
                continue
            depth = settings["lfo_depths"][key] / 100.0
            if depth <= 0.0:
                continue
            low, high = self.lfo_ranges[key]
            phase = 2.0 * math.pi * LFO_RATE_HZ * lfo_time + LFO_PHASES[key]
            wave = (math.sin(phase) + 1.0) * 0.5
            lfo_value = low + wave * (high - low)
            parameters[key] = (
                parameters[key] * (1.0 - depth) + lfo_value * depth
            )
        return parameters

    def finish_transition(self):
        self.transition_state = None
        self.update_scene_buttons()

    def create_coordinate_grids(self, width, height):
        """Return what render_engine_tensor needs to render at this size.

        For PyTorch these are the x, y, radius and angle of every pixel. The
        shaders compute them on their own, so with OpenGL it is only the size.
        """
        if self.opengl_renderer is not None:
            return width, height
        aspect = width / height
        y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=self.device),
            torch.linspace(-aspect, aspect, width, device=self.device),
            indexing="ij",
        )
        r_grid = torch.sqrt(x_grid**2 + y_grid**2)
        theta_grid = torch.atan2(y_grid, x_grid)
        return x_grid, y_grid, r_grid, theta_grid

    def perlin_noise(self, x, y, offset_x, offset_y):
        x = x + offset_x
        y = y + offset_y
        x0 = torch.floor(x)
        y0 = torch.floor(y)
        x1 = x0 + 1.0
        y1 = y0 + 1.0
        dx = x - x0
        dy = y - y0

        def gradient_dot(grid_x, grid_y, delta_x, delta_y):
            angle = torch.remainder(
                torch.sin(grid_x * 127.1 + grid_y * 311.7) * 43758.5453,
                1.0,
            ) * (2.0 * math.pi)
            return torch.cos(angle) * delta_x + torch.sin(angle) * delta_y

        n00 = gradient_dot(x0, y0, dx, dy)
        n10 = gradient_dot(x1, y0, dx - 1.0, dy)
        n01 = gradient_dot(x0, y1, dx, dy - 1.0)
        n11 = gradient_dot(x1, y1, dx - 1.0, dy - 1.0)

        fade_x = dx * dx * dx * (dx * (dx * 6.0 - 15.0) + 10.0)
        fade_y = dy * dy * dy * (dy * (dy * 6.0 - 15.0) + 10.0)
        lower = n00 + fade_x * (n10 - n00)
        upper = n01 + fade_x * (n11 - n01)
        return lower + fade_y * (upper - lower)

    def render_cuda_frame(
        self,
        grids,
        t,
        lfo_time=None,
        audio_reactivity=None,
    ):
        if lfo_time is None:
            lfo_time = time.monotonic() - self.lfo_start_time
        if not self.setting_engine_controls:
            self.save_active_engine_settings()

        transition = self.transition_state
        if transition is None:
            parameters = self.get_engine_parameters(self.active_engine, lfo_time)
            parameters = self.apply_audio_reactivity(
                parameters,
                audio_reactivity,
            )
            frame = self.render_engine_pixels(
                self.active_engine, grids, t, parameters
            )
        else:
            progress = (
                lfo_time - transition["start_time"]
            ) / transition["duration"]
            progress = max(progress, 0.0)
            if progress >= 1.0:
                self.finish_transition()
                parameters = self.get_engine_parameters(
                    self.active_engine, lfo_time
                )
                parameters = self.apply_audio_reactivity(
                    parameters,
                    audio_reactivity,
                )
                frame = self.render_engine_pixels(
                    self.active_engine, grids, t, parameters
                )
            else:
                source_engine = transition["source"]
                target_engine = transition["target"]
                source_parameters = self.get_engine_parameters(
                    source_engine, lfo_time
                )
                target_parameters = self.get_interpolated_engine_parameters(
                    lfo_time, progress
                )
                source_parameters = self.apply_audio_reactivity(
                    source_parameters,
                    audio_reactivity,
                )
                target_parameters = self.apply_audio_reactivity(
                    target_parameters,
                    audio_reactivity,
                )
                source_frame = self.render_engine_pixels(
                    source_engine, grids, t, source_parameters
                )
                target_frame = self.render_engine_pixels(
                    target_engine, grids, t, target_parameters
                )
                dissolve_order = self.get_dissolve_order(
                    transition, *source_frame.shape[:2]
                )
                frame = np.where(
                    dissolve_order[..., None] < progress,
                    target_frame,
                    source_frame,
                )

        return frame

    def get_dissolve_order(self, transition, height, width):
        """Return the progress at which each pixel switches to the new scene.

        Scales the transition's random values to the frame size (nearest
        neighbour) and caches the result for its other frames.
        """
        masks = transition["dissolve_masks"]
        if (height, width) not in masks:
            order = transition["dissolve_order"]
            rows = np.arange(height) * order.shape[0] // height
            columns = np.arange(width) * order.shape[1] // width
            masks[height, width] = order[rows[:, None], columns]
        return masks[height, width]

    def apply_audio_reactivity(self, parameters, audio_reactivity):
        if audio_reactivity is None:
            return parameters
        bass, treble = audio_reactivity
        sensitivity = self.audio_sensitivity_slider.get() / 100.0
        parameters = dict(parameters)
        if self.audio_influence_enabled["zoom"].get():
            parameters["zoom"] *= 1.0 + bass * 0.18 * sensitivity
        if self.audio_influence_enabled["frequency"].get():
            parameters["frequency"] += treble * 8.0 * sensitivity
        if self.audio_influence_enabled["color"].get():
            parameters["color"] += treble * 6.0 * sensitivity
        return parameters

    def show_preview(self):
        self.preview_window.deiconify()
        self.preview_window.lift()

    def hide_preview(self):
        if self.preview_fullscreen:
            self.preview_window.attributes("-fullscreen", False)
            self.preview_fullscreen = False
        self.preview_window.withdraw()

    def toggle_preview_fullscreen(self, _event=None):
        self.preview_fullscreen = not self.preview_fullscreen
        self.preview_window.attributes(
            "-fullscreen",
            self.preview_fullscreen,
        )
        return "break" if _event is not None else None

    def get_audio_favorite_slots(self):
        return [
            index
            for index, preset in enumerate(self.favorite_presets)
            if preset is not None and self.is_scene_available(preset["scene"])
        ]

    def start_audio_player(self):
        """Start playing the converted WAV file in the background.

        Uses winsound on Windows and an external player elsewhere. Raises
        RuntimeError or OSError if the playback cannot be started.
        """
        if winsound is not None:
            winsound.PlaySound(
                str(self.audio_playback_path),
                winsound.SND_FILENAME | winsound.SND_ASYNC,
            )
            return
        self.audio_player_process = subprocess.Popen(
            [*AUDIO_PLAYER_COMMAND, str(self.audio_playback_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            # Ctrl+C and a closed terminal must not reach the player: the app
            # stops it itself and would report its end as an error
            start_new_session=True,
        )

    def stop_audio_player(self):
        """Stop the playback; does nothing if nothing is playing.

        Raises RuntimeError if winsound cannot stop the sound.
        """
        if winsound is not None:
            winsound.PlaySound(None, 0)
            return
        if self.audio_player_process is None:
            return
        process = self.audio_player_process
        self.audio_player_process = None
        process.terminate()
        try:
            # communicate() also reaps the process and closes its pipe
            process.communicate(timeout=AUDIO_PLAYER_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()

    def get_audio_player_error(self):
        """Return why the external player failed, or None if it did not.

        A player can start and give up right away, for example when there is
        no sound server. Always returns None with winsound.
        """
        process = self.audio_player_process
        if process is None or process.poll() in (None, 0):
            return None
        details = process.stderr.read().decode(
            "utf-8",
            errors="replace",
        ).strip()
        return (
            details[-1500:]
            or f"{AUDIO_PLAYER_COMMAND[0]} exited with code "
            f"{process.returncode}."
        )

    def play_audio(self):
        if self.audio_playback_path is None or not AUDIO_PLAYBACK_AVAILABLE:
            messagebox.showerror(
                "Audio Playback Unavailable",
                "Audio playback is not available on this system.",
                parent=self.root,
            )
            return
        try:
            bpm = int(self.audio_bpm_var.get())
            interval = int(self.audio_bars_var.get())
            if not 30 <= bpm <= 300:
                raise ValueError("BPM must be between 30 and 300.")
            if not 1 <= interval <= 256:
                raise ValueError("Preset interval must be between 1 and 256 bars.")
        except ValueError as error:
            messagebox.showerror(
                "Audio Playback Failed",
                str(error),
                parent=self.root,
            )
            return

        self.stop_audio()
        try:
            self.start_audio_player()
        except (OSError, RuntimeError) as error:
            messagebox.showerror(
                "Audio Playback Failed",
                str(error),
                parent=self.root,
            )
            return

        self.audio_playback_bpm = bpm
        self.audio_playback_interval = interval
        self.audio_playback_started_at = time.monotonic()
        self.audio_preview_bar_index = -1
        self.play_audio_button.configure(state="disabled")
        self.stop_audio_button.configure(state="normal")
        self.audio_bpm_spinbox.configure(state="disabled")
        self.audio_bars_spinbox.configure(state="disabled")
        self.audio_status_var.set(
            f"Playing {self.audio_file_path.name}"
        )

    def stop_audio(self):
        try:
            self.stop_audio_player()
        except RuntimeError as error:
            messagebox.showerror(
                "Audio Stop Failed",
                str(error),
                parent=self.root,
            )
        self.audio_playback_started_at = None
        self.audio_preview_bar_index = -1
        if self.play_audio_button is not None:
            self.play_audio_button.configure(
                state=(
                    "normal"
                    if self.audio_playback_path is not None
                    and AUDIO_PLAYBACK_AVAILABLE
                    else "disabled"
                )
            )
        if self.stop_audio_button is not None:
            self.stop_audio_button.configure(state="disabled")
        if self.audio_file_path is not None:
            self.audio_bpm_spinbox.configure(state="normal")
            self.audio_bars_spinbox.configure(state="normal")
        if self.audio_file_path is not None:
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - stopped"
            )

    def close_application(self):
        """Close the app; a running export is ended first."""
        if self.is_recording:
            # the export is still on the call stack, finish_export() closes
            self.close_after_export = True
            if self.export_progress is not None:
                self.export_progress.cancel()
            return
        self.stop_audio()
        if (
            self.audio_playback_path is not None
            and self.audio_playback_path.exists()
        ):
            try:
                self.audio_playback_path.unlink()
            except OSError as error:
                messagebox.showerror(
                    "Audio Cleanup Failed",
                    str(error),
                    parent=self.root,
                )
        self.root.destroy()

    def get_preview_audio_reactivity(self, lfo_time):
        if self.audio_playback_started_at is None:
            return None
        player_error = self.get_audio_player_error()
        if player_error is not None:
            self.stop_audio()
            messagebox.showerror(
                "Audio Playback Failed",
                player_error,
                parent=self.root,
            )
            return None
        elapsed = time.monotonic() - self.audio_playback_started_at
        if elapsed >= self.audio_duration_seconds:
            # an external player starts with a delay; let it play to the end
            if (
                self.audio_player_process is None
                or self.audio_player_process.poll() is not None
            ):
                self.stop_audio()
            return None

        frame_index = min(
            int(elapsed * 30),
            len(self.audio_bass_energies) - 1,
        )
        if frame_index < 0:
            return None

        seconds_per_bar = 4.0 * 60.0 / self.audio_playback_bpm
        bar_index = int(elapsed / seconds_per_bar)
        preset_interval = bar_index // self.audio_playback_interval
        if preset_interval != self.audio_preview_bar_index:
            self.audio_preview_bar_index = preset_interval
            favorite_slots = self.get_audio_favorite_slots()
            if favorite_slots:
                favorite_index = favorite_slots[
                    preset_interval % len(favorite_slots)
                ]
                self.load_favorite_preset(
                    favorite_index,
                    transition_seconds=min(
                        SCENE_TRANSITION_SECONDS,
                        seconds_per_bar
                        * self.audio_playback_interval
                        * 0.2,
                    ),
                    transition_start_time=lfo_time,
                )
        return (
            self.audio_bass_energies[frame_index],
            self.audio_treble_energies[frame_index],
        )

    def browse_audio_file(self):
        selected_path = filedialog.askopenfilename(
            parent=self.root,
            title="Select Audio File",
            filetypes=(
                ("Audio files", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg"),
                ("All files", "*.*"),
            ),
        )
        if not selected_path:
            return

        self.stop_audio()
        self.audio_status_var.set("Loading and analyzing audio...")
        self.root.update_idletasks()
        playback_path = None
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            result = subprocess.run(
                [
                    ffmpeg_exe,
                    "-v",
                    "error",
                    "-i",
                    selected_path,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(self.audio_sample_rate),
                    "-acodec",
                    "pcm_f32le",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if result.returncode != 0:
                details = result.stderr.decode(
                    "utf-8",
                    errors="replace",
                ).strip()
                raise RuntimeError(
                    details[-1500:] or "FFmpeg could not decode the audio file."
                )
            samples = np.frombuffer(result.stdout, dtype="<f4").copy()
            if samples.size == 0:
                raise ValueError("The selected file contains no audio samples.")
            duration = samples.size / self.audio_sample_rate
            detected_bpm = estimate_audio_bpm(
                samples,
                self.audio_sample_rate,
            )
            frame_count = math.ceil(duration * 30)
            bass, treble = self.analyze_audio_samples(
                samples,
                frame_count,
                30,
            )
            if AUDIO_PLAYBACK_AVAILABLE:
                with tempfile.NamedTemporaryFile(
                    prefix="mandala_playback_",
                    suffix=".wav",
                    delete=False,
                ) as temporary_audio:
                    playback_path = Path(temporary_audio.name)
                playback_result = subprocess.run(
                    [
                        ffmpeg_exe,
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        selected_path,
                        "-map",
                        "0:a:0",
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        str(self.audio_sample_rate),
                        "-acodec",
                        "pcm_s16le",
                        str(playback_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                if playback_result.returncode != 0:
                    details = playback_result.stderr.decode(
                        "utf-8",
                        errors="replace",
                    ).strip()
                    raise RuntimeError(
                        details[-1500:]
                        or "FFmpeg could not prepare audio playback."
                    )
        except (OSError, RuntimeError, ValueError) as error:
            if playback_path is not None and playback_path.exists():
                try:
                    playback_path.unlink()
                except OSError as cleanup_error:
                    error = RuntimeError(
                        f"{error}\nCould not remove temporary audio file "
                        f"{playback_path}: {cleanup_error}"
                    )
            if self.audio_file_path is not None:
                self.audio_status_var.set(self.audio_file_path.name)
            else:
                self.audio_status_var.set("Audio analysis failed")
            messagebox.showerror(
                "Audio Analysis Failed",
                f"Could not load or analyze the selected audio file:\n\n{error}",
                parent=self.root,
            )
            return

        if self.audio_playback_path is not None:
            try:
                self.audio_playback_path.unlink(missing_ok=True)
            except OSError as error:
                messagebox.showerror(
                    "Previous Audio Cleanup Failed",
                    str(error),
                    parent=self.root,
                )
        self.audio_file_path = Path(selected_path)
        self.audio_samples = samples
        self.audio_bass_energies = bass
        self.audio_treble_energies = treble
        self.audio_duration_seconds = duration
        self.audio_playback_path = playback_path
        self.audio_duration_var.set(format_track_length(duration))
        if detected_bpm is None:
            self.audio_bpm_var.set("120")
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - BPM not detected; "
                "enter BPM manually"
            )
        else:
            self.audio_bpm_var.set(str(detected_bpm))
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - tempo estimate loaded"
            )
        self.audio_bpm_spinbox.configure(state="normal")
        self.audio_bars_spinbox.configure(state="normal")
        self.audio_export_button.configure(state="normal")
        self.play_audio_button.configure(
            state="normal" if playback_path is not None else "disabled"
        )

    def analyze_audio_samples(self, audio_samples, frame_count, fps):
        if frame_count <= 0:
            raise ValueError("The selected bar count is too short to render.")
        samples_per_frame = self.audio_sample_rate // fps
        fft_window = 2048
        required_samples = (
            (frame_count - 1) * samples_per_frame + fft_window
        )
        if audio_samples.size < required_samples:
            audio_samples = np.pad(
                audio_samples, (0, required_samples - audio_samples.size)
            )

        offsets = np.arange(fft_window)
        # periodic Hann window (np.hanning is the symmetric one)
        window = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * offsets / fft_window)
        ).astype(np.float32)
        raw_bass = []
        raw_treble = []
        for batch_start in range(0, frame_count, 256):
            batch_end = min(batch_start + 256, frame_count)
            frame_starts = np.arange(batch_start, batch_end) * samples_per_frame
            chunks = audio_samples[frame_starts[:, None] + offsets]
            magnitudes = np.abs(np.fft.rfft(chunks * window, axis=1))
            raw_bass.append(
                np.minimum(magnitudes[:, 2:14].mean(axis=1) * 1.2 * 0.08, 2.0)
            )
            raw_treble.append(
                np.minimum(
                    magnitudes[:, 90:450].mean(axis=1) * 1.2 * 0.35, 2.0
                )
            )

        bass_values = np.concatenate(raw_bass).tolist()
        treble_values = np.concatenate(raw_treble).tolist()
        bass = []
        treble = []
        smooth_bass = 0.0
        smooth_treble = 0.0
        for bass_value, treble_value in zip(bass_values, treble_values):
            smooth_bass = max(bass_value, smooth_bass * 0.82)
            smooth_treble = max(treble_value, smooth_treble * 0.80)
            bass.append(smooth_bass)
            treble.append(smooth_treble)
        return bass, treble

    def get_interpolated_engine_parameters(self, lfo_time, progress):
        transition = self.transition_state
        target_parameters = self.get_engine_parameters(
            transition["target"], lfo_time
        )
        amount = progress * progress * (3.0 - 2.0 * progress)
        return {
            key: transition["start_parameters"][key]
            + (target_parameters[key] - transition["start_parameters"][key])
            * amount
            for key in target_parameters
        }

    def get_active_engine_parameters(self, lfo_time):
        transition = self.transition_state
        if transition is None:
            return self.get_engine_parameters(self.active_engine, lfo_time)
        progress = (
            lfo_time - transition["start_time"]
        ) / transition["duration"]
        if progress >= 1.0:
            return self.get_engine_parameters(self.active_engine, lfo_time)
        return self.get_interpolated_engine_parameters(
            lfo_time, max(progress, 0.0)
        )

    def render_engine_pixels(self, engine, grids, t, parameters):
        """Render one scene as an 8 bit RGB array (height, width, 3)."""
        if (
            self.opengl_renderer is not None
            and engine < len(PROCEDURAL_SCENE_NAMES)
        ):
            # already 8 bit, no detour through a tensor
            return self.opengl_renderer.render(engine, *grids, t, parameters)
        rgb = self.render_engine_tensor(engine, grids, t, parameters)
        return (rgb.clamp(0.0, 1.0) * 255).byte().cpu().numpy()

    def render_engine_tensor(self, engine, grids, t, parameters):
        """Render one scene as a float tensor (height, width, 3), 0 to 1.

        `grids` comes from create_coordinate_grids. Needs PyTorch, also when
        OpenGL renders the procedural scene that a style is applied to.
        A change to a procedural scene also belongs into opengl_renderer.py.
        """
        if engine >= len(PROCEDURAL_SCENE_NAMES):
            style_index, base_engine = SCENE_STYLE_CONFIGS[
                engine - len(PROCEDURAL_SCENE_NAMES)
            ]
            content = self.render_engine_tensor(
                base_engine, grids, t, parameters
            )
            strength = min(max(parameters["style"] / 100.0, 0.0), 1.0)
            if strength == 0.0:
                return content
            styled = self.apply_style_model(content, style_index)
            return content * (1.0 - strength) + styled * strength

        if self.opengl_renderer is not None:
            pixels = self.opengl_renderer.render(engine, *grids, t, parameters)
            return torch.from_numpy(pixels).to(self.device) / 255.0

        x_grid, y_grid, r_grid, theta_grid = grids
        petals = parameters["petals"]
        frequency = parameters["frequency"]
        folds = parameters["folds"]
        zoom = max(parameters["zoom"] / 100.0, 0.1)
        color_shift = parameters["color"] * 0.0628
        r = r_grid / zoom

        if engine == 0:
            theta = theta_grid
            if folds:
                sector = math.pi / folds
                theta = torch.abs(
                    torch.remainder(theta + t * 0.15, sector) - sector * 0.5
                )
            wave1 = torch.sin(r * frequency - t * 2.0) * torch.cos(
                theta * petals + t
            )
            wave2 = torch.cos(r * (frequency * 0.6) + t * 1.5) * torch.sin(
                theta * (petals * 2.0) - t
            )
            rings = torch.sin(
                r * (frequency * 1.5) - torch.cos(theta * petals) * 3.0
            )
            field = (wave1 + wave2 + rings * 0.5) * torch.exp(-r * 1.35)
            red = torch.clamp(
                torch.sin(field * 3.2 + color_shift) * 0.5 + 0.5, 0.0, 1.0
            )
            green = torch.clamp(
                torch.cos(field * 4.1 + color_shift + 1.5) * 0.5 + 0.5,
                0.0,
                1.0,
            )
            blue = torch.clamp(
                torch.sin(field * 5.0 + r * 2.5 - color_shift) * 0.5 + 0.5,
                0.0,
                1.0,
            )
            rgb = torch.stack([red, green, blue], dim=-1) ** 1.3
        elif engine == 1:
            theta = theta_grid
            if folds:
                sector = math.pi / folds
                theta = torch.abs(
                    torch.remainder(theta + t * 0.08, sector) - sector * 0.5
                )
            petal_warp = 0.12 * torch.cos(theta * petals)
            noise_x = r * (torch.cos(theta) + petal_warp) * (frequency * 0.08)
            noise_y = (
                r
                * (torch.sin(theta) + 0.12 * torch.sin(theta * petals))
                * (frequency * 0.08)
            )
            noise = torch.zeros_like(noise_x)
            amplitude = 0.55
            amplitude_total = 0.0
            for _ in range(4):
                octave_noise = self.perlin_noise(
                    noise_x, noise_y, t * 0.12, -t * 0.09
                )
                noise += octave_noise * amplitude
                amplitude_total += amplitude
                noise_x = noise_x * 2.0
                noise_y = noise_y * 2.0
                amplitude *= 0.5
            noise = noise / amplitude_total

            red = torch.clamp(
                torch.sin(noise * 7.0 + color_shift) * 0.5 + 0.5,
                0.0,
                1.0,
            )
            green = torch.clamp(
                torch.sin(noise * 9.0 + color_shift + 2.1) * 0.5 + 0.5,
                0.0,
                1.0,
            )
            blue = torch.clamp(
                torch.cos(noise * 6.0 - color_shift + r_grid * 1.5) * 0.5 + 0.5,
                0.0,
                1.0,
            )
            glow = torch.clamp(1.0 - r_grid * 0.22, 0.45, 1.0)
            rgb = torch.stack([red, green, blue], dim=-1) * glow.unsqueeze(-1)

        else:
            mode_frequency = max(frequency, 5.0)
            plate_x = x_grid / zoom
            plate_y = y_grid / zoom
            u = (plate_x + 0.18 * plate_y - 0.08) / 1.52
            v = (plate_y + 0.04 * plate_x + 0.02) / 0.78
            plate_radius = torch.sqrt(u**2 + v**2)

            mode_x = 2.2 + (mode_frequency - 5.0) * 0.11
            mode_y = 1.6 + (mode_frequency - 5.0) * 0.065
            warp_x = 0.06 * torch.sin(v * 4.0 + torch.sin(u * 3.0))
            warp_y = 0.05 * torch.sin(u * 3.0 - v * 2.0)
            primary_mode = torch.cos(
                math.pi * mode_x * (u + warp_x)
            ) * torch.cos(math.pi * mode_y * (v + warp_y))
            secondary_mode = torch.cos(
                math.pi * (mode_x * 0.78 * u + mode_y * 0.34 * v) + 1.2
            ) * torch.cos(
                math.pi * (mode_y * 0.82 * v - mode_x * 0.2 * u) - 0.65
            )
            surface = primary_mode * 0.68 + secondary_mode * 0.32

            light_u = 0.48 * math.cos(t * 0.22)
            light_v = 0.3 * math.sin(t * 0.17)
            reflected_light = torch.exp(
                -(
                    ((u - light_u) / 0.42) ** 2
                    + ((v - light_v) / 0.24) ** 2
                )
                * 2.0
            )
            reflection_phase = (
                u * (12.0 + mode_frequency * 0.35)
                + v * (7.0 + mode_frequency * 0.22)
                + torch.sin(v * 4.0 + t * 0.3)
                - t * 1.4
            )
            specular = torch.clamp(
                (torch.cos(reflection_phase) - 0.72) / 0.28, 0.0, 1.0
            ) ** 10
            caustics = torch.clamp(
                0.5
                + 0.5
                * torch.cos(
                    surface * 8.0 + u * 2.0 - v * 1.5 - t * 0.65
                ),
                0.0,
                1.0,
            ) ** 7
            nodal_glow = torch.exp(-torch.abs(surface) * 26.0)
            illumination = (
                0.08
                + torch.abs(surface) * 0.12
                + caustics * 0.25
                + specular * 0.8
                + nodal_glow * 0.22
                + reflected_light * 0.2
            )

            red_tint = 0.35 + 0.25 * (
                0.5 + 0.5 * math.sin(color_shift)
            )
            green_tint = 0.72 + 0.23 * (
                0.5 + 0.5 * math.sin(color_shift + 2.1)
            )
            blue_tint = 0.83 + 0.17 * (
                0.5 + 0.5 * math.sin(color_shift + 4.2)
            )
            red = illumination * red_tint + specular * 0.35
            green = illumination * green_tint + specular * 0.42
            blue = illumination * blue_tint + specular * 0.5

            plate_edge = torch.exp(
                -((plate_radius - 0.955) / 0.014) ** 2
            )
            plate_mask = torch.clamp((1.0 - plate_radius) * 70.0, 0.0, 1.0)
            rgb = torch.stack(
                [
                    red + plate_edge * 0.2,
                    green + plate_edge * 0.48,
                    blue + plate_edge * 0.58,
                ],
                dim=-1,
            )
            rgb = rgb * plate_mask.unsqueeze(-1)

        return rgb.clamp(0.0, 1.0)

    def apply_style_model(self, content, style_index):
        style_input = content.permute(2, 0, 1).unsqueeze(0) * 255.0
        return (
            self.style_models[style_index](style_input)
            .squeeze(0)
            .permute(1, 2, 0)
            / 255.0
        )

    def set_recording(self, recording):
        """Mark an export as running or finished and pause the preview clock.

        The preview does not render while an export is running, so the next
        preview frame restarts its clock instead of jumping ahead by the
        export's duration.
        """
        self.is_recording = recording
        self.preview_frame_time = None

    def advance_preview_time(self, speed):
        """Advance the preview animation by the wall-clock time since the last frame.

        One frame time of an export (1/EXPORT_FPS s) advances the animation
        by speed * TIME_STEP_PER_FRAME_AND_SPEED, as in the exports, so the
        preview runs at export speed however fast it renders. The first frame
        after a start or an export advances by one export frame.
        """
        now = time.monotonic()
        if self.preview_frame_time is None:
            elapsed_frames = 1.0
        else:
            elapsed_frames = (now - self.preview_frame_time) * EXPORT_FPS
        self.preview_frame_time = now
        self.time_step += speed * TIME_STEP_PER_FRAME_AND_SPEED * elapsed_frames

    def update_loop(self):
        """Render one preview frame and schedule the next one.

        The next frame is due one export frame time after this one started,
        so rendering time is not added on top of the frame interval.
        """
        frame_start = time.monotonic()
        if not self.is_recording:
            lfo_time = frame_start - self.lfo_start_time
            self.save_active_engine_settings()
            audio_reactivity = self.get_preview_audio_reactivity(lfo_time)
            speed = self.get_active_engine_parameters(lfo_time)["speed"]
            self.advance_preview_time(speed)
            frame = self.render_cuda_frame(
                self.preview_grids,
                self.time_step,
                lfo_time,
                audio_reactivity=audio_reactivity,
            )
            preview_image = Image.fromarray(frame)
            canvas_size = (
                self.canvas.winfo_width(),
                self.canvas.winfo_height(),
            )
            if canvas_size != preview_image.size and min(canvas_size) > 1:
                preview_image = preview_image.resize(
                    canvas_size,
                    Image.Resampling.BILINEAR,
                )
            self.tk_img = ImageTk.PhotoImage(image=preview_image)
            self.canvas.itemconfig(self.canvas_img_id, image=self.tk_img)

        frame_ms = 1000.0 / EXPORT_FPS
        render_ms = (time.monotonic() - frame_start) * 1000.0
        delay_ms = max(PREVIEW_MIN_DELAY_MS, round(frame_ms - render_ms))
        self.root.after(delay_ms, self.update_loop)

    def choose_export_directory(self):
        """Let the user pick the export folder for the rest of this session."""
        # start in the nearest existing folder; the default export folder
        # does not exist before the first export
        initial_directory = self.export_directory
        while (
            not initial_directory.is_dir()
            and initial_directory != initial_directory.parent
        ):
            initial_directory = initial_directory.parent
        selected_path = filedialog.askdirectory(
            parent=self.root,
            title="Select Export Folder",
            initialdir=str(initial_directory),
            mustexist=True,
        )
        if not selected_path:
            return  # dialog cancelled
        self.export_directory = Path(selected_path)
        self.export_directory_var.set(str(self.export_directory))

    def get_export_directory(self):
        """Return the folder for the next export.

        Creates the default folder if needed. A folder the user chose is not
        created again if it has disappeared (e.g. an unplugged drive), so the
        export fails with a clear message instead of writing somewhere else.
        Raises OSError in both failure cases.
        """
        if self.export_directory == self.default_export_directory:
            self.export_directory.mkdir(parents=True, exist_ok=True)
        elif not self.export_directory.is_dir():
            raise OSError(
                f"The export folder does not exist:\n{self.export_directory}"
            )
        return self.export_directory

    def get_export_dimensions(self, export_format):
        if export_format == "monitor":
            return 1920, 1080
        if export_format == "phone":
            return 1080, 1920
        if export_format == "hdx2":
            return 3840, 2160
        raise ValueError(f"Unknown export format: {export_format}")

    def take_picture(self):
        export_format = self.export_format
        rec_w, rec_h = self.get_export_dimensions(export_format)
        self.set_recording(True)
        self.take_picture_button.configure(
            text="Rendering picture...",
            bg="#555555",
        )
        self.set_export_controls_enabled(False)
        self.root.update()

        grids = None
        try:
            grids = self.create_coordinate_grids(rec_w, rec_h)
            lfo_time = time.monotonic() - self.lfo_start_time
            frame = self.render_cuda_frame(grids, self.time_step, lfo_time)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = (
                f"{EXPORT_FILE_PREFIX}_{export_format}_{rec_w}x{rec_h}_"
                f"{timestamp}.png"
            )
            output_path = self.get_export_directory() / filename
            Image.fromarray(frame).save(output_path, format="PNG")
            messagebox.showinfo(
                "Picture Saved",
                f"Saved image:\n{output_path}",
            )
        except Exception as error:
            messagebox.showerror("Picture Export Failed", str(error))
        finally:
            if grids is not None:
                del grids
                self.release_gpu_cache()
            self.take_picture_button.configure(
                text="Take Picture (.png)",
                bg="#3399ff",
            )
            self.finish_export()

    def set_export_controls_enabled(self, enabled):
        if not enabled and self.audio_playback_started_at is not None:
            self.stop_audio()
        state = "normal" if enabled else "disabled"
        self.take_picture_button.configure(state=state)
        for button in self.export_buttons:
            button.configure(state=state)
        for button in self.export_format_buttons.values():
            button.configure(state=state)
        self.export_directory_button.configure(state=state)
        if self.audio_export_button is not None:
            self.audio_export_button.configure(
                state=(
                    "normal"
                    if enabled and self.audio_file_path is not None
                    else "disabled"
                )
            )
        if self.audio_browse_button is not None:
            self.audio_browse_button.configure(state=state)
        if hasattr(self, "audio_sensitivity_slider"):
            self.audio_sensitivity_slider.configure(state=state)
        for checkbox in self.audio_influence_checkboxes:
            checkbox.configure(state=state)
        if hasattr(self, "audio_bpm_spinbox"):
            audio_config_state = (
                "normal"
                if enabled
                and self.audio_file_path is not None
                and self.audio_playback_started_at is None
                else "disabled"
            )
            self.audio_bpm_spinbox.configure(state=audio_config_state)
            self.audio_bars_spinbox.configure(state=audio_config_state)
        if self.play_audio_button is not None:
            self.play_audio_button.configure(
                state=(
                    "normal"
                    if enabled
                    and self.audio_playback_path is not None
                    and AUDIO_PLAYBACK_AVAILABLE
                    and self.audio_playback_started_at is None
                    else "disabled"
                )
            )
        if self.stop_audio_button is not None:
            self.stop_audio_button.configure(
                state=(
                    "normal"
                    if enabled and self.audio_playback_started_at is not None
                    else "disabled"
                )
            )

    def open_export_progress(self, total_frames):
        """Open the progress dialog of a video export."""
        self.export_progress = ExportProgressDialog(self.root, total_frames)
        if self.close_after_export:
            # the app was closed while the dialog was opening
            self.export_progress.cancel()

    def close_export_progress(self):
        """Close the progress dialog, if it is open."""
        if self.export_progress is not None:
            self.export_progress.close()
            self.export_progress = None

    def finish_export(self):
        """Make the app usable again after an export, however it ended.

        Closes the app if the user asked for that during the export.
        """
        self.close_export_progress()
        self.set_export_controls_enabled(True)
        self.set_recording(False)
        if self.close_after_export:
            self.root.after_idle(self.close_application)

    def run_cancellable_ffmpeg(self, command):
        """Run FFmpeg while the progress dialog stays responsive.

        Returns the exit code and the error output. If the user cancels, it
        stops FFmpeg and raises ExportCancelled.
        """
        with subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                while True:
                    try:
                        _, error_output = process.communicate(
                            timeout=EXPORT_PROGRESS_INTERVAL_SECONDS
                        )
                        return process.returncode, error_output
                    except subprocess.TimeoutExpired:
                        self.export_progress.process_events()
            except BaseException:
                process.kill()
                raise

    def check_video_file(self, video_path):
        """Raise RuntimeError if a video file was not written completely.

        The imageio writer does not report errors of FFmpeg while it finishes
        a file, for example when the disk is full. FFmpeg writes the index of
        an MP4 file last, so a file that it can open is complete. This only
        reads the file, it does not decode the video.
        """
        return_code, error_output = self.run_cancellable_ffmpeg(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(video_path),
                "-c",
                "copy",
                "-f",
                "null",
                "-",
            ]
        )
        if return_code != 0:
            raise RuntimeError(
                "The video could not be saved completely. "
                f"Is the disk full?\n{error_output.strip()[-2000:]}"
            )

    def record_mp4(self, duration_seconds):
        if duration_seconds not in (5, 30, 59):
            raise ValueError("Export duration must be 5, 30, or 59 seconds.")

        export_format = self.export_format
        rec_w, rec_h = self.get_export_dimensions(export_format)
        self.set_recording(True)
        for button in self.export_buttons:
            button.configure(
                text=f"Rendering {duration_seconds}s...",
                bg="#555555",
            )
        self.set_export_controls_enabled(False)
        self.root.update()

        grids = None
        temporary_path = None
        try:
            fps = EXPORT_FPS
            total_frames = fps * duration_seconds
            grids = self.create_coordinate_grids(rec_w, rec_h)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = (
                f"{EXPORT_FILE_PREFIX}_{export_format}_{rec_w}x{rec_h}_"
                f"{duration_seconds}s_{timestamp}.mp4"
            )
            output_path = self.get_export_directory() / filename
            # a cancelled or failed export must not look like a finished one
            temporary_path = output_path.with_suffix(".part.mp4")
            self.open_export_progress(total_frames)
            sim_t = self.time_step
            sim_lfo_time = time.monotonic() - self.lfo_start_time

            with contextlib.closing(
                imageio.get_writer(
                    str(temporary_path),
                    fps=fps,
                    macro_block_size=1,
                )
            ) as writer:
                for frame_index in range(total_frames):
                    writer.append_data(
                        self.render_cuda_frame(grids, sim_t, sim_lfo_time)
                    )
                    speed = self.get_active_engine_parameters(sim_lfo_time)[
                        "speed"
                    ]
                    sim_t += speed * TIME_STEP_PER_FRAME_AND_SPEED
                    sim_lfo_time += 1.0 / fps
                    self.export_progress.update(frame_index + 1)

            self.check_video_file(temporary_path)
            temporary_path.replace(output_path)
            temporary_path = None
            self.close_export_progress()
            messagebox.showinfo(
                "Export Complete",
                f"Saved video:\n{output_path}",
            )
        except ExportCancelled:
            pass  # the cleanup below is all there is to do
        except Exception as error:
            self.close_export_progress()
            messagebox.showerror("Export Failed", str(error))
        finally:
            if grids is not None:
                del grids
                self.release_gpu_cache()
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            for button, duration in zip(self.export_buttons, (5, 30, 59)):
                button.configure(
                    text=f"Save {duration}s Segment",
                    bg="#ff3366",
                )
            self.finish_export()

    def save_audio_video(self):
        if self.audio_file_path is None or self.audio_samples is None:
            messagebox.showerror(
                "Audio Video Export Failed",
                "Select an audio file before exporting.",
                parent=self.root,
            )
            return
        favorite_slots = self.get_audio_favorite_slots()
        if not favorite_slots:
            messagebox.showerror(
                "Audio Video Export Failed",
                "Save at least one favorite preset before exporting audio video.",
                parent=self.root,
            )
            return

        try:
            bpm = int(self.audio_bpm_var.get())
            interval_bars = int(self.audio_bars_var.get())
            if not 30 <= bpm <= 300:
                raise ValueError("BPM must be between 30 and 300.")
            if not 1 <= interval_bars <= 256:
                raise ValueError(
                    "Preset interval must be between 1 and 256 bars."
                )
            seconds_per_bar = 4.0 * 60.0 / bpm
            fps = EXPORT_FPS
            total_frames = math.ceil(self.audio_duration_seconds * fps)
            if total_frames <= 0:
                raise ValueError("The selected audio is too short to render.")
        except ValueError as error:
            messagebox.showerror(
                "Audio Video Export Failed",
                str(error),
                parent=self.root,
            )
            return

        export_format = self.export_format
        rec_w, rec_h = self.get_export_dimensions(export_format)
        self.stop_audio()
        self.set_recording(True)
        self.audio_status_var.set(
            f"Rendering full track at {bpm} BPM..."
        )
        self.audio_export_button.configure(
            text="Rendering audio...",
            state="disabled",
        )
        self.set_export_controls_enabled(False)
        self.root.update()

        grids = None
        mux_temporary_path = None
        try:
            if (
                len(self.audio_bass_energies) < total_frames
                or len(self.audio_treble_energies) < total_frames
            ):
                raise ValueError(
                    "Audio analysis data is incomplete; reload the audio file."
                )
            grids = self.create_coordinate_grids(rec_w, rec_h)
            if self.transition_state is not None:
                self.finish_transition()

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = (
                f"{EXPORT_FILE_PREFIX}_audio_{export_format}_{rec_w}x{rec_h}_"
                f"fulltrack_{interval_bars}barinterval_{timestamp}.mp4"
            )
            output_directory = self.get_export_directory()
            output_path = output_directory / output_name
            mux_temporary_path = None
            self.open_export_progress(total_frames)
            with tempfile.TemporaryDirectory(
                prefix="mandala_audio_video_"
            ) as temporary_directory:
                silent_video_path = (
                    Path(temporary_directory) / "silent_video.mp4"
                )
                sim_t = self.time_step
                sim_lfo_time = time.monotonic() - self.lfo_start_time
                current_bar = -1
                transition_seconds = min(
                    SCENE_TRANSITION_SECONDS,
                    seconds_per_bar * interval_bars * 0.2,
                )

                # close the file before its directory is removed: Windows
                # cannot delete an open file
                with contextlib.closing(
                    imageio.get_writer(
                        str(silent_video_path),
                        fps=fps,
                        macro_block_size=1,
                    )
                ) as writer:
                    for frame_index in range(total_frames):
                        bar_index = int(frame_index / (fps * seconds_per_bar))
                        preset_interval = bar_index // interval_bars
                        if preset_interval != current_bar:
                            favorite_index = favorite_slots[
                                preset_interval % len(favorite_slots)
                            ]
                            self.load_favorite_preset(
                                favorite_index,
                                transition_seconds=transition_seconds,
                                transition_start_time=sim_lfo_time,
                            )
                            current_bar = preset_interval

                        writer.append_data(
                            self.render_cuda_frame(
                                grids,
                                sim_t,
                                sim_lfo_time,
                                audio_reactivity=(
                                    self.audio_bass_energies[frame_index],
                                    self.audio_treble_energies[frame_index],
                                ),
                            )
                        )
                        speed = self.get_active_engine_parameters(sim_lfo_time)[
                            "speed"
                        ]
                        sim_t += speed * TIME_STEP_PER_FRAME_AND_SPEED
                        sim_lfo_time += 1.0 / fps
                        self.export_progress.update(frame_index + 1)

                del grids
                grids = None
                self.release_gpu_cache()

                with tempfile.NamedTemporaryFile(
                    prefix="mandala_audio_export_",
                    suffix=".mp4",
                    dir=str(output_directory),
                    delete=False,
                ) as mux_temporary_file:
                    mux_temporary_path = Path(mux_temporary_file.name)
                mux_temporary_path.unlink()

                self.export_progress.status_var.set(
                    "Adding the audio track..."
                )
                return_code, error_output = self.run_cancellable_ffmpeg(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(silent_video_path),
                        "-i",
                        str(self.audio_file_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-t",
                        f"{self.audio_duration_seconds:.6f}",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "320k",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(mux_temporary_path),
                    ]
                )
                if return_code != 0:
                    details = error_output.strip()
                    raise RuntimeError(
                        f"FFmpeg could not save the finished video to "
                        f"{output_path}.\n"
                        f"{details[-2000:] or 'FFmpeg could not mux the audio.'}"
                    )

                mux_temporary_path.replace(output_path)
                mux_temporary_path = None

            self.close_export_progress()
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - full-track render complete"
            )
            messagebox.showinfo(
                "Audio Video Export Complete",
                f"Saved video with audio:\n{output_path}",
                parent=self.root,
            )
        except ExportCancelled:
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - audio export cancelled"
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.close_export_progress()
            self.audio_status_var.set(
                f"{self.audio_file_path.name} - audio export failed"
            )
            messagebox.showerror(
                "Audio Video Export Failed",
                str(error),
                parent=self.root,
            )
        finally:
            if grids is not None:
                del grids
                self.release_gpu_cache()
            if mux_temporary_path is not None:
                try:
                    mux_temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self.audio_export_button.configure(
                text="Save Audio Video",
                state="normal" if self.audio_file_path is not None else "disabled",
            )
            self.finish_export()


def close_on_signals(app):
    """Close the app normally on Ctrl+C, kill and a closed terminal.

    Without this, the temporary WAV file is left behind and an external audio
    player can keep playing. The handler only queues the closing, because a
    signal can arrive in the middle of any code, for example an export. A
    second signal ends the app at once, in case it does not get to closing.
    Signals that the parent process ignores (nohup) stay ignored.
    """
    def handle_signal(signal_number, _frame):
        signal.signal(signal_number, signal.SIG_DFL)
        app.root.after(0, app.close_application)

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        signal_number = getattr(signal, name, None)  # Windows has no SIGHUP
        if (
            signal_number is not None
            and signal.getsignal(signal_number) != signal.SIG_IGN
        ):
            signal.signal(signal_number, handle_signal)


if __name__ == "__main__":
    root = tk.Tk()
    app = CUDAPerlinMandalaStudio(root)
    close_on_signals(app)
    root.mainloop()
