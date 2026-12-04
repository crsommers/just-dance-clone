"""Tkinter interface and playback for body-relative dance recordings"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from pathlib import Path
import time
import tkinter as tk
from tkinter import simpledialog, messagebox, filedialog
from typing import Any
import mediapipe_pose as pe
from pygame import mixer
import dancemath as dm

SAVED_DANCES_PATH = Path.cwd()

# Global application state and initialization.
global master_volume
master_volume = 1.0
record_button: tk.Button | None = None


class Score:
    value: int = 0


# Small reusable UI and audio helpers.
def update_volume(value):
    """Update the music volume from a settings-slider percentage."""
    global master_volume
    master_volume = int(value) / 100
    mixer.music.set_volume(master_volume)

def play_audio(file_path):
    """Load and play an audio file once."""
    mixer.music.load(file_path)
    mixer.music.play()
    
def refresh_camera_selection(camera_dropdown, camera_selection):
    """Refresh the settings-camera menu with currently available devices."""
    video_feed.stop()
    available_cameras = video_feed.find_available_cameras()

    menu = camera_dropdown["menu"]
    menu.delete(0, "end")
    if not available_cameras:
        camera_selection.set("")
        menu.add_command(label="No cameras available", state="disabled")
        return

    if camera_selection.get() not in [str(index) for index in available_cameras]:
        camera_selection.set(str(available_cameras[0]))

    for camera_index in available_cameras:
        menu.add_command(label=camera_index, command=lambda index=camera_index: camera_selection.set(str(index)))

def find_dances():
    """Return saved dance names, or ``["none"]`` when none are available."""
    dance_names = sorted(path.stem for path in pe.SAVED_DANCES_PATH.glob("*.json"))
    return dance_names or ["none"]

def select_file():
    """Open a file dialog and return the selected audio path, or an empty string."""
    file_path = filedialog.askopenfilename(
        title="Select a file",
        initialdir="/",
        filetypes=(("Text files", "*.txt"), ("All files", "*.*"))
    )
    return file_path


# Navigation and recording screen callbacks.
def start():
    """Replace the menu with dance-selection and recording controls."""
    global record_button
    record_button = None
    video_feed.stop()
    for widget in root.winfo_children():
        widget.destroy()
    
    control_font = ("Helvetica", 30)
    dance_label = tk.Label(root, text="Select a Dance", font=("Helvetica", 56))
    dance_label.pack(pady=30)
    
    dance_names = find_dances()
    dance_name = tk.StringVar(value=dance_names[0])
    root_dance_select = tk.OptionMenu(root, dance_name, *dance_names)
    root_dance_select.configure(font=control_font, padx=24, pady=12)
    root_dance_select["menu"].configure(font=control_font)
    root_dance_select.pack(pady=12)
    
    audio_file_path = tk.StringVar()
    select_audio_file_button = tk.Button(
        root,
        text="Select Audio File",
        font=control_font,
        padx=24,
        pady=12,
        command=lambda: audio_file_path.set(select_file()),
    )
    select_audio_file_button.pack(pady=12)
    
    root_dance_button = tk.Button(
        root,
        text="Select Dance",
        font=control_font,
        padx=24,
        pady=12,
        command=lambda: play_dance(audio_file_path.get(), dance_name.get()),
    )
    root_dance_button.pack(pady=12)
    
    root_record_button = tk.Button(
        root,
        text="Record Dance",
        font=control_font,
        padx=24,
        pady=12,
        command=lambda: show_recording_screen(audio_file_path.get()),
    )
    root_record_button.pack(pady=12)
    
    root_back_button = tk.Button(
        root,
        text="Back",
        font=control_font,
        padx=24,
        pady=12,
        command=back_to_main,
    )
    root_back_button.pack(pady=12)

def ask_dance_name() -> str | None:
    """Prompt the user for a dance name and return it, or None if cancelled."""
    dance_name = simpledialog.askstring(
        "Dance Name",
        "Enter a name for this dance:",
        parent=root,
    )

    if dance_name is None:
        return None
    dance_name = dance_name.strip()
    if not dance_name:
        messagebox.showerror("Invalid name", "No name entered. The recording was not saved.", parent=root)
        return None
    if Path(dance_name).name != dance_name:
        messagebox.showerror("Invalid name", "Enter a dance name, not a file path.", parent=root)
        return None
    
    return dance_name


def toggle_recording_button(audio_file_path) -> None:
    """Start or stop recording and optionally schedule the selected audio."""
    if record_button is None:
        return

    if record_button.cget("text") == "Stop Recording":
        dance_name = ask_dance_name()
        if dance_name is None:
            return
        video_feed.toggle_recording(dance_name)
        record_button.configure(text="Start Recording")
        return

    video_feed.toggle_recording()
    if audio_file_path:
        mixer.music.load(audio_file_path)
        root.after(5000, lambda: mixer.music.play(loops=0))
    else:
        mixer.music.stop()
    if video_feed.recording_countdown_end is not None:
        record_button.configure(text="Stop Recording")
    else:
        record_button.configure(text="Start Recording")


def show_recording_screen(audio_file_path):
    """Display the live camera and controls used to create a saved dance."""
    global video_feed
    global record_button
    record_button = None

    video_feed.stop()
    for widget in root.winfo_children():
        widget.destroy()

    video_display = tk.Label(root, background="black", anchor="center")
    video_display.pack(fill="both", expand=True)
    video_feed = pe.PoseVideo(video_display)

    try:
        video_feed.start()
    except RuntimeError as error:
        messagebox.showerror("Unable to start camera", str(error), parent=root)
        back_to_main()
        return

    record_button = tk.Button(
        root,
        text="Start Recording",
        command=lambda: toggle_recording_button(audio_file_path),
    )
    record_button.place(relx=0.5, rely=0.96, anchor="s")
    tk.Button(
        root,
        text="Back",
        command=back_to_main,
    ).place(relx=0.02, rely=0.02, anchor="nw")


def close_window(window):
    """Close a secondary window and re-enable the main application window."""
    root.attributes("-disabled", False)
    try:
        window.destroy()
    except:
        pass

def back_to_main():
    """Stop camera activity and restore the initial main-menu widgets."""
    global video_feed
    global record_button
    record_button = None
    video_feed.stop()
    for widget in root.winfo_children():
        widget.destroy()
    
    #recreate main window content
    titleLabel = tk.Label(root, text="Just Dance Clone", font=("Helvetica", 48))
    titleLabel.pack(pady=50)

    messageLabel = tk.Label(root, textvariable=message)
    messageLabel.pack()

    start_button = tk.Button(root, text="Start", font=("Helvetica", 30), command=start)
    start_button.pack(pady=30)

    video_display = tk.Label(root, text="Camera is off")
    video_display.pack(pady=10)
    video_feed = pe.PoseVideo(video_display)

    settings_button = tk.Button(root, text="Settings", font=("Helvetica", 30), command=settings)
    settings_button.pack(pady=30)

    exit_button = tk.Button(root, text="Exit", font=("Helvetica", 30), command=exit_app)
    exit_button.pack(pady=30)

def settings():
    """Open the volume and camera-selection settings window."""
    
    #disables main window and creates settings window
    root.attributes("-disabled", True)
    settings_window = tk.Tk()
    settings_window.title("Settings")
    settings_window.geometry("800x600")
    settings_window.protocol("WM_DELETE_WINDOW", lambda:close_window(settings_window))

    #settings window content
    settings_window.Scale = tk.Scale(settings_window, from_=0, to=100, orient="horizontal", label="Volume", command=update_volume)
    settings_window.Scale.set(master_volume * 100)
    settings_window.Scale.pack(pady=20)
    
    settings_window.test_audio_button = tk.Button(settings_window, text="Test Audio", command=lambda: play_audio("sample-3s.mp3"))
    settings_window.test_audio_button.pack(pady=10)
    
    settings_window.camera_label = tk.Label(settings_window, text="Select Camera:")
    settings_window.camera_label.pack(pady=10)
    
    available_cameras = video_feed.find_available_cameras()
    camera_selection = tk.StringVar(
        value=str(available_cameras[0]) if available_cameras else ""
    )
    settings_window.camera_dropdown = tk.OptionMenu(
        settings_window, camera_selection, *available_cameras
    )
    settings_window.camera_dropdown["menu"].config(
        postcommand=lambda: refresh_camera_selection(
            settings_window.camera_dropdown, camera_selection
        )
    )
    settings_window.camera_dropdown.pack(pady=10)
    
    settings_window.camera_button = tk.Button(
        settings_window,
        text="Select",
        command=lambda: video_feed.select_camera(int(camera_selection.get())),
        state="normal" if available_cameras else "disabled",
    )
    settings_window.camera_button.pack(pady=10)
    
    close_button = tk.Button(settings_window, text="Close", command=lambda: close_window(settings_window))
    close_button.pack(pady=10)

    
def exit_app():
    """Stop media/camera resources and terminate the Tkinter application."""
    video_feed.stop()
    root.destroy()


def _valid_person_points(person: Any) -> list[tuple[float, float] | None] | None:
    """Validate one saved MediaPipe pose before passing it to the drawing code."""
    if not isinstance(person, dict):
        return None
    points = person.get("keypoints")
    if not isinstance(points, list) or len(points) != pe.KEYPOINT_COUNT:
        return None

    validated: list[tuple[float, float] | None] = []
    for point in points:
        if point is None:
            validated.append(None)
            continue
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            validated.append(None)
            continue
        x, y = point[0], point[1]
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            validated.append(None)
            continue
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            validated.append(None)
            continue
        validated.append((float(x), float(y)))
    return validated


def _draw_person(
    canvas: tk.Canvas,
    points: list[tuple[float, float] | None],
    center_x: float,
    hip_y: float,
    unit: float,
) -> None:
    """Draw all valid saved landmarks using a stable torso-relative scale."""
    # The live camera preview is mirrored, so reflect x during playback too.
    pixel_points: list[tuple[float, float] | None] = []
    for point in points:
        if point is None:
            pixel_points.append(None)
        else:
            normalized_x, normalized_y = point
            pixel_points.append((center_x - normalized_x * unit, hip_y - normalized_y * unit))

    line_width = max(2, min(7, int(round(unit * 0.025))))
    for start, end in pe.CONNECTIONS:
        point_a = pixel_points[start]
        point_b = pixel_points[end]
        if point_a is None or point_b is None:
            continue
        canvas.create_line(
            point_a[0], point_a[1], point_b[0], point_b[1],
            fill="white",
            width=line_width,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
        )

    # Add small joint markers. The MediaPipe face landmarks also form a useful
    # head outline; no artificial shoulder/elbow angle reconstruction occurs.
    radius = max(2, unit * 0.025)
    for point in pixel_points:
        if point is None:
            continue
        x, y = point
        canvas.create_oval(
            x - radius, y - radius, x + radius, y + radius,
            fill="white", outline="white",
        )


def play_dance(
    audio_file: str | None = None,
    selected_dance: str | None = None,
) -> None:
    """Prompt for a saved dance and replay its recorded body-relative pose."""
    if selected_dance == "none":
        messagebox.showinfo("No dances", "Record a dance before selecting one.", parent=root)
        return
    dance_name = selected_dance or simpledialog.askstring(
        "Play Dance",
        "Enter the name of the dance:",
        parent=root,
    )
    if not dance_name:
        return

    dance_name = dance_name.strip()
    if dance_name.lower().endswith(".json"):
        dance_name = dance_name[:-5]
    if not dance_name:
        return
    if Path(dance_name).name != dance_name:
        messagebox.showerror("Invalid name", "Enter a dance name, not a file path.", parent=root)
        return

    dance_path = pe.SAVED_DANCES_PATH / f"{dance_name}.json"
    try:
        with dance_path.open("r", encoding="utf-8") as file:
            dance = json.load(file)
    except FileNotFoundError:
        messagebox.showerror("Error", f"Dance '{dance_name}' was not found.", parent=root)
        return
    except (json.JSONDecodeError, OSError) as error:
        messagebox.showerror("Error", f"Could not read dance '{dance_name}': {error}", parent=root)
        return

    if not isinstance(dance, dict) or dance.get("format") != pe.POSE_FORMAT:
        messagebox.showerror(
            "Recording needs to be redone",
            "This dance was recorded using a different pose format. Record it again "
            "with the current MediaPipe full-body tracker.",
            parent=root,
        )
        return

    frames = dance.get("frames")
    if not isinstance(frames, list) or not frames:
        messagebox.showerror("Error", "This dance contains no frames.", parent=root)
        return

    try:
        target_dance = dm.Dance(dance_name, dance_data=dance)
    except (FileNotFoundError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        messagebox.showerror(
            "Unable to load target dance",
            f"Could not prepare '{dance_name}' for playback: {error}",
            parent=root,
        )
        return

    max_people = 1
    for frame in frames:
        if isinstance(frame, dict) and isinstance(frame.get("people"), list):
            max_people = max(max_people, len(frame["people"]))

    playback_window = tk.Toplevel(root)
    playback_window.geometry("900x700")
    playback_window.configure(bg="black")

    playback_canvas = tk.Canvas(playback_window, bg="black", highlightthickness=0)
    playback_canvas.pack(fill="both", expand=True)

    live_display = tk.Label(playback_window, background="black", anchor="center")
    live_display.place(relx=1.0, rely=0.0, anchor="ne", width=320, height=240)
    live_feed = pe.PoseVideo(live_display)
    try:
        live_feed.start()
    except RuntimeError as error:
        playback_window.destroy()
        messagebox.showerror("Unable to start camera", str(error), parent=root)
        return

    frame_durations: list[int] = []
    frame_end_times: list[int] = []
    playback_duration_ms = 0
    for frame_data in frames:
        duration_ms = frame_data.get("duration_ms", 33) if isinstance(frame_data, dict) else 33
        if not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms):
            duration_ms = 33
        duration_ms = max(10, min(1000, int(duration_ms)))
        frame_durations.append(duration_ms)
        playback_duration_ms += duration_ms
        frame_end_times.append(playback_duration_ms)

    animation_id: str | None = None
    closed = False
    countdown_end = (time.perf_counter() + pe.PREPARATION_COUNTDOWN_SECONDS)
    score = Score()
    score_total = 0.0
    scored_frames = 0
    playback_started_at: float | None = None
    
    if audio_file:
        mixer.music.load(audio_file)
    else:
        mixer.music.stop()
    
    
    def animate() -> None:
        """Advance countdown, playback, pose rendering, and live score updates."""
        nonlocal animation_id, countdown_end
        nonlocal playback_started_at, score_total, scored_frames
        if closed or not playback_window.winfo_exists():
            return

        if countdown_end is not None:
            remaining = countdown_end - time.perf_counter()
            if remaining > 0:
                seconds = math.ceil(remaining)
                playback_canvas.delete("all")
                playback_canvas.create_text(
                    max(1, playback_canvas.winfo_width()) / 2,
                    max(1, playback_canvas.winfo_height()) / 2,
                    text=f"Get ready!\nStarting in {seconds}",
                    fill="white",
                    font=("Arial", 36),
                    justify="center",
                )
                animation_id = playback_window.after(100, animate)
                return
        
            countdown_end = None
            if audio_file:
                mixer.music.play()
            playback_started_at = time.perf_counter()

        playback_canvas.delete("all")
        if playback_started_at is None:
            playback_started_at = time.perf_counter()
        elapsed_ms = int((time.perf_counter() - playback_started_at) * 1000)
        if audio_file:
            audio_position_ms = mixer.music.get_pos()
            if audio_position_ms >= 0:
                elapsed_ms = audio_position_ms
        if elapsed_ms >= playback_duration_ms:
            playback_canvas.delete("all")
            playback_canvas.create_text(
                max(1, playback_canvas.winfo_width()) / 2,
                max(1, playback_canvas.winfo_height()) / 2,
                text=f"Dance complete!\nScore: {score.value}%",
                fill="white",
                font=("Arial", 36),
                justify="center",
            )
            live_feed.stop()
            mixer.music.stop()
            animation_id = None
            return

        playback_time = elapsed_ms
        frame_index = bisect_right(frame_end_times, playback_time)
        frame_index = min(frame_index, len(frames) - 1)
        frame_start = frame_end_times[frame_index] - frame_durations[frame_index]
        frame_progress = (playback_time - frame_start) / frame_durations[frame_index]
        frame_data = frames[frame_index]
        if not isinstance(frame_data, dict):
            messagebox.showerror(
                "Invalid recording",
                f"Frame {frame_index + 1} is malformed.",
                parent=playback_window,
            )
            close_playback()
            return

        people = frame_data.get("people", [])
        if not isinstance(people, list):
            people = []
        next_frame = frames[frame_index + 1] if frame_index + 1 < len(frames) else None
        next_people = next_frame.get("people", []) if isinstance(next_frame, dict) else []
        if not isinstance(next_people, list):
            next_people = []

        canvas_width = max(1, playback_canvas.winfo_width())
        canvas_height = max(1, playback_canvas.winfo_height())
        slot_width = canvas_width / max_people
        # One unit equals one normalized torso length. This accommodates a
        # full-body pose with both hands raised without rescaling between frames.
        unit = max(1.0, min(slot_width / 3.4, canvas_height / 5.2))
        hip_y = canvas_height * 0.61

        drew_person = False
        for person_index, person in enumerate(people[:max_people]):
            points = _valid_person_points(person)
            if points is None:
                continue
            next_person = next_people[person_index] if person_index < len(next_people) else None
            next_points = _valid_person_points(next_person)
            if next_points is not None:
                points = [
                    (
                        current[0] + (following[0] - current[0]) * frame_progress,
                        current[1] + (following[1] - current[1]) * frame_progress,
                    )
                    if current is not None and following is not None
                    else current
                    for current, following in zip(points, next_points)
                ]
            _draw_person(
                playback_canvas,
                points,
                slot_width * (person_index + 0.5),
                hip_y,
                unit,
            )
            drew_person = True

        if elapsed_ms < target_dance.duration:
            live_poses = live_feed.current_poses
            current_pose = live_poses[0] if live_poses else []
            error = target_dance.difference_at_time(elapsed_ms, current_pose)
            frame_score = (
                0.0
                if error is None
                else max(
                    0.0,
                    min(
                        1.0,
                        dm.Dance.get_dance_score_from_error(error, difficulty=1.0),
                    ),
                )
            )
            score_total += frame_score
            scored_frames += 1
            score.value = round(score_total / scored_frames * 100)

        if not drew_person:
            playback_canvas.create_text(
                canvas_width / 2,
                canvas_height / 2,
                text="Pose not detected",
                fill="gray",
                font=("Arial", 18),
            )

        playback_canvas.create_text(
            20,
            20,
            text=f"Score: {score.value}%",
            fill="white",
            font=("Arial", 20, "bold"),
            anchor="nw",
        )

        animation_id = playback_window.after(33, animate)

    def close_playback() -> None:
        """Cancel animation callbacks and release playback-window resources."""
        nonlocal animation_id, closed
        closed = True
        if animation_id is not None:
            try:
                playback_window.after_cancel(animation_id)
            except tk.TclError:
                pass
            animation_id = None
        live_feed.stop()
        mixer.music.stop()
        if playback_window.winfo_exists():
            playback_window.destroy()

    print("Score: ", score.value)
    
    playback_window.protocol("WM_DELETE_WINDOW", close_playback)
    animation_id = playback_window.after(0, animate)


# --------------------------------------------------
# Tkinter GUI
# --------------------------------------------------

root = tk.Tk()
root.attributes("-fullscreen", True)
root.title("Just Dance Clone")
root.geometry("1200x900")
mixer.init()
mixer.music.set_volume(master_volume)

scroll_frame = tk.Frame(root)
scroll_frame.pack(fill="both", expand=True)

canvas = tk.Canvas(scroll_frame, highlightthickness=0)
scrollbar = tk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
canvas.configure(yscrollcommand=scrollbar.set)
scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

content_frame = tk.Frame(canvas)
content_window = canvas.create_window((0, 0), window=content_frame, anchor="nw")


def update_scroll_region(event: tk.Event) -> None:
    """Expand the canvas scroll region when the content frame changes size."""
    canvas.configure(scrollregion=canvas.bbox("all"))


def resize_content(event: tk.Event) -> None:
    """Keep the embedded content frame as wide as the visible canvas."""
    canvas.itemconfig(content_window, width=event.width)


def scroll_with_mousewheel(event: tk.Event) -> None:
    """Translate a platform mouse-wheel event into canvas scroll units."""
    units = int(-event.delta / 120)
    if units == 0 and event.delta != 0:
        units = -1 if event.delta > 0 else 1
    canvas.yview_scroll(units, "units")


content_frame.bind("<Configure>", update_scroll_region)
canvas.bind("<Configure>", resize_content)
canvas.bind_all("<MouseWheel>", scroll_with_mousewheel)


title_label = tk.Label(content_frame, text="Just Dance Clone", font=("Helvetica", 48))
title_label.pack(pady=50)

message = tk.StringVar(value="Unclicked!")
message_label = tk.Label(content_frame, textvariable=message)
message_label.pack()

#start button
start_button = tk.Button(content_frame, text="Start", font=("Helvetica", 30), command=start)
start_button.pack(pady=30)

video_display = tk.Label(content_frame, text="Camera is off")
video_feed = pe.PoseVideo(video_display)

#settings
settings_button = tk.Button(content_frame, text="Settings", font=("Helvetica", 30), command=settings)
settings_button.pack(pady=30)

exit_button = tk.Button(
    content_frame,
    text="Exit",
    font=("Helvetica", 30),
    command=exit_app,
)
exit_button.pack(pady=30)

root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()