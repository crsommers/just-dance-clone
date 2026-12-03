"""Tkinter interface and playback for body-relative dance recordings."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, simpledialog
from typing import Any

import mediapipe_pose as pe


SAVED_DANCES_PATH = pe.SAVED_DANCES_PATH


def main(message: tk.StringVar) -> None:
    try:
        video_feed.start()
    except RuntimeError as error:
        message.set(str(error))
    else:
        message.set("Video feed started successfully!")


def settings(message: tk.StringVar) -> None:
    message.set("Settings button clicked!")


def exit_app() -> None:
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


def play_dance() -> None:
    """Prompt for a saved dance and replay its recorded body-relative pose."""
    dance_name = simpledialog.askstring(
        "Play Dance",
        "Enter the name of the dance:",
        parent=root,
    )
    if not dance_name:
        return

    if Path(dance_name).name != dance_name:
        messagebox.showerror("Invalid name", "Enter a dance name, not a file path.", parent=root)
        return

    dance_path = SAVED_DANCES_PATH / f"{dance_name}.json"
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

    max_people = 1
    for frame in frames:
        if isinstance(frame, dict) and isinstance(frame.get("people"), list):
            max_people = max(max_people, len(frame["people"]))

    playback_window = tk.Toplevel(root)
    playback_window.geometry("900x700")
    playback_window.configure(bg="black")

    playback_canvas = tk.Canvas(playback_window, bg="black", highlightthickness=0)
    playback_canvas.pack(fill="both", expand=True)

    frame_index = 0
    animation_id: str | None = None
    closed = False
    countdown_end = (
        time.perf_counter() + pe.PREPARATION_COUNTDOWN_SECONDS
    )

    def animate() -> None:
        nonlocal frame_index, animation_id, countdown_end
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

        playback_canvas.delete("all")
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
            _draw_person(
                playback_canvas,
                points,
                slot_width * (person_index + 0.5),
                hip_y,
                unit,
            )
            drew_person = True

        if not drew_person:
            playback_canvas.create_text(
                canvas_width / 2,
                canvas_height / 2,
                text="Pose not detected",
                fill="gray",
                font=("Arial", 18),
            )

        frame_index = (frame_index + 1) % len(frames)
        duration_ms = frame_data.get("duration_ms", 33)
        if not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms):
            duration_ms = 33
        duration_ms = max(10, min(1000, int(duration_ms)))
        animation_id = playback_window.after(duration_ms, animate)

    def close_playback() -> None:
        nonlocal animation_id, closed
        closed = True
        if animation_id is not None:
            try:
                playback_window.after_cancel(animation_id)
            except tk.TclError:
                pass
            animation_id = None
        if playback_window.winfo_exists():
            playback_window.destroy()

    playback_window.protocol("WM_DELETE_WINDOW", close_playback)
    animation_id = playback_window.after(0, animate)


# --------------------------------------------------
# Tkinter GUI
# --------------------------------------------------

root = tk.Tk()
root.title("Just Dance Clone")
root.geometry("1200x900")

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
    canvas.configure(scrollregion=canvas.bbox("all"))


def resize_content(event: tk.Event) -> None:
    canvas.itemconfig(content_window, width=event.width)


def scroll_with_mousewheel(event: tk.Event) -> None:
    units = int(-event.delta / 120)
    if units == 0 and event.delta != 0:
        units = -1 if event.delta > 0 else 1
    canvas.yview_scroll(units, "units")


content_frame.bind("<Configure>", update_scroll_region)
canvas.bind("<Configure>", resize_content)
canvas.bind_all("<MouseWheel>", scroll_with_mousewheel)

# Middle-click plays a dance; right-click starts/stops recording.
root.bind_all("<Button-2>", lambda event: play_dance())
root.bind_all("<Button-3>", lambda event: video_feed.toggle_recording())

title_label = tk.Label(content_frame, text="Just Dance Clone", font=("Origami Mommy", 48))
title_label.pack(pady=50)

message = tk.StringVar(value="Unclicked!")
message_label = tk.Label(content_frame, textvariable=message)
message_label.pack()

start_button = tk.Button(
    content_frame,
    text="Start",
    font=("Origami Mommy", 30),
    command=lambda: main(message),
)
start_button.pack(pady=30)

video_display = tk.Label(content_frame, text="Camera is off")
video_display.pack(pady=10)
video_feed = pe.PoseVideo(video_display)

settings_button = tk.Button(
    content_frame,
    text="Settings",
    font=("Origami Mommy", 30),
    command=lambda: settings(message),
)
settings_button.pack(pady=30)

exit_button = tk.Button(
    content_frame,
    text="Exit",
    font=("Origami Mommy", 30),
    command=exit_app,
)
exit_button.pack(pady=30)

root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()