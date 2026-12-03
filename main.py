import tkinter as tk
import yolo as pe
from pygame import mixer
import glob

#global variables and initialization
global master_volume
master_volume = 1


#helper fucntions
def update_volume(value):
    global master_volume
    master_volume = int(value) / 100
    mixer.music.set_volume(master_volume)
    

def play_audio(file_path):
    mixer.music.load(file_path)
    mixer.music.play()
    
    
def refresh_camera_selection(camera_dropdown, camera_selection):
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
    dance_files = glob.glob("*.json")
    if not dance_files:
        return ["none"]
    return dance_files

def play_dance():
    pass

#button functions (move to separate files later)
def start():
    for widget in root.winfo_children():
        widget.destroy()
    
    dance_label = tk.Label(root, text="Select a Dance", font=("Origami Mommy", 48))
    dance_label.pack(pady=50)
    
    dance_name = tk.StringVar()
    root_dance_select = tk.OptionMenu(root, dance_name, *find_dances())
    root_dance_select.pack(pady=20)
    
    root_dance_button = tk.Button(root, text="Select Dance", command=play_dance)
    root_dance_button.pack(pady=20)
    
    root_back_button = tk.Button(root, text="Back", command=back_to_main)
    root_back_button.pack(pady=20)

def close_window(window):
    root.attributes("-disabled", False)
    try:
        window.destroy()
    except:
        pass

def back_to_main():
    for widget in root.winfo_children():
        widget.destroy()
    
    #recreate main window content
    titleLabel = tk.Label(root, text="Just Dance Clone", font=("Origami Mommy", 48))
    titleLabel.pack(pady=50)

    messageLabel = tk.Label(root, textvariable=message)
    messageLabel.pack()

    start_button = tk.Button(root, text="Start", font=("Origami Mommy", 30), command=start)
    start_button.pack(pady=30)

    video_display = tk.Label(root, text="Camera is off")
    video_display.pack(pady=10)
    global video_feed
    video_feed = pe.PoseVideo(video_display)

    settings_button = tk.Button(root, text="Settings", font=("Origami Mommy", 30), command=settings)
    settings_button.pack(pady=30)

    exit_button = tk.Button(root, text="Exit", font=("Origami Mommy", 30), command=exit_app)
    exit_button.pack(pady=30)

def settings():
    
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
    video_feed.stop()
    root.destroy()

#Tkinter GUI

#base window
root = tk.Tk()
root.attributes("-fullscreen", True)
root.title("Just Dance Clone")
root.geometry("1200x900")
mixer.init()

scroll_frame = tk.Frame(root)
scroll_frame.pack(fill="both", expand=True)

canvas = tk.Canvas(scroll_frame, highlightthickness=0)
scrollbar = tk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
canvas.configure(yscrollcommand=scrollbar.set)
scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

content_frame = tk.Frame(canvas)
content_window = canvas.create_window((0, 0), window=content_frame, anchor="nw")

def update_scroll_region(event):
    canvas.configure(scrollregion=canvas.bbox("all"))

def resize_content(event):
    canvas.itemconfig(content_window, width=event.width)

def scroll_with_mousewheel(event):
    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

content_frame.bind("<Configure>", update_scroll_region)
canvas.bind("<Configure>", resize_content)
canvas.bind_all("<MouseWheel>", scroll_with_mousewheel)

#game title
titleLabel = tk.Label(content_frame, text="Just Dance Clone", font=("Origami Mommy", 48))
titleLabel.pack(pady=50)

#example message for button click
message = tk.StringVar()
message.set("Unclicked!")
messageLabel = tk.Label(content_frame, textvariable=message)
messageLabel.pack()

#start button
start_button = tk.Button(content_frame, text="Start", font=("Origami Mommy", 30), command=start)
start_button.pack(pady=30)

#camera preview
video_display = tk.Label(content_frame, text="Camera is off")
video_display.pack(pady=10)
video_feed = pe.PoseVideo(video_display)

#settings
settings_button = tk.Button(content_frame, text="Settings", font=("Origami Mommy", 30), command=settings)
settings_button.pack(pady=30)

#exit
exit_button = tk.Button(content_frame, text="Exit", font=("Origami Mommy", 30), command=exit_app)
exit_button.pack(pady=30)
root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()