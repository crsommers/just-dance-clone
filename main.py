import tkinter as tk
import yolo as pe

#button functions (move to separate files later)
def main(message):
    try:
        video_feed.start()
    except RuntimeError as error:
        message.set(str(error))
    else:
        message.set("Button clicked!\nVideo feed started successfully.")

def settings(message):
    message.set("Settings button clicked!")
    
def exit_app():
    video_feed.stop()
    root.destroy()

#Tkinter GUI

#base window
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
start_button = tk.Button(content_frame, text="Start", font=("Origami Mommy", 30), command=lambda: main(message))
start_button.pack(pady=30)

#camera preview
video_display = tk.Label(content_frame, text="Camera is off")
video_display.pack(pady=10)
video_feed = pe.PoseVideo(video_display)

#settings
settings_button = tk.Button(content_frame, text="Settings", font=("Origami Mommy", 30), command=lambda: settings(message))
settings_button.pack(pady=30)

#exit
exit_button = tk.Button(content_frame, text="Exit", font=("Origami Mommy", 30), command=exit_app)
exit_button.pack(pady=30)
root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()