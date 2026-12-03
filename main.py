import tkinter as tk
from ultralytics import YOLO



#button functions (move to separate files later)
def main(message):
    message.set("Button clicked!")

def settings(message):
    message.set("Settings button clicked!")
    
def exit_app():
    root.destroy()

#Tkinter GUI

#base window
root = tk.Tk()
root.title("Just Dance Clone")
root.geometry("1200x900")

#game title
titleLabel = tk.Label(root, text="Just Dance Clone", font=("assets/origa__.ttf", 48))
titleLabel.pack(pady=50)

#example message for button click
message = tk.StringVar()
message.set("Unclicked!")
messageLabel = tk.Label(root, textvariable=message)
messageLabel.pack()

#start button
start_button = tk.Button(root, text="Start", font=("assets/origa__.ttf", 30), command=lambda: main(message))
start_button.pack(pady=30)

#settings
settings_button = tk.Button(root, text="Settings", font=("assets/origa__.ttf", 30), command=lambda: settings(message))
settings_button.pack(pady=30)

#exit
exit_button = tk.Button(root, text="Exit", font=("assets/origa__.ttf", 30), command=exit_app)
exit_button.pack(pady=30)
root.mainloop()