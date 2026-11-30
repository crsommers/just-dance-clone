import tkinter as tk


def main(message):
    message.set("Button clicked!")


#Tkinter GUI
root = tk.Tk()
root.title("Just Dance Clone")
root.geometry("1200x900")
message = tk.StringVar()
message.set("Unclicked!")
messageLabel = tk.Label(root, textvariable=message)
messageLabel.pack()
button = tk.Button(root, text="Start", command=lambda: main(message))
button.pack()
root.mainloop()