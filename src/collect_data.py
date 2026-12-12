import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageDraw

SAMPLES_PER_CLASS = 40
CANVAS_SIZE = 280
BRUSH_SIZE = 8

CLASSES = [
    {"id": 0, "label": "A",         "glyph": "\u2C00"},
    {"id": 1, "label": "B",         "glyph": "\u2C01"},
    {"id": 2, "label": "V",         "glyph": "\u2C02"},
    {"id": 3, "label": "G",         "glyph": "\u2C03"},
    {"id": 4, "label": "D",         "glyph": "\u2C04"},
    {"id": 5, "label": "E",         "glyph": "\u2C05"},
    {"id": 6, "label": "ZH",        "glyph": "\u2C06"},
    {"id": 7, "label": "DZ",        "glyph": "\u2C07"},
    {"id": 8, "label": "Z",         "glyph": "\u2C08"},
    {"id": 9, "label": "I",         "glyph": "\u2C09"},
    {"id": 10, "label": "I_PLAIN",  "glyph": "\u2C0B"},
    {"id": 11, "label": "DJERVI",   "glyph": "\u2C0C"},
    {"id": 12, "label": "K",        "glyph": "\u2C0D"},
    {"id": 13, "label": "L",        "glyph": "\u2C0E"},
    {"id": 14, "label": "M",        "glyph": "\u2C0F"},
    {"id": 15, "label": "N",        "glyph": "\u2C10"},
    {"id": 16, "label": "O",        "glyph": "\u2C11"},
    {"id": 17, "label": "P",        "glyph": "\u2C12"},
    {"id": 18, "label": "R",        "glyph": "\u2C13"},
    {"id": 19, "label": "S",        "glyph": "\u2C14"},
    {"id": 20, "label": "T",        "glyph": "\u2C15"},
    {"id": 21, "label": "U",        "glyph": "\u2C16"},
    {"id": 22, "label": "F",        "glyph": "\u2C17"},
    {"id": 23, "label": "H",        "glyph": "\u2C18"},
    {"id": 24, "label": "OMEGA",    "glyph": "\u2C19"},
    {"id": 25, "label": "SHTA",     "glyph": "\u2C1B"},
    {"id": 26, "label": "TSI",      "glyph": "\u2C1C"},
    {"id": 27, "label": "CHRIVI",   "glyph": "\u2C1D"},
    {"id": 28, "label": "SHA",      "glyph": "\u2C1E"},
    {"id": 29, "label": "YERU",     "glyph": "\u2C1F"},
    {"id": 30, "label": "YATI",     "glyph": "\u2C21"},
    {"id": 31, "label": "YU",       "glyph": "\u2C23"},






]


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

class DataCollector:

    def __init__(self, root):

        self.root = root
        self.root.title("Data Collection")
        self.root.geometry("650x620")
        self.root.resizable(False, False)

        self.current_class = 0

        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            255
        )

        self.draw = ImageDraw.Draw(self.image)
        self.has_strokes = False

        self.last_x = None
        self.last_y = None

        self.create_directories()
        self.create_interface()
        self.update_interface()


    def create_directories(self):

        for character in CLASSES:

            folder = (
                DATA_DIR /
                f"{character['id']}_{character['label']}"
            )

            folder.mkdir(parents=True, exist_ok=True)

    def create_interface(self):

        header = tk.Label(
            self.root,
            text="GLAGOLITICA",
            font=("Arial", 24, "bold")
        )

        header.pack(pady=(15, 0))

        subtitle = tk.Label(
            self.root,
            text="HANDWRITTEN CHARACTER DATA COLLECTION",
            font=("Arial", 9)
        )

        subtitle.pack(pady=(0, 15))

        self.character_label = tk.Label(
            self.root,
            font=("Arial", 16, "bold")
        )

        self.character_label.pack()

        self.glyph_label = tk.Label(
            self.root,
            font=("Segoe UI Historic", 48)
        )

        self.glyph_label.pack(pady=5)

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white",
            cursor="pencil",
            highlightthickness=1,
            highlightbackground="#999999"
        )

        self.canvas.pack(pady=10)

        self.canvas.bind(
            "<Button-1>",
            self.start_drawing
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.draw_character
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.stop_drawing
        )

        self.progress_label = tk.Label(
            self.root,
            font=("Arial", 11)
        )

        self.progress_label.pack(pady=5)

        self.total_label = tk.Label(
            self.root,
            font=("Arial", 9),
            fg="gray"
        )

        self.total_label.pack()

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=15)

        tk.Button(
            button_frame,
            text="Clear",
            width=14,
            command=self.clear_canvas
        ).grid(row=0, column=0, padx=5)

        tk.Button(
            button_frame,
            text="Save Sample",
            width=18,
            bg="#286b45",
            fg="white",
            command=self.save_sample
        ).grid(row=0, column=1, padx=5)

        tk.Button(
            button_frame,
            text="Next Character",
            width=16,
            command=self.next_class
        ).grid(row=0, column=2, padx=5)

        self.status_label = tk.Label(
            self.root,
            text="Draw the character and click Save Sample.",
            font=("Arial", 9),
            fg="gray"
        )

        self.status_label.pack(pady=5)

    def start_drawing(self, event):

        self.has_strokes = True

        self.last_x = event.x
        self.last_y = event.y

        self.canvas.create_oval(
            event.x - BRUSH_SIZE // 2,
            event.y - BRUSH_SIZE // 2,
            event.x + BRUSH_SIZE // 2,
            event.y + BRUSH_SIZE // 2,
            fill="black",
            outline="black"
        )

        self.draw.ellipse(
            (
                event.x - BRUSH_SIZE // 2,
                event.y - BRUSH_SIZE // 2,
                event.x + BRUSH_SIZE // 2,
                event.y + BRUSH_SIZE // 2
            ),
            fill=0
        )

    def draw_character(self, event):

        if self.last_x is not None:

            self.canvas.create_line(
                self.last_x,
                self.last_y,
                event.x,
                event.y,
                fill="black",
                width=BRUSH_SIZE,
                capstyle=tk.ROUND,
                smooth=True
            )

            self.draw.line(
                (
                    self.last_x,
                    self.last_y,
                    event.x,
                    event.y
                ),
                fill=0,
                width=BRUSH_SIZE
            )

            radius = BRUSH_SIZE // 2

            self.draw.ellipse(
                (
                    event.x - radius,
                    event.y - radius,
                    event.x + radius,
                    event.y + radius
                ),
                fill=0
            )

        self.last_x = event.x
        self.last_y = event.y

    def stop_drawing(self, event):

        self.last_x = None
        self.last_y = None

    def get_current_folder(self):

        character = CLASSES[self.current_class]

        return (
            DATA_DIR /
            f"{character['id']}_{character['label']}"
        )

    def get_sample_count(self):

        folder = self.get_current_folder()

        return len(list(folder.glob("*.png")))

    def clear_canvas(self):

        self.has_strokes = False

        self.canvas.delete("all")

        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            255
        )

        self.draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None

        self.status_label.config(
            text="Canvas cleared.",
            fg="gray"
        )

    def save_sample(self):

        if not self.has_strokes:
            messagebox.showwarning(
                "Empty canvas",
                "Draw a character before saving."
            )
            return

        count = self.get_sample_count()

        if count >= SAMPLES_PER_CLASS:
            messagebox.showinfo(
                "Limit reached",
                "All samples for this character have been collected."
            )
            return

        folder = self.get_current_folder()

        filename = f"sample_{count + 1:03d}.png"

        output_path = folder / filename

        self.image.save(output_path)

        self.status_label.config(
            text=f"Saved: {filename}",
            fg="green"
        )

        self.clear_canvas()
        self.update_interface()

        if self.get_sample_count() >= SAMPLES_PER_CLASS:
            messagebox.showinfo(
                "Character completed",
                "All 15 samples collected! Move to the next character."
            )

    def next_class(self):

        if self.current_class < len(CLASSES) - 1:

            self.current_class += 1

            self.clear_canvas()
            self.update_interface()

        else:

            messagebox.showinfo(
                "Dataset collection",
                "You have reached the last character!"
            )

    def update_interface(self):

        character = CLASSES[self.current_class]

        count = self.get_sample_count()

        total = sum(
            len(list(
                (
                    DATA_DIR /
                    f"{c['id']}_{c['label']}"
                ).glob("*.png")
            ))
            for c in CLASSES
        )

        self.character_label.config(
            text=f"Character: {character['label']} "
                 f"(Class {character['id']})"
        )

        self.glyph_label.config(
            text=character["glyph"]
        )

        self.progress_label.config(
            text=f"Samples: {count}/{SAMPLES_PER_CLASS}"
        )

        self.total_label.config(
            text=f"Total collected: {total}/"
                 f"{len(CLASSES) * SAMPLES_PER_CLASS}"
        )


if __name__ == "__main__":

    root = tk.Tk()

    app = DataCollector(root)

    root.mainloop()
