"""Tkinter GUI for the tiny attention model.

Pick a continent, then click colors to build a sequence. The right panel shows
the model's next-token probabilities; the bottom row shows how much attention the
last token pays to each earlier token. "Auto-complete" greedily follows the model.
"""
import tkinter as tk

from attention_model import TinyAttention

COLORS = {"red": "#d62828", "orange": "#f77f00", "yellow": "#fcbf49", "green": "#2a9d8f",
          "blue": "#1d4ed8", "white": "#f5f5f5", "black": "#111111", "END": "#888888"}
CONT = "#6b5bd6"


class App:
    def __init__(self, root):
        self.m = TinyAttention()
        self.seq = []
        root.title("Tiny Attention: Flag Color Predictor")
        root.configure(bg="#fafafa", padx=14, pady=14)

        i = self.m.info
        tk.Label(root, bg="#fafafa", fg="#555",
                 text=f"{i['params']} params · train acc {i['acc']} · loss {i['loss']} · {i['examples']} examples"
                 ).pack(anchor="w")

        row = tk.Frame(root, bg="#fafafa"); row.pack(anchor="w", pady=(10, 2))
        tk.Label(row, text="Start:", bg="#fafafa", width=7, anchor="w").pack(side="left")
        for c in self.m.starts:
            tk.Button(row, text=c, width=9, command=lambda c=c: self.start(c)).pack(side="left", padx=2)

        row = tk.Frame(root, bg="#fafafa"); row.pack(anchor="w", pady=2)
        tk.Label(row, text="Add:", bg="#fafafa", width=7, anchor="w").pack(side="left")
        self.color_btns = []
        for c in self.m.outputs[:-1]:
            b = tk.Button(row, text=c, width=7, command=lambda c=c: self.add(c))
            b.pack(side="left", padx=2); self.color_btns.append(b)

        row = tk.Frame(root, bg="#fafafa"); row.pack(anchor="w", pady=(2, 10))
        tk.Label(row, text="", bg="#fafafa", width=7).pack(side="left")
        for txt, fn in (("Undo", self.undo), ("Accept top guess", self.accept),
                        ("Auto-complete", self.auto), ("Clear", self.clear)):
            tk.Button(row, text=txt, command=fn).pack(side="left", padx=2)

        self.cv = tk.Canvas(root, width=760, height=360, bg="white", highlightthickness=1,
                            highlightbackground="#ddd")
        self.cv.pack()
        self.draw()

    # ---- actions ----
    def start(self, c): self.seq = [c]; self.draw()
    def clear(self): self.seq = []; self.draw()
    def undo(self): self.seq = self.seq[:-1]; self.draw()

    def add(self, c):
        if self.seq and len(self.seq) < self.m.max_len:
            self.seq.append(c); self.draw()

    def accept(self):
        if self.seq and len(self.seq) < self.m.max_len:
            nxt = self.m.predict(self.seq)
            if nxt != "END":
                self.seq.append(nxt)
            self.draw()

    def auto(self):
        if self.seq:
            while len(self.seq) < self.m.max_len and self.m.predict(self.seq) != "END":
                self.seq.append(self.m.predict(self.seq))
            self.draw()

    # ---- drawing ----
    def draw(self):
        cv = self.cv; cv.delete("all")
        full = len(self.seq) >= self.m.max_len
        for b in self.color_btns:
            b.config(state="normal" if self.seq and not full else "disabled")

        cv.create_text(20, 20, anchor="w", font=("Helvetica", 13, "bold"), text="Sequence")
        if not self.seq:
            cv.create_text(20, 60, anchor="w", fill="#888", text="Pick a continent to begin.")
            return

        # sequence chips + attention bars under them
        p, att = self.m.forward(self.seq)
        x = 20
        for tok, a in zip(self.seq, att):
            fill = COLORS.get(tok, CONT)
            fg = "black" if tok in ("white", "yellow") else "white"
            cv.create_rectangle(x, 40, x + 70, 80, fill=fill, outline="#999")
            cv.create_text(x + 35, 60, text=tok, fill=fg, font=("Helvetica", 10, "bold"))
            h = 90 * a
            cv.create_rectangle(x + 20, 190 - h, x + 50, 190, fill="#f4a261", outline="")
            cv.create_text(x + 35, 200, text=f"{a:.2f}", font=("Helvetica", 9))
            x += 78
        cv.create_text(20, 225, anchor="w", fill="#555", font=("Helvetica", 10),
                       text="↑ attention from the last token to each position")

        # next-token probabilities
        px = 520
        title = "Max length reached" if full else "Next-token probabilities"
        cv.create_text(px, 20, anchor="w", font=("Helvetica", 13, "bold"), text=title)
        best = int(p.argmax())
        for i, (tok, pr) in enumerate(zip(self.m.outputs, p)):
            y = 45 + i * 34
            cv.create_text(px, y + 10, anchor="w", text=tok, font=("Helvetica", 10, "bold" if i == best else "normal"))
            cv.create_rectangle(px + 55, y, px + 205, y + 20, fill="#f0f0f0", outline="")
            cv.create_rectangle(px + 55, y, px + 55 + 150 * pr, y + 20, fill=COLORS[tok], outline="#999")
            cv.create_text(px + 212, y + 10, anchor="w", text=f"{pr:.0%}", font=("Helvetica", 9))

        guess = self.m.outputs[best]
        cv.create_text(20, 260, anchor="w", font=("Helvetica", 12),
                       text=f"Model's guess for next item:  {guess}  ({p[best]:.0%})")
        cv.create_text(20, 290, anchor="w", font=("Helvetica", 10), fill="#555",
                       text=f"Greedy completion from {self.seq[0]}:  " + " → ".join(self.m.generate(self.seq[0])))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
