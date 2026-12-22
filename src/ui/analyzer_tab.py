import queue
import threading
from tkinter import filedialog, messagebox
import customtkinter as ctk
from .. import analyzer, theme

PARAMS = [
    ("Pad before (s)", "pad_before"), ("Pad after (s)", "pad_after"),
    ("Min duration (s)", "min_duration"), ("Entry confidence", "conf_entry"),
    ("Exit confidence", "conf_exit"), ("Max gap (s)", "max_gap"),
    ("Min frequency (Hz)", "min_hz"), ("Max frequency (Hz)", "max_hz"),
    ("High-pass (Hz; 0=off)", "analysis_highpass_hz"), ("Min RMS (dBFS)", "min_rms_db"),
    ("Min voiced time (s)", "min_voiced_duration"), ("Min voiced fraction", "min_voiced_fraction"),
    ("Pitch split (cents)", "pitch_split_cents"), ("Split hold (s)", "pitch_split_hold"),
    ("Stable tolerance (cents)", "stable_tolerance_cents"), ("Min stable fraction", "min_stable_fraction"),
    ("Max pitch MAD (cents)", "max_pitch_mad_cents"), ("Periodicity (0=off)", "min_periodicity"),
] #all i could think off i dont think the user would want to cahnge anything else

#self explanatory file name no?
class AnalyzerTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, corner_radius=0, fg_color=theme.BG_COLOR)
        self.messages = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = self.failure = None
        self.poll_id = self.after(100, self.poll)
        self.build_ui()

    def build_ui(self):
        self.grid_rowconfigure(4, weight=1)
        self.grid_columnconfigure(0, weight=1)
        font = ctk.CTkFont(theme.FONT_FAMILY_BODY, 11)
        text = dict(font=font, text_color=theme.TEXT_COLOR)
        panel = dict(corner_radius=0, border_width=1, border_color=theme.BORDER_COLOR)
        button = dict(corner_radius=0, fg_color=theme.BG_COLOR, hover_color=theme.HOVER_BG,
                      text_color=theme.TEXT_COLOR, border_width=1, border_color=theme.INPUT_BORDER)

        ctk.CTkLabel(self, text="Database Analyzer", text_color=theme.TEXT_COLOR,
                     font=ctk.CTkFont(theme.FONT_FAMILY_HEADER, 24, "bold")
                     ).grid(row=0, column=0, padx=20, pady=(15, 5), sticky="w")
        ctk.CTkLabel(self, justify="left", anchor="w", **text,
                     text="Play with whatever parameter configuration works with a single file first maybe"
                     ).grid(row=1, column=0, padx=20, pady=(0, 10), sticky="ew")

        params = ctk.CTkFrame(self, fg_color=theme.PANEL_BG, **panel)
        params.grid(row=2, column=0, padx=20, pady=5, sticky="ew")
        params.grid_columnconfigure((1, 3, 5), weight=1)
        self.entries = {}
        for index, (label, key) in enumerate(PARAMS):
            row, column = index // 3, index % 3 * 2
            ctk.CTkLabel(params, text=f"{label}:", **text).grid(row=row, column=column, padx=(10, 2), pady=5, sticky="e")
            entry = ctk.CTkEntry(params, width=75, corner_radius=0, fg_color=theme.BG_COLOR,
                                 border_color=theme.INPUT_BORDER, text_color=theme.TEXT_COLOR)
            entry.insert(0, str(analyzer.DEFAULT_CONFIG[key]))
            entry.grid(row=row, column=column + 1, padx=(0, 10), pady=5, sticky="ew")
            self.entries[key] = entry
        self.recursive = ctk.BooleanVar(value=analyzer.DEFAULT_CONFIG["recursive"])
        checkbox = ctk.CTkCheckBox(params, text="Include subdirectories", variable=self.recursive, **text)
        checkbox.grid(row=(len(PARAMS) + 2) // 3, column=0, columnspan=6, padx=10, pady=(8, 10), sticky="w")

        actions = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        actions.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        scan = ctk.CTkButton(actions, text="Scan Input Directory", command=self.start_scan, corner_radius=0,
                             fg_color=theme.PRIMARY_BTN_BG, hover_color=theme.PRIMARY_BTN_HOVER,
                             font=ctk.CTkFont(theme.FONT_FAMILY_BODY, 12))
        self.stop_button = ctk.CTkButton(actions, text="Stop After Current File", command=self.stop_scan,
                                         state="disabled", **button)
        reset = ctk.CTkButton(actions, text="Reset DB", command=self.reset_library, **button)
        scan.pack(side="left", padx=(0, 10))
        self.stop_button.pack(side="left", padx=(0, 10))
        reset.pack(side="left")
        self.locked_while_scanning = [scan, reset, checkbox, *self.entries.values()]

        self.output = ctk.CTkTextbox(self, width=650, height=280, fg_color=theme.BG_COLOR,
                                     text_color=theme.TEXT_COLOR, **panel)
        self.output.grid(row=4, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.write("Ready!")

    def write(self, message):
        self.output.insert("end", f"{message}\n")
        self.output.see("end")

    def read_config(self):
        config = {"recursive": self.recursive.get()}
        for label, key in PARAMS:
            value = self.entries[key].get()
            try:
                config[key] = float(value)
            except ValueError:
                raise ValueError(f"'{label.lower()}' needs a number, but it says '{value}'") from None
        return analyzer.validate_config(config)

    def set_scanning(self, scanning):
        for widget in self.locked_while_scanning:
            widget.configure(state="disabled" if scanning else "normal")
        self.stop_button.configure(state="normal" if scanning else "disabled")

    def start_scan(self):
        try:
            config = self.read_config()
        except ValueError as error:
            messagebox.showerror("check your settings!!!!!!!!", f"one of your settings won't work:\n\n{str(error).lower()}", parent=self)
            return
        folder = filedialog.askdirectory(parent=self, title="Select audio directory")
        if not folder:
            return
        self.stop_event.clear()
        self.failure = None
        self.write(f"\n----- Running Pipeline: {folder}-----")
        worker = threading.Thread(target=self.scan, args=(folder, config), daemon=True)
        worker.start()
        self.worker = worker
        self.set_scanning(True)

    def scan(self, folder, config):
        try:
            analyzer.analyze_directory(folder, config, self.messages.put, self.stop_event)
        except Exception as error:
            self.failure = error

    def stop_scan(self):
        self.stop_event.set()
        self.stop_button.configure(state="disabled")
        self.write("Stop requested. The current file will finish first.")

    def poll(self):
        self.poll_id = self.after(100, self.poll)
        #check this before reading, so it doesnt miss anything
        finished = self.worker and not self.worker.is_alive()
        for _ in range(min(self.messages.qsize(), 200)):
            self.write(self.messages.get())
        if not finished:
            return
        self.worker = None
        self.set_scanning(False)
        if self.failure:
            messagebox.showerror("the scan crashed", "the scan gave up before it could finish "
                                 f"heres what went wrong:\n\n{str(self.failure).lower()}", parent=self)

    def reset_library(self):
        if not messagebox.askyesno("Clear the snippet library?",
                                   "Delete all database rows and generated snippet WAVs?\n\n"
                                   "Changing analyzer settings does not require a reset.\n"
                                   "Back up anything you want to keep before continuing.", parent=self):
            return
        try:
            warnings = analyzer.reset_database()
        except Exception as error:
            messagebox.showerror("reset failed", "couldn't reset your library. "
                                 f"heres what went wrong:\n\n{str(error).lower()}", parent=self)
            return
        self.write("\n[RESET] Database rows cleared.")
        if warnings:
            details = "\n".join(map(str, warnings[:10])).lower()
            messagebox.showwarning("some files survived", f"your database is cleared, but we hit {len(warnings)} "
                                   f"problem(s) deleting the generated files:\n\n{details}", parent=self)
        else:
            self.write("[RESET] generated snippet assets cleared.")

    def destroy(self):
        self.stop_event.set()
        self.after_cancel(self.poll_id)
        super().destroy()