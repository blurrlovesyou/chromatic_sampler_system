import os
import queue
import threading
from functools import lru_cache
from tkinter import Canvas, ttk
import customtkinter as ctk
import librosa
import numpy as np
import soundfile as sf
from PIL import Image, ImageTk
from scipy.signal import resample_poly, welch
from .. import database, theme

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MIN_NOTE, MAX_NOTE = 21, 108  #A0 to C8 the basic piano range
PITCH_LOW, PITCH_HIGH = MIN_NOTE - 0.5, MAX_NOTE + 0.5
ANALYSIS_SR = 22050
MAX_SLICE_SECONDS = 120
MAX_SLICE_BYTES = 64 * 1024 * 1024
PALETTE = np.column_stack([
    np.interp(np.arange(256), (0, 35, 85, 140, 195, 235, 255), channel)
    for channel in zip((5, 8, 15), (22, 18, 52), (79, 31, 128), (29, 127, 186),
                       (42, 213, 192), (247, 222, 103), (255, 252, 239))
]).astype(np.uint8)


def midi_to_note_name(midi):
    if midi is None:
        return "N/A"
    midi = int(midi)
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1} ({midi})"

def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12)

def resample_audio(data, source_sr, target_sr):
    return np.ascontiguousarray(resample_poly(data, target_sr, source_sr, axis=0), dtype=np.float32)

def audio_path(record):
    #the original file if it's still around, otherwise the saved snippet
    return record[5] if record[5] and os.path.isfile(record[5]) else record[1]


def load_audio_slice(record, pad_front, pad_back):
    path = audio_path(record)
    #a saved snippet starts with its own padding, not at the source timestamp
    start = float(record[8] if path == record[5] else record[6] or 0)
    with sf.SoundFile(path) as file:
        sr = file.samplerate
        first = int(max(0, start - pad_front) * sr)
        last = min(len(file), int((start + float(record[9]) + pad_back) * sr))
        limit = min(MAX_SLICE_SECONDS * sr, MAX_SLICE_BYTES // (file.channels * 4))
        if not 0 < last - first <= limit:
            raise ValueError("there's either nothing to preview or way too much of it")
        file.seek(first)
        data = file.read(last - first, dtype="float32", always_2d=True)
    #always stereo, mono just gets simply doulbed
    return np.ascontiguousarray(np.nan_to_num(data[:, [0, min(1, data.shape[1] - 1)]], posinf=0, neginf=0)), sr


def spectrum(data, sr):
    size = min(65536, len(data))
    frequencies, power = welch(data, fs=sr, nperseg=size, noverlap=size // 2, detrend=False, scaling="spectrum", axis=0)
    keep = (frequencies >= midi_to_hz(PITCH_LOW)) & (frequencies <= midi_to_hz(PITCH_HIGH))
    # average the power of both channels, a full scale sine lands around 0 db
    db = 10 * np.log10(np.maximum(2 * power[keep].mean(axis=1), 1e-12))
    return {"mode": "Spectrum", "pitches": 69 + 12 * np.log2(frequencies[keep] / 440), "db": db}


def spectrogram(data, sr, bins_per_octave):
    audio = resample_audio(data, sr, ANALYSIS_SR)
    # roughly 1200 columns at most, in steps of 256 to keep the cqt happy
    hop = int(np.ceil(max(256, np.ceil(len(audio) / 1200)) / 256)) * 256
    cqt = librosa.cqt(audio.T, sr=ANALYSIS_SR, hop_length=hop, fmin=midi_to_hz(MIN_NOTE), n_bins=(MAX_NOTE - MIN_NOTE) * bins_per_octave // 12 + 1, bins_per_octave=bins_per_octave, tuning=0.0, pad_mode="constant")
    power = (np.abs(cqt) ** 2).mean(axis=0)
    times = np.arange(power.shape[1]) * hop / ANALYSIS_SR
    inside = times <= len(data) / sr
    power = power[:, inside]
    db = 10 * np.log10(np.maximum(power / max(power.max(), 1e-16), 1e-12))
    return {"mode": "Spectrogram", "db": db, "times": times[inside],
            "bins_per_octave": bins_per_octave, "hop_seconds": hop / ANALYSIS_SR}


@lru_cache(maxsize=2)
def cached_audio(record, front, back, output_sr, stamp):
    # stamp isn't used in here, it's only there so an edited file gets reloaded
    data, sr = load_audio_slice(record, front, back)
    return data, sr, resample_audio(data, sr, output_sr)


@lru_cache(maxsize=4)
def cached_analysis(key, mode, bins_per_octave):
    data, sr, _ = cached_audio(*key)
    return spectrum(data, sr) if mode == "Spectrum" else spectrogram(data, sr, bins_per_octave)


class VisualizerTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, corner_radius=0, fg_color=theme.BG_COLOR)
        self.audio = self.winfo_toplevel().audio
        self.record = self.result = self.playback = self.photo = None
        self.play_when_ready = False
        self.token = 0
        self.records, self.timers = {}, {}
        self.jobs, self.results = queue.Queue(), queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1, minsize=90)
        self.grid_rowconfigure(3, weight=2, minsize=150)
        ctk.CTkLabel(self, text="Snippet Browser & Spectrum Visualizer", text_color=theme.TEXT_COLOR,
                     font=ctk.CTkFont(theme.FONT_FAMILY_HEADER, 22, "bold")).grid(row=0, column=0, padx=20, pady=(12, 3), sticky="w")
        self.build_controls()
        self.build_table()
        self.build_visualizer()
        self.refresh_table()
        self.poll()

    def build_controls(self):
        panel = ctk.CTkFrame(self, fg_color=theme.PANEL_BG, corner_radius=0,
                             border_width=1, border_color=theme.BORDER_COLOR)
        panel.grid(row=1, column=0, padx=20, pady=4, sticky="ew")
        panel.grid_columnconfigure(0, weight=1)
        top, bottom = ctk.CTkFrame(panel, fg_color="transparent"), ctk.CTkFrame(panel, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(5, 2))
        bottom.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 5))

        def label(parent, text):
            ctk.CTkLabel(parent, text=text).pack(side="left")

        def entry(width, **options):
            return ctk.CTkEntry(top, width=width, corner_radius=0, fg_color=theme.BG_COLOR,
                                border_color=theme.INPUT_BORDER, text_color=theme.TEXT_COLOR, **options)

        def button(text, command, width):
            return ctk.CTkButton(top, text=text, command=command, width=width, height=26, corner_radius=0,
                                 fg_color=theme.BG_COLOR, hover_color=theme.HOVER_BG, border_width=1,
                                 text_color=theme.TEXT_COLOR, border_color=theme.INPUT_BORDER)

        label(top, "Filter:")
        self.search = entry(160, placeholder_text="Search...")
        self.search.pack(side="left", padx=(4, 12))
        self.search.bind("<KeyRelease>", lambda event: self.schedule("search", 220, self.refresh_table))
        pads = []
        for text in ("Pad front (s):", "Pad back (s):"):
            label(top, text)
            pads.append(entry(55))
            pads[-1].insert(0, "0.0")
            pads[-1].pack(side="left", padx=(4, 10))
            pads[-1].bind("<KeyRelease>", self.on_pad_edit)
        self.pad_front, self.pad_back = pads
        button("▶ Play", self.play_audio, 70).pack(side="right", padx=(5, 0))
        button("■ Stop", self.stop_audio, 65).pack(side="right")

        label(bottom, "View:")
        self.view = ctk.CTkSegmentedButton(
            bottom, values=["Spectrum", "Spectrogram"], command=lambda _: self.analyze(), corner_radius=0,
            fg_color=theme.BG_COLOR, selected_color=theme.PRIMARY_BTN_BG, selected_hover_color=theme.HOVER_BG,
            unselected_color=theme.BG_COLOR, text_color=theme.TEXT_COLOR)
        self.view.set("Spectrum")
        self.view.pack(side="left", padx=(4, 12))
        label(bottom, "CQT resolution:")
        self.resolution = ctk.CTkOptionMenu(
            bottom, values=["Low (12)", "Med (24)", "High (36)", "Ultra (48)"], width=110, height=26,
            corner_radius=0, fg_color=theme.BG_COLOR, button_color=theme.BORDER_COLOR,
            button_hover_color=theme.HOVER_BG, text_color=theme.TEXT_COLOR, dropdown_fg_color=theme.BG_COLOR,
            dropdown_text_color=theme.TEXT_COLOR,
            command=lambda _: self.view.get() == "Spectrogram" and self.analyze())
        self.resolution.set("Med (24)")
        self.resolution.pack(side="left", padx=(4, 12))
        label(bottom, "Brightness:")
        self.brightness = ctk.CTkSlider(bottom, from_=-30, to=30, number_of_steps=60, width=100,
                                        command=lambda _: self.schedule("render", 25, self.render))
        self.brightness.set(0)
        self.brightness.pack(side="left", padx=5)
        self.progress = ctk.CTkProgressBar(
            bottom, width=85, height=10, mode="indeterminate", corner_radius=0,
            fg_color=theme.BORDER_COLOR, progress_color=theme.PRIMARY_BTN_BG)
        self.progress.set(0)
        self.progress.pack(side="right", padx=5)

    def build_table(self):
        frame = ctk.CTkFrame(self, corner_radius=0, fg_color=theme.BG_COLOR)
        frame.grid(row=2, column=0, padx=20, pady=4, sticky="nsew")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)
        style = ttk.Style(self)         #its own style name so other tables stay untouched
        style.configure("Snippet.Treeview", background=theme.BG_COLOR, foreground=theme.TEXT_COLOR,
                        fieldbackground=theme.BG_COLOR, rowheight=22, font=("Arial", 9))
        style.configure("Snippet.Treeview.Heading", font=("Arial", 9, "bold"))
        style.map("Snippet.Treeview", background=[("selected", theme.BORDER_COLOR)],
                  foreground=[("selected", theme.TEXT_COLOR)])

        columns = {"id": ("ID", 45), "note": ("Primary Note", 115), "cents": ("Cents Dev", 85),
                   "dur": ("Duration (s)", 90), "start": ("Start Time (s)", 100), "source": ("Source File", 280)}
        self.tree = ttk.Treeview(frame, columns=list(columns), show="headings", selectmode="browse", style="Snippet.Treeview", height=5)
        for name, (heading, width) in columns.items():
            self.tree.heading(name, text=heading)
            self.tree.column(name, width=width, minwidth=40, stretch=name == "source", anchor="w" if name == "source" else "center")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

    def build_visualizer(self):
        frame = ctk.CTkFrame(self, fg_color=theme.PANEL_BG, corner_radius=0,
                             border_width=1, border_color=theme.BORDER_COLOR)
        frame.grid(row=3, column=0, padx=20, pady=(4, 10), sticky="nsew")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        self.canvas = Canvas(frame, bg="#080d16", highlightthickness=0, height=200)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda event: self.schedule("render", 60, self.render))
        self.status = ctk.CTkLabel(frame, text="Select a snippet to analyze.", anchor="w",
                                   height=20, font=ctk.CTkFont(size=11))
        self.status.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 3))

    def schedule(self, name, delay, callback):
        #restarts the timer if it's already ticking, so typing doesn't spam work
        if name in self.timers:
            self.after_cancel(self.timers[name])
        self.timers[name] = self.after(delay, callback)

    def refresh_table(self):
        try:
            records = database.fetch_snippets(self.search.get().strip())
        except Exception:
            return  #a broken database shouldnt stop the app from opening
        self.tree.delete(*self.tree.get_children())
        self.records = {str(record[0]): tuple(record) for record in records}
        for key, record in self.records.items():
            self.tree.insert("", "end", iid=key, values=(
                record[0], midi_to_note_name(record[2]), record[3], record[9], record[8],
                os.path.basename(record[5] or record[1] or "")))
        previous = self.record
        self.record = self.records.get(str(previous[0])) if previous else None
        if self.record:
            self.tree.selection_set(str(self.record[0]))
        if self.record != previous:
            self.analyze()

    def on_select(self, event):
        selection = self.tree.selection()
        if selection and self.records[selection[0]] != self.record:
            self.record = self.records[selection[0]]
            self.analyze()

    def pad_values(self):
        def read(entry):
            try:
                return min(30.0, max(0.0, float(entry.get())))
            except ValueError:
                return 0.0  #half typed numbers are normal
        return read(self.pad_front), read(self.pad_back)

    def on_pad_edit(self, event):
        #throw away old results right away, recalculate once typing stops
        self.token += 1
        self.play_when_ready = False
        self.playback = self.result = None
        self.schedule("analysis", 280, self.analyze)
        self.schedule("render", 25, self.render)

    def analyze(self):
        self.submit(self.view.get())

    def submit(self, mode, play=False):
        self.token += 1
        self.play_when_ready = play
        self.playback = None
        if mode != "Audio":
            self.result = None
        if self.record:
            self.progress.start()
            self.status.configure(text="Preparing playback..." if mode == "Audio" else f"Analyzing {mode.lower()}...")
            bins = int(self.resolution.get()[-3:-1])
            self.jobs.put((self.token, self.record, *self.pad_values(), mode, bins))
        else:
            self.progress.stop()
            self.progress.set(0)
            self.status.configure(text="Select a snippet to analyze.")
        self.render()

    def work(self):
        while True:
            job = self.jobs.get()
            while not self.jobs.empty():        ##only the newest request matters
                job = self.jobs.get()
            if job is None:
                return
            token, record, front, back, mode, bins = job
            try:
                stat = os.stat(audio_path(record))
                key = (record, front, back, self.audio.samplerate, (stat.st_mtime_ns, stat.st_size))
                playback = cached_audio(*key)[2]
                # plain playback skips the slow analysis
                result = None if mode == "Audio" else cached_analysis(key, mode, bins if mode == "Spectrogram" else 0)
                self.results.put((token, result, playback))
            except Exception:
                #one broken file shouldn't take the worker down with it
                self.results.put((token, None, None))

    def poll(self):
        self.schedule("poll", 40, self.poll)  #booked first, so nothing below can kill the loop
        while not self.results.empty():
            token, result, playback = self.results.get()
            if token != self.token:
                continue
            self.progress.stop()
            self.progress.set(0 if playback is None else 1)
            if playback is None:
                self.status.configure(text="")
                continue
            self.playback = playback
            self.result = result or self.result
            if self.play_when_ready:
                self.play_when_ready = False
                self.play_audio()
                if not self.result:
                    self.analyze()
            elif result:
                self.show_details()
            self.render()

    def show_details(self):
        seconds = len(self.playback) / self.audio.samplerate
        if self.result["mode"] == "Spectrum":
            details = "Averaged spectrum · Peak-equivalent level"
        else:
            details = (f"{self.result['bins_per_octave']} bins/octave · "
                       f"{self.result['hop_seconds'] * 1000:.1f}ms hop · dB relative to CQT peak")
        self.status.configure(text=f"{seconds:.2f}s · {details} · A4 = 440 Hz")

    def play_audio(self):
        self.audio.stop("main")
        if self.playback is None:
            self.submit("Audio", play=True)
            return
        self.audio.play(self.playback, self.audio.samplerate, lane="main")
        self.status.configure(text=f"Playing · {len(self.playback) / self.audio.samplerate:.2f}s")

    def stop_audio(self):
        #only here, the player_tab has its own
        self.play_when_ready = False
        self.audio.stop("main")

    def render(self):
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 100 or height < 90:
            return  # not on screen yet
        canvas.delete("all")
        left, right, top, bottom = 48, width - 12, 26, height - 51

        def pitch_x(pitch):
            return left + (pitch - PITCH_LOW) / (PITCH_HIGH - PITCH_LOW) * (right - left)

        canvas.create_rectangle(left, top, right, bottom, fill="#080d16", outline="#334057")
        title = "Snippet analysis"
        if self.result and self.result["mode"] == "Spectrum":
            title = "Averaged spectrum"
            self.draw_spectrum(left, top, right, bottom)
        elif self.result:
            title = "CQT spectrogram · time runs downward"
            self.draw_spectrogram(left, top, right, bottom)
        elif not self.record:
            canvas.create_text((left + right) / 2, (top + bottom) / 2, text="Select a snippet",
                               fill="#aab6ca", font=("Arial", 11))
        canvas.create_text(left, 12, text=title, fill="#dbe6f8", anchor="w", font=("Arial", 10, "bold"))

        for note in range(24, MAX_NOTE + 1, 12):  # every c
            x = pitch_x(note)
            canvas.create_line(x, top, x, bottom, fill="#354057", dash=(2, 4))
            canvas.create_text(x, bottom + 9, text=f"C{note // 12 - 1}", fill="#b8c4d8", font=("Arial", 8))

        primary = -1
        if self.record and self.record[2] is not None:
            primary = round(float(self.record[2]))
        if MIN_NOTE <= primary <= MAX_NOTE:
            x = pitch_x(primary)
            canvas.create_line(x, top, x, bottom, fill="#ffce73", dash=(5, 3))
            canvas.create_text(right, 12, text=f"Primary: {midi_to_note_name(primary)}",
                               fill="#ffce73", anchor="e", font=("Arial", 9))

        #flat strips instead of real keys, so they line up with the graph
        for note in range(MIN_NOTE, MAX_NOTE + 1):
            x1, x2 = pitch_x(note - 0.5), pitch_x(note + 0.5)
            black = note % 12 in (1, 3, 6, 8, 10)
            if note == primary:
                color = "#f2b64c" if black else "#6caeff"
            else:
                color = "#242c3a" if black else "#dbe3ef"
            canvas.create_rectangle(x1, height - 33, x2, height - 5, fill=color, outline="#59657a")
            if x2 - x1 >= 10 and note % 12 == 0:
                canvas.create_text((x1 + x2) / 2, height - 19, text=f"C{note // 12 - 1}",
                           fill="#182130", font=("Arial", 7))

    def draw_spectrum(self, left, top, right, bottom):
        def level_y(db):
            return bottom - (np.clip(db, -90, 0) + 90) / 90 * (bottom - top)

        for level in (-90, -60, -30, 0):
            y = float(level_y(level))
            self.canvas.create_line(left, y, right, y, fill="#253044")
            self.canvas.create_text(left - 6, y, text=str(level), fill="#aab6ca", anchor="e", font=("Arial", 8))

        width = right - left
        pixels = ((self.result["pitches"] - PITCH_LOW) / (PITCH_HIGH - PITCH_LOW) * width).astype(int)
        inside = (pixels >= 0) & (pixels < width)
        loudest = np.full(width, -90.0)
        np.maximum.at(loudest, pixels[inside], self.result["db"][inside])
        points = np.column_stack((left + np.arange(width) + 0.5, level_y(loudest))).ravel().tolist()
        self.canvas.create_polygon(left, bottom, *points, right, bottom, fill="#172f4c", outline="")
        self.canvas.create_line(*points, fill="#67b8ff", width=1.4)

    def draw_spectrogram(self, left, top, right, bottom):
        db, width = self.result["db"], right - left
        #blend neighbouring cqt bins so notes line up with the keyboard
        pitches = PITCH_LOW + (np.arange(width) + 0.5) / width * (PITCH_HIGH - PITCH_LOW)
        bins = (pitches - MIN_NOTE) * self.result["bins_per_octave"] / 12
        clipped = np.clip(bins, 0, len(db) - 1)
        lower = clipped.astype(int)
        upper = np.minimum(lower + 1, len(db) - 1)
        mix = clipped - lower
        pixels = db[lower].T * (1 - mix) + db[upper].T * mix
        pixels[:, (bins < -0.5) | (bins > len(db) - 0.5)] = -120
        shades = np.clip((pixels + self.brightness.get() + 80) * (255 / 80), 0, 255).astype(np.uint8)
        image = Image.fromarray(PALETTE[shades]).resize((width, bottom - top), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image, master=self.canvas)
        self.canvas.create_image(left, top, anchor="nw", image=self.photo)
        for part in (0, 0.5, 1):
            self.canvas.create_text(left - 6, top + part * (bottom - top), fill="#aab6ca", anchor="e",
                                    text=f"{part * self.result['times'][-1]:.2f}s", font=("Arial", 8))

    def destroy(self):
        for timer in self.timers.values():
            self.after_cancel(timer)
        self.jobs.put(None)
        self.photo = None  #let go of the image while tk is still alive
        super().destroy()