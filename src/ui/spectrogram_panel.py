import queue
import threading
import time
import tkinter as tk

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk
from scipy.fft import rfft

from .. import theme


NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
LOW, HIGH = 11.5, 107.5
ROWS, COLUMNS = 576, 4096
KEY_WIDTH = 62
SILENCE = -120.0


def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi) - 69.0) / 12.0)


def note_name(midi):
    return f"{NOTES[midi % 12]}{midi // 12 - 1}"


def make_palette():
    stops = [0, 35, 85, 140, 195, 235, 255]
    colors = np.array([[5, 8, 15], 
    [22, 18, 52], 
    [79, 31, 128], 
    [29, 127, 186], 
    [42, 213, 192], 
    [247, 222, 103], 
    [255, 252, 239]]) #quite basic and standard
    return np.column_stack([np.interp(np.arange(256), stops, colors[:, channel]) for channel in range(3)]).astype(np.uint8)


class _SpectrumWorker:
    def __init__(self, audio):
        self.audio = audio
        self.frames = queue.Queue(maxsize=256)
        self.stop_event = threading.Event()

        sr = audio.samplerate
        self.size = 1 << int(np.ceil(np.log2(sr / 0.6)))
        # doubled ring buffer so slices around wraparound dont need copying
        self.buffer = np.zeros((self.size * 2, 2), np.float32)
        self.position = 0

        pitches = LOW + (np.arange(ROWS) + 0.5) * (HIGH - LOW) / ROWS
        frequencies = midi_to_hz(pitches)

        centers = np.array([24, 48, 72, 96])
        weights = np.exp(-0.5 * ((pitches[:, None] - centers) / 9.0) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)

        #shorter ffts for high notes so time resolution doesn't get smeared
        self.bands = []
        for index in range(4):
            n = self.size >> (index * 2)
            window = np.hanning(n).astype(np.float32)
            bins = np.clip(frequencies * n / sr, 0, n // 2)
            lower = np.floor(bins).astype(np.int32)
            upper = np.minimum(lower + 1, n // 2)
            self.bands.append((n, window[:, None], np.float32((2.0 / window.sum()) ** 2), lower, upper, (bins - lower).astype(np.float32), weights[:, index].astype(np.float32)))

        self.valid = frequencies < sr / 2
        self.thread = threading.Thread(target=self._run, name="LiveSpectrum", daemon=True)
        self.thread.start()

    def _append(self, block):
        p, count = self.position, len(block)
        first = min(count, self.size - p)
        self.buffer[p:p + first] = block[:first]
        self.buffer[p + self.size:p + self.size + first] = block[:first]
        if first < count:
            rest = count - first
            self.buffer[:rest] = block[first:]
            self.buffer[self.size:self.size + rest] = block[first:]
        self.position = (p + count) % self.size

    def _publish(self, item):
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            self.frames.get_nowait()
            self.frames.put_nowait(item)

    def _run(self):
        audio = self.audio
        expected = None
        accumulated = 0
        interval = max(audio.BLOCK, int(audio.samplerate / 30))

        while not self.stop_event.is_set():
            if audio.tap_read >= audio.tap_write:
                self.stop_event.wait(0.003)
                continue

            slot = audio.tap_read % audio.TAP_SLOTS
            block = audio.tap[slot].copy()
            sample_end = int(audio.tap_times[slot])
            audio.tap_read += 1

            # wipe history on time jumps so old audiio doesnt smear across a gap
            if expected is not None and sample_end != expected:
                self.buffer.fill(0)
                self.position = 0
                accumulated = 0
                self._publish((sample_end / audio.samplerate, np.full(ROWS, SILENCE, np.float32)))

            expected = sample_end + audio.BLOCK
            self._append(block)
            accumulated += len(block)
            if accumulated < interval:
                continue
            accumulated %= interval

            end = self.position + self.size
            power = np.zeros(ROWS, np.float32)
            for n, window, scale, lower, upper, fraction, weight in self.bands:
                fft = rfft(self.buffer[end - n:end] * window, axis=0, workers=1)
                energy = (fft.real ** 2 + fft.imag ** 2).mean(axis=1) * scale
                power += (energy[lower] * (1 - fraction) + energy[upper] * fraction) * weight

            db = (10 * np.log10(np.maximum(power, 1e-12))).astype(np.float32)
            db[~self.valid] = SILENCE
            self._publish((sample_end / audio.samplerate, db))

    def close(self):
        self.stop_event.set()


class SpectrogramPanel(ctk.CTkFrame):
    def __init__(self, parent, audio):
        super().__init__(parent, height=285, corner_radius=0, fg_color=theme.PANEL_BG, border_width=1, border_color=theme.BORDER_COLOR)

        self.worker = _SpectrumWorker(audio)
        self.palette = make_palette()
        self.history = np.full((ROWS, COLUMNS), SILENCE, np.float32)
        self.times = np.zeros(COLUMNS, np.float64)
        self.head = self.count = 0

        self.center = (LOW + HIGH) / 2
        self.span = HIGH - LOW
        self.seconds = 10.0
        self.floor = -90.0
        self.frozen = False
        self.snapshot = None

        self._closed = False
        self._after_id = None
        self._photo = None
        self._drag = None
        self._hover_y = None
        self._axis_dirty = True
        self._last_size = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(6, 2))

        ctk.CTkLabel(bar, text="OUTPUT SPECTROGRAM", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 10))
        self.freeze_button = ctk.CTkButton(bar, text="Freeze", width=60, height=25, command=self.toggle_freeze)
        self.freeze_button.pack(side="left", padx=3)
        ctk.CTkButton(bar, text="Clear", width=48, height=25, command=self.clear).pack(side="left", padx=(3, 10))

        self.speed_label = ctk.CTkLabel(bar, text="Speed · 10.0s")
        self.speed_label.pack(side="left", padx=4)
        speed = ctk.CTkSlider(bar, width=90, from_=0, to=1, command=self._set_speed)
        speed.set(np.log(3) / np.log(15))
        speed.pack(side="left", padx=(2, 10))

        ctk.CTkLabel(bar, text="Zoom").pack(side="left", padx=4)
        self.zoom_slider = ctk.CTkSlider(bar, width=90, from_=1, to=8, command=self._set_zoom)
        self.zoom_slider.set(1)
        self.zoom_slider.pack(side="left", padx=(2, 10))

        self.floor_label = ctk.CTkLabel(bar, text="Floor · -90 dB")
        self.floor_label.pack(side="left", padx=4)
        floor = ctk.CTkSlider(bar, width=85, from_=-110, to=-40, command=self._set_floor)
        floor.set(self.floor)
        floor.pack(side="left", padx=3)

        ctk.CTkLabel(bar, text="A4 = 440 Hz", font=ctk.CTkFont(size=11, weight="bold")).pack(side="right", padx=5)

        self.canvas = tk.Canvas(self, bg="#05080f", height=210, highlightthickness=0, bd=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=8, pady=3)
        self.image_item = self.canvas.create_image(KEY_WIDTH, 0, anchor="nw")
        self.hover_item = self.canvas.create_line(0, 0, 0, 0, fill="#d9e5f5", width=1, state="hidden")

        self.info = ctk.CTkLabel(self, text="C0–B7 · Wheel: zoom · Drag vertically: pan", anchor="w", height=20, font=ctk.CTkFont(size=10))
        self.info.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 3))

        self.canvas.bind("<Configure>", self._resize)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_at(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_at(e, -1))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._pan)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Leave>", self._leave)

        self._tick()

    def _clamp(self):
        self.center = float(np.clip(self.center, LOW + self.span / 2, HIGH - self.span / 2))

    def _set_speed(self, value):
        self.seconds = 30 / 15 ** float(value)
        self.speed_label.configure(text=f"Speed · {self.seconds:.1f}s")

    def _set_zoom(self, value):
        self.span = 96 / float(value)
        self._clamp()
        self._axis_dirty = True

    def _set_floor(self, value):
        self.floor = float(value)
        self.floor_label.configure(text=f"Floor · {self.floor:.0f} dB")

    def _resize(self, event):
        self._axis_dirty = True

    def _wheel(self, event):
        self._zoom_at(event, 1 if event.delta > 0 else -1)
        return "break"

    def _zoom_at(self, event, direction):
        fraction = np.clip(event.y / max(1, self.canvas.winfo_height()), 0, 1)
        pitch = self.center + (0.5 - fraction) * self.span
        self.span = float(np.clip(self.span * (0.8 if direction > 0 else 1.25), 12, 96))
        self.center = pitch - (0.5 - fraction) * self.span
        self._clamp()
        self.zoom_slider.set(96 / self.span)
        self._axis_dirty = True
        self._hover(event)
        return "break"

    def _press(self, event):
        self._drag = (event.y, self.center)

    def _pan(self, event):
        y, center = self._drag
        self.center = center + ((event.y - y) * self.span / max(1, self.canvas.winfo_height()))
        self._clamp()
        self._axis_dirty = True
        self._hover(event)

    def _release(self, event):
        self._drag = None

    def _hover(self, event):
        self._hover_y = event.y
        self._draw_hover()

    def _leave(self, event):
        self._hover_y = None
        self.canvas.itemconfigure(self.hover_item, state="hidden")
        self.info.configure(text="C0–B7 · Wheel: zoom · Drag vertically: pan")

    def _draw_hover(self):
        height = max(1, self.canvas.winfo_height())
        y = int(np.clip(self._hover_y, 0, height - 1))
        pitch = self.center + (0.5 - (y + 0.5) / height) * self.span
        nearest = int(np.clip(np.floor(pitch + 0.5), 12, 107))

        self.canvas.coords(self.hover_item, 0, y, self.canvas.winfo_width(), y)
        self.canvas.itemconfigure(self.hover_item, state="normal")
        self.canvas.tag_raise(self.hover_item)
        self.info.configure(text=f"{note_name(nearest)} · {(pitch - nearest) * 100:+.1f} cents · {float(midi_to_hz(pitch)):.2f} Hz · Wheel: zoom · Drag: pan")

    def toggle_freeze(self):
        self.frozen = not self.frozen
        self.snapshot = (self.history.copy(), self.times.copy(), self.head, self.count) if self.frozen else None
        self.freeze_button.configure(text="Resume" if self.frozen else "Freeze")

    def clear(self):
        self.history.fill(SILENCE)
        self.times.fill(0)
        self.head = self.count = 0
        if self.frozen:
            self.snapshot = (self.history.copy(), self.times.copy(), 0, 0)

    def _drain(self):
        while True:
            try:
                timestamp, db = self.worker.frames.get_nowait()
            except queue.Empty:
                break
            self.history[:, self.head] = db
            self.times[self.head] = timestamp
            self.head = (self.head + 1) % COLUMNS
            self.count = min(self.count + 1, COLUMNS)

    def _draw_keyboard(self, height):
        self.canvas.delete("keyboard")
        high = self.center + self.span / 2
        key_height = height / self.span

        for note in range(12, 108):
            top = (high - note - 0.5) * height / self.span
            bottom = (high - note + 0.5) * height / self.span
            if bottom <= 0 or top >= height:
                continue

            black = note % 12 in (1, 3, 6, 8, 10)
            self.canvas.create_rectangle(0, max(0, top), KEY_WIDTH - 1, min(height, bottom), fill="#242c3a" if black else "#dbe3ef", outline="#526075", tags="keyboard")
            if key_height >= 11 or note % 12 == 0:
                self.canvas.create_text(5, (top + bottom) / 2, text=note_name(note), fill="#edf3fc" if black else "#182130", anchor="w", font=("Arial", 8, "bold"), tags="keyboard")

        self.canvas.tag_raise("keyboard")

    def _render(self):
        full_width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        width = full_width - KEY_WIDTH
        if width < 2 or height < 2:
            return

        history, times, head, count = self.snapshot if self.frozen else (self.history, self.times, self.head, self.count)

        pitches = self.center + self.span / 2 - (np.arange(height) + 0.5) * self.span / height
        row_positions = np.clip((pitches - LOW) * ROWS / (HIGH - LOW) - 0.5, 0, ROWS - 1)
        row0 = np.floor(row_positions).astype(np.int32)
        row1 = np.minimum(row0 + 1, ROWS - 1)
        row_fraction = (row_positions - row0).astype(np.float32)

        display = np.full((height, width), SILENCE, np.float32)

        if count >= 2:
            indices = (head - count + np.arange(count)) % COLUMNS
            timestamps = times[indices]
            latest = timestamps[-1]
            start = max(0, np.searchsorted(timestamps, latest - self.seconds) - 1)
            indices = indices[start:]
            timestamps = timestamps[start:]

            if len(timestamps) >= 2:
                targets = latest - self.seconds + (np.arange(width) + 0.5) * self.seconds / width
                right = np.clip(np.searchsorted(timestamps, targets, side="right"), 1, len(timestamps) - 1)
                left = right - 1
                gaps = timestamps[right] - timestamps[left]
                fraction = np.clip((targets - timestamps[left]) / np.maximum(gaps, 1e-9), 0, 1).astype(np.float32)

                time_slice = history[:, indices[left]] * (1 - fraction)[None, :] + history[:, indices[right]] * fraction[None, :]
                display = time_slice[row0] * (1 - row_fraction)[:, None] + time_slice[row1] * row_fraction[:, None]
                valid = (targets >= timestamps[0]) & (targets <= timestamps[-1]) & (gaps < 0.15)
                display[:, ~valid] = SILENCE

        colors = np.clip((display - self.floor) * (255 / -self.floor), 0, 255).astype(np.uint8)
        image = Image.fromarray(np.ascontiguousarray(self.palette[colors]))
        photo = ImageTk.PhotoImage(image, master=self.canvas)
        self.canvas.itemconfigure(self.image_item, image=photo)
        self._photo = photo

        size = (full_width, height)
        if self._axis_dirty or size != self._last_size:
            self._draw_keyboard(height)
            self._last_size = size
            self._axis_dirty = False

        #hover isnt set  until the mouse enters the canvas
        if self._hover_y is not None:
            self._draw_hover()

    def _tick(self):
        started = time.perf_counter()
        self._drain()
        self._render()
        delay = max(1, int(33 - (time.perf_counter() - started) * 1000))
        self._after_id = self.after(delay, self._tick)

    def close(self):
        self._closed = True
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self.worker.close()
        self.canvas.delete("all")
        self._photo = None

    def destroy(self):
        self.close()
        super().destroy()