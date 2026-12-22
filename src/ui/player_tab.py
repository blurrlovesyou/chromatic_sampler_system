import copy
import json
import os
import random

import customtkinter as ctk
import librosa
import numpy as np
import soundfile as sf
from scipy.signal import lfilter
from tkinter import Canvas, ttk, filedialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .. import database, theme


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_WIDTH = 70
NOTE_SETTINGS = (
    "user_cents_offset", "volume_boost", "filter_boost",
    "muted", "pad_before", "pad_after",
)


def midi_to_note_name(midi):
    midi = int(midi)
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1} ({midi})"


class NoteItem:
    def __init__(self, pitch, start_time, duration, snippet_record):
        self.pitch = int(pitch)
        self.start_time = max(0.0, float(start_time))
        self.duration = max(0.1, float(duration))
        self.snippet_record = snippet_record
        self.db_cents = float(snippet_record[3] or 0) if snippet_record else 0.0
        self.user_cents_offset = 0.0
        self.volume_boost = 0.0
        self.filter_boost = 0.0
        self.muted = False
        self.pad_before = 0.0
        self.pad_after = 0.0


class PlayerTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, corner_radius=0, fg_color=theme.BG_COLOR)
        self.audio = self.winfo_toplevel().audio
        self.notes = []
        self.px_per_sec = 100.0
        self.row_height = 24
        self.min_pitch, self.max_pitch = 36, 96
        self.playhead_time = 0.0
        self.bpm = 160.0
        self.loop_enabled = False
        self.dragging_note = None
        self.drag_mode = None
        self.drag_start_mouse = (0, 0)
        self.note_initial_pos = (0, 0)
        self._owns_main = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        # add="+" so we don't clobber whatever else is listening to space
        self._space_binding = self.winfo_toplevel().bind(
            "<space>", self._on_space, add="+"
        )

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(15, 5))
        ctk.CTkLabel(
            header, text="Interactive Piano Roll Sampler",
            font=ctk.CTkFont(
                family=theme.FONT_FAMILY_HEADER, size=22, weight="bold"
            ),
            text_color=theme.TEXT_COLOR,
        ).pack(side="left")

        controls = self._panel(self)
        controls.grid(row=1, column=0, sticky="ew", padx=20, pady=5)
        ctk.CTkLabel(controls, text="Tempo (BPM):").pack(
            side="left", padx=(10, 3), pady=8
        )
        self.bpm_entry = self._entry(controls, 55, self.bpm)
        self.bpm_entry.pack(side="left", padx=3, pady=8)
        self.bpm_entry.bind("<KeyRelease>", self.on_bpm_changed)

        self.btn_loop = self._button(controls, "↻ Loop", self.toggle_loop, 85)
        self.btn_loop.pack(side="left", padx=(8, 3), pady=8)

        for attr, text, command, width in (
            ("btn_export_wav", "Export WAV", self.export_wav_file, 85),
            ("btn_export_proj", "Save Proj", self.export_project, 75),
            ("btn_import_proj", "Load Proj", self.import_project, 75),
            ("btn_stop", "■ Stop", self.stop_audio, 55),
            ("btn_play", "▶ Play", self.play_sequence, 70),
        ):
            button = self._button(controls, text, command, width)
            button.pack(side="right", padx=4, pady=8)
            setattr(self, attr, button)

        viewport = self._panel(self)
        viewport.grid(row=2, column=0, sticky="nsew", padx=20, pady=(5, 15))
        viewport.grid_columnconfigure(0, weight=1)
        viewport.grid_rowconfigure(1, weight=1)

        self.timeline_canvas = Canvas(
            viewport, bg=theme.PANEL_BG, height=26, highlightthickness=0
        )
        self.timeline_canvas.grid(row=0, column=0, sticky="ew")
        self.timeline_canvas.bind("<Button-1>", self.on_timeline_click)

        self.canvas = Canvas(
            viewport, bg=theme.BG_COLOR, highlightthickness=0
        )
        self.canvas.grid(row=1, column=0, sticky="nsew")

        self.v_scroll = ttk.Scrollbar(
            viewport, orient="vertical", command=self.canvas.yview
        )
        self.h_scroll = ttk.Scrollbar(
            viewport, orient="horizontal", command=self.on_horizontal_scroll
        )
        self.v_scroll.grid(row=1, column=1, sticky="ns")
        self.h_scroll.grid(row=2, column=0, sticky="ew")
        self.canvas.configure(
            yscrollcommand=self.v_scroll.set,
            xscrollcommand=self._sync_xscroll,
        )

        for event, callback in (
            ("<Button-1>", self.on_left_press),
            ("<B1-Motion>", self.on_left_drag),
            ("<ButtonRelease-1>", self.on_left_release),
            ("<Button-2>", self.on_right_click),
            ("<Button-3>", self.on_right_click),
            ("<Control-Button-1>", self.on_right_click),
            ("<Double-Button-1>", self.on_double_click),
            ("<Control-Double-Button-1>", self.on_right_click),
        ):
            self.canvas.bind(event, callback)

        #eat ctrl-drag events so they don't act like a normal drag
        for event in ("<Control-B1-Motion>", "<Control-ButtonRelease-1>"):
            self.canvas.bind(event, lambda e: "break")

        self.redraw_roll()

    def _panel(self, parent):
        return ctk.CTkFrame(
            parent, corner_radius=0, fg_color=theme.PANEL_BG,
            border_width=1, border_color=theme.BORDER_COLOR,
        )

    def _button(self, parent, text, command, width=90):
        return ctk.CTkButton(
            parent, text=text, command=command, width=width,
            corner_radius=0, fg_color=theme.BG_COLOR,
            hover_color=theme.HOVER_BG, text_color=theme.TEXT_COLOR,
            border_width=1, border_color=theme.INPUT_BORDER,
        )

    def _entry(self, parent, width, value):
        entry = ctk.CTkEntry(
            parent, width=width, corner_radius=0,
            fg_color=theme.BG_COLOR, border_color=theme.INPUT_BORDER,
            text_color=theme.TEXT_COLOR,
        )
        entry.insert(0, str(value))
        return entry

    def on_bpm_changed(self, event=None):
        bpm = float(self.bpm_entry.get())
        self.bpm = bpm
        self.redraw_roll()

    def toggle_loop(self):
        self.loop_enabled = not self.loop_enabled
        self._update_loop_button()
        if self._owns_main:
            self.audio.set_loop(self.loop_enabled, lane="main")

    def _update_loop_button(self):
        self.btn_loop.configure(
            text="↻ Loop ON" if self.loop_enabled else "↻ Loop",
            fg_color=theme.PRIMARY_BTN_BG if self.loop_enabled else theme.BG_COLOR,
            text_color="#ffffff" if self.loop_enabled else theme.TEXT_COLOR,
        )

    def _sync_xscroll(self, start, end):
        self.h_scroll.set(start, end)
        self.timeline_canvas.xview_moveto(start)

    def on_horizontal_scroll(self, *args):
        self.canvas.xview(*args)
        self.timeline_canvas.xview(*args)

    def on_timeline_click(self, event):
        x = self.timeline_canvas.canvasx(event.x)
        self.playhead_time = max(0.0, (x - KEY_WIDTH) / self.px_per_sec)
        self.redraw_roll()

    def _on_space(self, event):
        if event.widget.winfo_class() in (
            "Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "TCombobox"
        ):
            return
        self.toggle_play_stop()
        return "break"

    def toggle_play_stop(self):
        if self.audio.is_playing("main"):
            self.stop_audio()
        else:
            self.play_sequence()

    def redraw_roll(self):
        self.canvas.delete("all")
        self.timeline_canvas.delete("all")
        end = max(
            (n.start_time + n.duration for n in self.notes), default=16.0
        ) + 4
        width = int(KEY_WIDTH + end * self.px_per_sec)
        height = (self.max_pitch - self.min_pitch + 1) * self.row_height
        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.timeline_canvas.configure(scrollregion=(0, 0, width, 26))
        self.timeline_canvas.create_rectangle(
            0, 0, width, 26, fill=theme.PANEL_BG, outline=theme.BORDER_COLOR
        )

        for pitch in range(self.min_pitch, self.max_pitch + 1):
            y = (self.max_pitch - pitch) * self.row_height
            black = pitch % 12 in (1, 3, 6, 8, 10)
            self.canvas.create_rectangle(
                KEY_WIDTH, y, width, y + self.row_height,
                fill="#f1f3f5" if black else "#ffffff",
                outline=theme.BORDER_COLOR,
            )
            self.canvas.create_rectangle(
                0, y, KEY_WIDTH, y + self.row_height,
                fill="#333333" if black else "#ffffff",
                outline=theme.BORDER_COLOR,
            )
            self.canvas.create_text(
                KEY_WIDTH / 2, y + self.row_height / 2,
                text=midi_to_note_name(pitch),
                fill="#ffffff" if black else "#202122",
                font=("Arial", 8, "bold"),
            )

        beat = 60 / self.bpm
        for index in range(int(end / beat) + 1):
            x = KEY_WIDTH + index * beat * self.px_per_sec
            bar = index % 4 == 0
            self.timeline_canvas.create_line(
                x, 0, x, 26, fill=theme.BORDER_COLOR,
                dash=() if bar else (2, 2),
            )
            self.canvas.create_line(
                x, 0, x, height, fill="#adb5bd" if bar else "#dee2e6",
                width=1.5 if bar else 1, dash=() if bar else (2, 2),
            )
            if bar:
                self.timeline_canvas.create_text(
                    x + 4, 13, text=f"Bar {index // 4 + 1}",
                    fill=theme.TEXT_COLOR, anchor="w",
                    font=("Arial", 8, "bold"),
                )

        x = KEY_WIDTH + self.playhead_time * self.px_per_sec
        self.timeline_canvas.create_line(x, 0, x, 26, fill="#ff4444", width=2)

        for note in self.notes:
            x1 = KEY_WIDTH + note.start_time * self.px_per_sec
            x2 = x1 + note.duration * self.px_per_sec
            y1 = (self.max_pitch - note.pitch) * self.row_height + 2
            y2 = y1 + self.row_height - 4
            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                fill="#adb5bd" if note.muted else theme.PRIMARY_BTN_BG,
                outline="#202122",
            )
            self.canvas.create_rectangle(
                max(x1, x2 - 6), y1, x2, y2,
                fill="#6c757d" if note.muted else "#1a4d99", outline="",
            )
            original = note.snippet_record[2] if note.snippet_record else note.pitch
            label = (
                ("[M] " if note.muted else "")
                + ("*" if note.pitch != original else "")
                + midi_to_note_name(note.pitch)
            )
            self.canvas.create_text(
                x1 + 6, (y1 + y2) / 2, text=label,
                fill="#ffffff", anchor="w", font=("Arial", 9, "bold"),
            )

    def canvas_to_time_pitch(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        pitch = self.max_pitch - int(y // self.row_height)
        return (
            max(0.0, (x - KEY_WIDTH) / self.px_per_sec),
            max(self.min_pitch, min(self.max_pitch, pitch)),
        )

    def find_snippet_for_pitch(self, pitch):
        snippets = database.fetch_snippets()
        matching = [s for s in snippets if s[2] == pitch]
        return random.choice(matching) if matching else min(
            snippets, key=lambda s: abs(s[2] - pitch)
        )

    def get_note_at_with_mode(self, x, y):
        pitch = self.max_pitch - int(y // self.row_height)
        for note in reversed(self.notes):
            x1 = KEY_WIDTH + note.start_time * self.px_per_sec
            x2 = x1 + note.duration * self.px_per_sec
            if note.pitch == pitch and x1 <= x <= x2:
                return note, "resize" if x >= x2 - 8 else "move"
        return None, None

    def on_left_press(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        t, pitch = self.canvas_to_time_pitch(event)
        if x < KEY_WIDTH:
            self.play_key_sine_preview(pitch)
            return

        note, mode = self.get_note_at_with_mode(x, y)
        self.drag_start_mouse = (t, pitch)
        if note:
            #shift-click duplicates the note instead of moving the original
            if event.state & 1:
                note = copy.copy(note)
                self.notes.append(note)
                mode = "move"
        else:
            note = NoteItem(
                pitch, t, 60 / self.bpm, self.find_snippet_for_pitch(pitch)
            )
            self.notes.append(note)
            mode = "resize"

        self.dragging_note, self.drag_mode = note, mode
        self.note_initial_pos = (note.start_time, note.pitch)
        self.redraw_roll()

    def on_left_drag(self, event):
        t, pitch = self.canvas_to_time_pitch(event)
        note = self.dragging_note
        if self.drag_mode == "move":
            note.start_time = max(
                0.0, self.note_initial_pos[0] + t - self.drag_start_mouse[0]
            )
            note.pitch = max(self.min_pitch, min(
                self.max_pitch,
                self.note_initial_pos[1] + pitch - self.drag_start_mouse[1],
            ))
        else:
            note.duration = max(0.1, t - note.start_time)
        self.redraw_roll()

    def on_left_release(self, event):
        self.stop_key_sine_preview()
        self.dragging_note = self.drag_mode = None
        self.redraw_roll()

    def on_right_click(self, event):
        self.dragging_note = self.drag_mode = None
        note, _ = self.get_note_at_with_mode(
            self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        )
        if note:
            self.notes.remove(note)
            self.redraw_roll()
        return "break"

    def on_double_click(self, event):
        note, _ = self.get_note_at_with_mode(
            self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        )
        if note:
            self.dragging_note = self.drag_mode = None
            self.open_note_inspector(note)

    def play_key_sine_preview(self, pitch):
        sr = self.audio.samplerate
        t = np.arange(sr * 2) / sr
        data = (0.3 * np.sin(
            2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t
        )).astype(np.float32)
        fade = round(sr * 0.008)
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        data[:fade] *= ramp
        data[-fade:] *= ramp[::-1]
        self.audio.play(data, sr, lane="preview")

    def stop_key_sine_preview(self):
        self.audio.stop("preview")

    def load_note_audio(self, note):
        record = note.snippet_record
        source, snippet = record[5] or "", record[1] or ""
        #prefer the full source file when it exists so padding can reach outside the snippet
        use_source = os.path.isfile(source)
        path = source if use_source else snippet

        info = sf.info(path)
        sr = info.samplerate
        origin = float(record[8] if use_source else record[6] or 0)
        start = max(0, round((origin - note.pad_before) * sr))
        stop = min(
            info.frames,
            round((origin + note.duration + note.pad_after) * sr),
        )

        data, sr = sf.read(
            path, start=start, stop=stop, dtype="float32", always_2d=True
        )
        data = data[:, :2]
        shift = note.pitch - record[2] + (
            note.db_cents + note.user_cents_offset
        ) / 100

        if shift:
            data = librosa.effects.pitch_shift(
                data.T, sr=sr, n_steps=shift
            ).T.copy()

        data *= 10 ** (note.volume_boost / 20)
        frequency = 440 * 2 ** ((note.pitch - 69) / 12)
        if note.filter_boost:
            w = 2 * np.pi * frequency / sr
            alpha = np.sin(w) / 24
            gain = 10 ** (note.filter_boost / 40)
            a0 = 1 + alpha / gain
            b = np.array([
                1 + alpha * gain, -2 * np.cos(w), 1 - alpha * gain
            ]) / a0
            a = np.array([
                a0, -2 * np.cos(w), 1 - alpha / gain
            ]) / a0
            data = lfilter(b, a, data, axis=0).astype(np.float32)

        length = round(note.duration * sr)
        data = data[:length]
        if len(data) < length:
            data = np.pad(data, ((0, length - len(data)), (0, 0)))
        return data, sr

    def render_sequence(self):
        sr = self.audio.samplerate
        end = max(n.start_time + n.duration for n in self.notes)
        mix = np.zeros((max(1, round(end * sr)), 2), np.float32)

        for note in self.notes:
            if note.muted:
                continue
            data, source_sr = self.load_note_audio(note)
            if source_sr != sr:
                data = librosa.resample(
                    data, orig_sr=source_sr, target_sr=sr, axis=0
                )
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)

            start = round(note.start_time * sr)
            stop = min(
                len(mix),
                round((note.start_time + note.duration) * sr),
                start + len(data),
            )
            if stop > start:
                mix[start:stop] += data[:stop - start]

        peak = float(np.max(np.abs(mix)))
        if peak > 1:
            mix /= peak
        return mix, sr

    def play_sequence(self):
        self.stop_audio()
        mix, sr = self.render_sequence()
        start = max(0.0, self.playhead_time)
        self.audio.play(
            mix, sr, lane="main",
            loop=self.loop_enabled, start_seconds=start,
        )
        self._owns_main = True

    def play_single_note_preview(self, note):
        data, sr = self.load_note_audio(note)
        self.audio.play(data, sr, lane="preview")

    def stop_audio(self):
        self.audio.stop()
        self._owns_main = False

    def export_wav_file(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=[("WAV files", "*.wav")]
        )
        if path:
            data, sr = self.render_sequence()
            sf.write(path, data, sr)

    def export_project(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON Project", "*.json")]
        )
        if not path:
            return
        fields = (
            "pitch", "start_time", "duration", "snippet_record", *NOTE_SETTINGS
        )
        project = {
            "bpm": self.bpm,
            "loop": self.loop_enabled,
            "notes": [
                {field: getattr(note, field) for field in fields}
                for note in self.notes
            ],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(project, file, indent=2)

    def import_project(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON Project", "*.json")]
        )
        if not path:
            return
        with open(path, encoding="utf-8") as file:
            project = json.load(file)

        records = project.get("notes", []) if isinstance(project, dict) else project
        notes = []
        for item in records:
            note = NoteItem(
                item["pitch"], item["start_time"],
                item["duration"], item["snippet_record"],
            )
            for field in NOTE_SETTINGS:
                setattr(note, field, item.get(field, getattr(note, field)))
            notes.append(note)

        self.stop_audio()
        self.notes = notes
        if isinstance(project, dict):
            self.bpm = float(project.get("bpm", 160))
            self.loop_enabled = bool(project.get("loop", False))
        self.bpm_entry.delete(0, "end")
        self.bpm_entry.insert(0, str(self.bpm))
        self._update_loop_button()
        self.redraw_roll()

    def open_note_inspector(self, note):
        top = ctk.CTkToplevel(self)
        top.title(f"Note Inspector: {midi_to_note_name(note.pitch)}")
        top.geometry("520x680")
        top.configure(fg_color=theme.BG_COLOR)
        top.grab_set()

        def label(parent, text):
            widget = ctk.CTkLabel(parent, text=text, anchor="w")
            widget.pack(fill="x", padx=15, pady=3)
            return widget

        label(top, f"Edit: {midi_to_note_name(note.pitch)}")
        source = note.snippet_record[5] or note.snippet_record[1] if note.snippet_record else ""
        original = note.snippet_record[2] if note.snippet_record else note.pitch
        label(top, f"Source: {os.path.basename(source) or 'No Sample'}")
        label(top, f"Transposition: {note.pitch - original:+d} semitones")
        label(top, f"Stored cents deviation: {note.db_cents:+.2f}")

        fig = Figure(figsize=(5, 1.5), facecolor=theme.BG_COLOR)
        ax = fig.add_subplot()
        waveform = FigureCanvasTkAgg(fig, master=top)
        waveform.get_tk_widget().pack(fill="x", padx=15, pady=5)
        pending = None

        def refresh():
            nonlocal pending
            pending = None
            ax.clear()
            ax.set_facecolor(theme.BG_COLOR)
            data, sr = self.load_note_audio(note)
            stride = max(1, len(data) // 1500)
            values = data[::stride, 0]
            times = np.arange(len(data))[::stride] / sr
            ax.plot(times, values, color=theme.PRIMARY_BTN_BG, linewidth=0.8)
            ax.set_xlim(0, note.duration)
            ax.set_title("Waveform", color=theme.TEXT_COLOR, fontsize=9)
            ax.tick_params(labelsize=7, colors=theme.TEXT_COLOR)
            ax.grid(alpha=0.2)
            fig.tight_layout()
            waveform.draw()

        def schedule_refresh():
            nonlocal pending
            if pending is not None:
                top.after_cancel(pending)
            # debounce slider/entry redraws so pitch shift doesn't lag the ui
            pending = top.after(150, refresh)

        self._button(
            top, "▶ Play Sample", lambda: self.play_single_note_preview(note), 120
        ).pack(padx=15, pady=5, anchor="w")

        params = self._panel(top)
        params.pack(fill="x", padx=15, pady=5)

        mute = ctk.BooleanVar(master=top, value=note.muted)

        def set_mute():
            note.muted = mute.get()
            self.redraw_roll()

        ctk.CTkSwitch(
            params, text="Mute Note", variable=mute, command=set_mute
        ).pack(anchor="w", padx=15, pady=8)

        def slider(field, title, low, high, steps):
            caption = label(params, f"{title}: {getattr(note, field):+.1f}")

            def change(value):
                setattr(note, field, float(value))
                caption.configure(text=f"{title}: {value:+.1f}")
                schedule_refresh()

            widget = ctk.CTkSlider(
                params, from_=low, to=high, number_of_steps=steps,
                command=change,
            )
            widget.set(getattr(note, field))
            widget.pack(fill="x", padx=15, pady=(0, 8))

        slider("user_cents_offset", "Tuning offset (cents)", -50, 50, 100)
        slider("volume_boost", "Volume (dB)", -12, 12, 24)
        slider("filter_boost", "Resonant peak (dB)", 0, 24, 24)

        pads = ctk.CTkFrame(top, fg_color="transparent")
        pads.pack(fill="x", padx=15, pady=8)
        entries = {}
        for field, title in (
            ("pad_before", "Pad front (s):"),
            ("pad_after", "Pad back (s):"),
        ):
            ctk.CTkLabel(pads, text=title).pack(side="left", padx=4)
            entry = self._entry(pads, 65, getattr(note, field))
            entry.pack(side="left", padx=4)
            entries[field] = entry

        def update_pads(event=None):
            values = {
                field: float(entry.get()) for field, entry in entries.items()
            }
            for field, value in values.items():
                setattr(note, field, max(0.0, value))
            schedule_refresh()

        for entry in entries.values():
            entry.bind("<KeyRelease>", update_pads)

        def close():
            nonlocal pending
            if pending is not None:
                top.after_cancel(pending)
                pending = None
            self.audio.stop("preview")
            waveform.get_tk_widget().destroy()
            fig.clear()
            top.destroy()
            self.redraw_roll()

        def save():
            update_pads()
            close()

        self._button(top, "Save & Close", save, 120).pack(
            fill="x", padx=15, pady=10
        )
        top.protocol("WM_DELETE_WINDOW", close)
        top.bind(
            "<Destroy>",
            lambda e: top.after_cancel(pending)
            if e.widget is top and pending is not None else None,
        )
        refresh()

    def destroy(self):
        self.stop_audio()
        self.winfo_toplevel().unbind("<space>", self._space_binding)
        super().destroy()