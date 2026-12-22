import math
from dataclasses import dataclass

import numpy as np
import scipy.signal
import sounddevice as sd
import soundfile as sf


@dataclass
class _Voice:
    data: np.ndarray
    position: int = 0
    loop: bool = False
    active: bool = True

# we want a singel audio engine to make the spectogram_panel work regardless of the module, and less bs for main_window to handle
class AudioEngine:
    BLOCK = 1024
    TAP_SLOTS = 128

    def __init__(self, samplerate=None, device=None):
        if samplerate is None:
            samplerate = round(sd.query_devices(device, kind="output")["default_samplerate"])

        self.samplerate = int(samplerate)
        self._main = None
        self._preview = None
        self._closed = False

        self.tap = np.empty((self.TAP_SLOTS, self.BLOCK, 2), dtype=np.float32)
        self.tap_times = np.zeros(self.TAP_SLOTS, dtype=np.int64)
        self.tap_write = 0
        self.tap_read = 0

        self.sample_clock = 0
        self.dropped_blocks = 0

        self.stream = sd.OutputStream(samplerate=self.samplerate, device=device, channels=2, dtype="float32", blocksize=self.BLOCK, latency="high", callback=self._callback)
        self.stream.start()

    def _prepare(self, data, samplerate):
        x = np.asarray(data, dtype=np.float32).copy()

        if x.ndim == 1:
            x = np.column_stack((x, x))
        elif x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        else:
            x = x[:, :2]

        np.nan_to_num(x, copy=False)

        if samplerate != self.samplerate and len(x):
            divisor = math.gcd(int(samplerate), self.samplerate)
            x = scipy.signal.resample_poly(x, self.samplerate // divisor, int(samplerate) // divisor, axis=0)

        x = np.ascontiguousarray(x, dtype=np.float32)
        x.setflags(write=False)
        return x

    def play(self, data, samplerate, lane="main", loop=False, start_seconds=0.0):
        if self._closed:
            return

        if lane not in ("main", "preview"):
            raise ValueError("lane must be 'main' or 'preview'")

        audio = self._prepare(data, samplerate)
        position = max(0, round(start_seconds * self.samplerate))
        voice = _Voice(audio, position, bool(loop)) if position < len(audio) else None

        if lane == "main":
            self._main = voice
        else:
            self._preview = voice

    def set_loop(self, enabled, lane="main"):
        voice = self._main if lane == "main" else self._preview
        if voice:
            voice.loop = bool(enabled)

    def play_file(self, path, lane="main"):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        self.play(data, sr, lane)

    def stop(self, lane=None):
        if lane in (None, "main"):
            self._main = None
        if lane in (None, "preview"):
            self._preview = None

    def is_playing(self, lane="main"):
        voice = self._main if lane == "main" else self._preview
        return voice is not None and voice.active

    def _callback(self, outdata, frames, time_info, status):
        outdata.fill(0)

        for voice in (self._main, self._preview):
            if voice is None or not voice.active:
                continue

            offset = 0
            while offset < frames:
                count = min(frames - offset, len(voice.data) - voice.position)

                if count:
                    outdata[offset:offset + count] += voice.data[voice.position:voice.position + count]
                    voice.position += count
                    offset += count

                if voice.position >= len(voice.data):
                    if voice.loop:
                        voice.position = 0
                    else:
                        voice.active = False
                        break

        np.clip(outdata, -1.0, 1.0, out=outdata)
        self.sample_clock += frames

        if frames == self.BLOCK and self.tap_write - self.tap_read < self.TAP_SLOTS:
            slot = self.tap_write % self.TAP_SLOTS
            self.tap[slot] = outdata
            self.tap_times[slot] = self.sample_clock
            self.tap_write += 1
        else:
            self.dropped_blocks += 1

    def close(self):
        if self._closed:
            return

        self._closed = True
        self.stop()
        self.stream.stop()
        self.stream.close()