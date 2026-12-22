import hashlib
import json
import os
import threading
import uuid
from collections import Counter

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from swift_f0 import SwiftF0

from . import database

##big big file but mostly just Swift_f0 doing the hard work and we just parse it into our objects and database formats.

ANALYZER_VERSION = "compact-pitched-library-v2"
ANALYSIS_SR = 16000
MODEL_MIN_HZ, MODEL_MAX_HZ = 46.875, 2093.75
SYSTEM_LOCK = threading.Lock()
VALID_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff")

DEFAULT_CONFIG = {
    "pad_before": 0.02, "pad_after": 0.2,
    "conf_entry": 0.75, "conf_exit": 0.5,
    "min_hz": MODEL_MIN_HZ, "max_hz": MODEL_MAX_HZ,
    "analysis_highpass_hz": 150.0, "min_rms_db": -55.0,
    "min_duration": 0.1, "min_voiced_duration": 0.075,
    "max_gap": 0.1, "pitch_split_cents": 70.0, "pitch_split_hold": 0.08,
    "min_voiced_fraction": 0.7, "stable_tolerance_cents": 50.0,
    "min_stable_fraction": 0.8, "max_pitch_mad_cents": 30.0,
    "min_periodicity": 0.30, "recursive": False,
}


def validate_config(config=None):
    config = {} if config is None else config
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")

    cfg = {**DEFAULT_CONFIG, **config}
    for key in cfg:
        if key != "recursive":
            cfg[key] = float(cfg[key])
            if not np.isfinite(cfg[key]):
                raise ValueError(f"{key} must be finite.")
    cfg["recursive"] = bool(cfg["recursive"])

    limits = {
        "pad_before": (0, 30), "pad_after": (0, 30), "min_rms_db": (-160, 0),
        "min_voiced_fraction": (0, 1), "min_stable_fraction": (0, 1),
        "min_periodicity": (0, 1),
    }
    for key, (low, high) in limits.items():
        if not low <= cfg[key] <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")

    positive = ("min_duration", "min_voiced_duration", "pitch_split_cents",
                "pitch_split_hold", "stable_tolerance_cents")
    for key in positive:
        if cfg[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    for key in ("max_gap", "max_pitch_mad_cents"):
        if cfg[key] < 0:
            raise ValueError(f"{key} cannot be negative.")

    if not 0 <= cfg["conf_exit"] <= cfg["conf_entry"] <= 1:
        raise ValueError("Confidence must satisfy 0 <= exit <= entry <= 1.")
    if not MODEL_MIN_HZ <= cfg["min_hz"] < cfg["max_hz"] <= MODEL_MAX_HZ:
        raise ValueError(f"Frequency range must be inside {MODEL_MIN_HZ}–{MODEL_MAX_HZ} Hz.")
    if cfg["max_hz"] < 1.04125 * cfg["min_hz"]:
        raise ValueError("Frequency range is too narrow.")
    if not 0 <= cfg["analysis_highpass_hz"] < ANALYSIS_SR / 2:
        raise ValueError("High-pass must be 0 or below 8000 Hz.")
    if cfg["min_voiced_duration"] > cfg["min_duration"]:
        raise ValueError("Minimum voiced time cannot exceed minimum duration.")
    return cfg


def _emit(callback, message):
    if callback is not None:
        callback(message)


def reset_database():
    if not SYSTEM_LOCK.acquire(blocking=False):
        raise RuntimeError("wait for analysis to finish before resetting.")
    try:
        return database.clear_all_data()
    finally:
        SYSTEM_LOCK.release()


def _fingerprint(cfg):
    settings = {key: value for key, value in cfg.items() if key != "recursive"}
    payload = {"version": ANALYZER_VERSION, "swift_f0": "0.3.0", "settings": settings}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _signature(path, fingerprint):
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "settings": fingerprint}


def _find_files(directory, recursive):
    if recursive:
        groups = ((root, names) for root, _, names in os.walk(directory))
    else:
        groups = [(directory, os.listdir(directory))]

    return sorted(
        os.path.abspath(os.path.join(root, name))
        for root, names in groups for name in names
        if name.lower().endswith(VALID_EXTENSIONS)
        and os.path.isfile(os.path.join(root, name))
    )


def _analysis_audio(path, cfg):
    # keep only full-length mono 16 kHz audio; export native audio separately
    y, _ = librosa.load(path, sr=ANALYSIS_SR, mono=True, dtype=np.float32)
    if y.size < 2 or not np.all(np.isfinite(y)):
        raise ValueError("Audio is empty, too short, or contains invalid samples!!!!!!!!!!!!!")

    y -= np.mean(y)
    if cfg["analysis_highpass_hz"] > 0:
        sos = butter(4, cfg["analysis_highpass_hz"], btype="highpass", fs=ANALYSIS_SR, output="sos")
        y = sosfiltfilt(sos, y, padlen=min(15, len(y) - 1)).astype(np.float32)
    return y


def _frame_rms_db(audio, timestamps):
    centers = np.clip(np.rint(timestamps * ANALYSIS_SR).astype(np.int64), 0, len(audio) - 1)
    starts, ends = np.maximum(0, centers - 320), np.minimum(len(audio), centers + 321)
    cumulative = np.empty(len(audio) + 1, dtype=np.float64)
    cumulative[0] = 0
    np.cumsum(np.square(audio, dtype=np.float64), out=cumulative[1:])
    power = (cumulative[ends] - cumulative[starts]) / np.maximum(1, ends - starts)
    return 10 * np.log10(np.maximum(power, 1e-16))


def _weighted_median(values, weights):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    if weights.sum() <= 0:
        return float(np.median(values))
    index = np.searchsorted(np.cumsum(weights), weights.sum() / 2)
    return float(values[min(int(index), len(values) - 1)])


def hz_to_midi_and_cents(hz, min_hz, max_hz):
    if not np.isfinite(hz) or not min_hz <= hz <= max_hz:
        return None, 0.0
    fractional = 69 + 12 * np.log2(hz / 440)
    note = int(np.floor(fractional + 0.5))
    return (note, round(float((fractional - note) * 100), 2)) if 0 <= note <= 127 else (None, 0.0)


def _segments(times, hz, confidence, rms, cfg):
    valid = (
        np.isfinite(hz) & np.isfinite(confidence)
        & (hz >= cfg["min_hz"]) & (hz <= cfg["max_hz"])
        & (confidence >= cfg["conf_exit"]) & (rms >= cfg["min_rms_db"])
    )
    cents = np.full(len(hz), np.nan)
    cents[valid] = 1200 * np.log2(hz[valid] / 440)
    active, pending = [], []

    for i, timestamp in enumerate(times):
        if active:
            last_seen = pending[-1] if pending else active[-1]
            if timestamp - times[last_seen] > cfg["max_gap"] + 1e-9:
                yield np.asarray(active, dtype=np.int64)
                active, pending = [], []

        if not valid[i]:
            pending = []
            continue
        if not active:
            if confidence[i] >= cfg["conf_entry"]:
                active = [i]
            continue

        reference = np.median(cents[active[-25:]])
        if abs(cents[i] - reference) < cfg["pitch_split_cents"]:
            active.append(i)
            pending = []
            continue

        if pending and abs(cents[i] - np.median(cents[pending])) <= cfg["pitch_split_cents"] / 2:
            pending.append(i)
        else:
            pending = [i]

        if timestamp - times[pending[0]] >= cfg["pitch_split_hold"]:
            yield np.asarray(active, dtype=np.int64)
            entry = next((j for j, index in enumerate(pending)
                          if confidence[index] >= cfg["conf_entry"]), None)
            active = pending[entry:] if entry is not None else []
            pending = []

    if active:
        yield np.asarray(active, dtype=np.int64)


def _periodicity(audio, start, end, centers, root_hz):
    first, last = max(0, int(start * ANALYSIS_SR)), min(len(audio), int(end * ANALYSIS_SR))
    period = ANALYSIS_SR / root_hz
    low = max(1, int(np.floor(period * 0.96)))
    high = max(low, int(np.ceil(period * 1.04)))
    size = min(max(1280, int(np.ceil(4 * period))), last - first)
    if size <= 2 * high:
        return 0.0

    scores = []
    positions = np.unique(np.linspace(0, len(centers) - 1, min(5, len(centers))).astype(int))
    for position in positions:
        left = int(centers[position] * ANALYSIS_SR) - size // 2
        left = max(first, min(left, last - size))
        window = audio[left:left + size].astype(np.float64)
        window -= window.mean()
        best = 0.0

        for lag in range(low, high + 1):
            a, b = window[:-lag], window[lag:]
            denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
            if denominator > 1e-15:
                best = max(best, float(np.dot(a, b) / denominator))
        scores.append(best)
    return float(np.median(scores))


def _assess(indices, times, hz, confidence, audio, duration, step, cfg):
    first, last = int(indices[0]), int(indices[-1])
    start = float(times[first])
    end = min(duration, float(times[last + 1] if last + 1 < len(times) else times[last] + step))
    support = float(np.maximum(0, np.minimum(times[indices] + step, end) - times[indices]).sum())
    voiced = len(indices) / (last - first + 1)

    if end - start < cfg["min_duration"]:
        return None, "too_short"
    if support < cfg["min_voiced_duration"]:
        return None, "too_little_voiced_audio"
    if voiced < cfg["min_voiced_fraction"]:
        return None, "too_many_dropouts"

    pitches = 1200 * np.log2(hz[indices] / 440)
    center = _weighted_median(pitches, confidence[indices])
    deviations = np.abs(pitches - center)
    mad = float(np.median(deviations))
    stable = float(np.mean(deviations <= cfg["stable_tolerance_cents"]))

    if stable < cfg["min_stable_fraction"]:
        return None, "unstable_pitch"
    if mad > cfg["max_pitch_mad_cents"]:
        return None, "pitch_spread_too_wide"

    root = float(440 * 2 ** (center / 1200))
    note, cents = hz_to_midi_and_cents(root, cfg["min_hz"], cfg["max_hz"])
    if note is None:
        return None, "invalid_root"

    periodicity = None
    if cfg["min_periodicity"] > 0:
        periodicity = _periodicity(audio, start, end, times[indices], root)
        if periodicity < cfg["min_periodicity"]:
            return None, "weak_periodicity"

    return {
        "start_time": start, "end_time": end, "primary_note": note, "cents": cents,
        "root_hz": root, "voiced_fraction": voiced, "stable_fraction": stable,
        "pitch_mad_cents": mad, "periodicity": periodicity,
    }, None


def _export(source, path, segment, cfg):
    sr = source.samplerate
    start, end = segment["start_time"], segment["end_time"]
    first = max(0, int(np.floor((start - cfg["pad_before"]) * sr)))
    last = min(source.frames, int(np.ceil((end + cfg["pad_after"]) * sr)))
    if last <= first:
        raise ValueError("Computed an empty snippet.")

    filename = f"{os.path.splitext(os.path.basename(path))[0][:80]}_{uuid.uuid4().hex}.wav"
    output = os.path.join(database.ASSETS_DIR, filename)

    metadata = {
        "snippet_path": output, "source_file": path,
        "primary_note": segment["primary_note"], "cents": segment["cents"],
        "detected_notes": [segment["primary_note"]],
        "pad_before": max(0.0, start - first / sr),
        "pad_after": max(0.0, last / sr - end),
        "note_start_time": start, "note_duration": end - start,
        **{key: segment[key] for key in (
            "root_hz", "voiced_fraction", "stable_fraction", "pitch_mad_cents", "periodicity"
        )},
    }

    try:
        source.seek(first)
        with sf.SoundFile(output, "w", samplerate=sr, channels=source.channels, subtype="FLOAT") as target:
            remaining = last - first
            while remaining:
                block = source.read(min(65536, remaining), dtype="float32", always_2d=True)
                if not len(block):
                    raise IOError("uhh")
                if not np.all(np.isfinite(block)):
                    raise ValueError("goofy snippet")
                target.write(block)
                remaining -= len(block)
    except Exception:
        try:
            os.remove(output)
        except OSError:
            pass
        raise
    return metadata


def _cleanup(paths, callback):
    try:
        for warning in database.cleanup_unreferenced_assets(paths):
            _emit(callback, f"[CLEANUP WARNING] {warning}")
    except Exception as exc:
        _emit(callback, f"[CLEANUP WARNING] {exc}")


def _analyze_file(path, signature, cfg, detector, callback):
    metadata, rejected = [], Counter()
    candidates, committed = 0, False

    try:
        with sf.SoundFile(path) as source:
            duration = source.frames / source.samplerate
            audio = _analysis_audio(path, cfg)
            result = detector.detect(audio, ANALYSIS_SR, fmin=cfg["min_hz"], fmax=cfg["max_hz"])
            times = np.asarray(result.timestamps, dtype=np.float64)
            hz = np.asarray(result.pitch_hz, dtype=np.float64)
            confidence = np.asarray(result.confidence, dtype=np.float64)
            del result

            if not len(times) == len(hz) == len(confidence):
                raise RuntimeError("Detector returned inconsistent array lengths.")
            if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
                raise RuntimeError("Detector returned invalid timestamps.")

            mask = (times >= 0) & (times < duration)
            times, hz, confidence = times[mask], hz[mask], confidence[mask]
            step = float(np.median(np.diff(times))) if len(times) > 1 else 0.016

            if len(times):
                rms = _frame_rms_db(audio, times)
                for indices in _segments(times, hz, confidence, rms, cfg):
                    candidates += 1
                    segment, reason = _assess(indices, times, hz, confidence, audio, duration, step, cfg)
                    if reason:
                        rejected[reason] += 1
                    else:
                        metadata.append(_export(source, path, segment, cfg))

        if _signature(path, signature["settings"]) != signature:
            raise RuntimeError("source changed during analysis; previous samples were not replaced.")

        old_paths = database.replace_file_analysis(path, signature, metadata)
        committed = True
        _cleanup(old_paths, callback)
        return len(metadata), candidates, rejected

    except Exception:
        if not committed and metadata:
            _cleanup([item["snippet_path"] for item in metadata], callback)
        raise


def analyze_directory(directory_path, config=None, progress_callback=None, stop_event=None):
    cfg = validate_config(config)
    directory = os.path.abspath(directory_path)
    if not os.path.isdir(directory):
        raise ValueError("Please select a reaaaal existing directory")
    if not SYSTEM_LOCK.acquire(blocking=False):
        raise RuntimeError("something is already running i think, wait a bit.")

    try:
        database.init_db()
        files = _find_files(directory, cfg["recursive"])
        summary = {"processed": 0, "skipped": 0, "errors": 0, "snippets": 0}
        if not files:
            _emit(progress_callback, "No supported audio files found.")
            return summary

        fingerprint, detector = _fingerprint(cfg), SwiftF0()
        for number, path in enumerate(files, 1):
            if stop_event is not None and stop_event.is_set():
                _emit(progress_callback, "Stopped between files.")
                break

            name = os.path.basename(path)
            try:
                signature = _signature(path, fingerprint)
                if database.is_analysis_current(path, signature):
                    summary["skipped"] += 1
                    _emit(progress_callback, f"SKIP: {name} — unchanged source and settings.")
                    continue

                _emit(progress_callback, f"[{number}/{len(files)}] Analyzing: {name}")
                saved, candidates, rejected = _analyze_file(path, signature, cfg, detector, progress_callback)
                summary["processed"] += 1
                summary["snippets"] += saved

                message = f"SUCCESS: {name} — {saved} saved, {candidates} candidates."
                if rejected:
                    message += " Rejected: " + ", ".join(f"{key}={value}" for key, value in sorted(rejected.items()))
                if not saved:
                    message += " No accepted samples; previous snippets for this source were removed."
                _emit(progress_callback, message)

            except Exception as exc:
                summary["errors"] += 1
                _emit(progress_callback, f"ERROR: {name}: {exc}")

        _emit(progress_callback, "Finished — " + ", ".join(f"{key}={value}" for key, value in summary.items()))
        return summary
    finally:
        SYSTEM_LOCK.release()