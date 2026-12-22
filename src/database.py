import json
import os
import sqlite3
import threading
from contextlib import contextmanager


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "database"))
DB_PATH = os.path.join(DB_DIR, "project_database.db")
ASSETS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "assets", "db2_snippets"))
_DB_LOCK = threading.RLock()

_FETCH_COLUMNS = (
    "id, snippet_path, primary_note, cents_deviation, detected_notes, "
    "source_file, pad_before, pad_after, note_start_time, note_duration"
)
_QUALITY_KEYS = ("root_hz", "voiced_fraction", "stable_fraction", "pitch_mad_cents", "periodicity")
_INSERT_COLUMNS = _FETCH_COLUMNS.removeprefix("id, ") + ", " + ", ".join(_QUALITY_KEYS)
_INSERT_SQL = f"INSERT INTO snippets ({_INSERT_COLUMNS}) VALUES ({', '.join(['?'] * 14)})"
_UPSERT_ANALYSIS = """
    INSERT INTO analyzed_files (file_path, file_size, file_mtime_ns, settings_hash)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(file_path) DO UPDATE SET
        file_size = excluded.file_size,
        file_mtime_ns = excluded.file_mtime_ns,
        settings_hash = excluded.settings_hash
"""


def _absolute_path(path):
    return os.path.abspath(os.fspath(path))


@contextmanager
def _connection():
    """Commit on success, roll back on error, always close."""
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _add_missing_columns(conn, table, columns):
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def init_db():
    """Create or migrate tables without deleting existing records."""
    with _DB_LOCK:
        os.makedirs(DB_DIR, exist_ok=True)
        os.makedirs(ASSETS_DIR, exist_ok=True)
        with _connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analyzed_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE, file_size INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS snippets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snippet_path TEXT, primary_note INTEGER, cents_deviation REAL,
                    detected_notes TEXT, source_file TEXT, pad_before REAL, pad_after REAL,
                    note_start_time REAL, note_duration REAL
                )
            """)
            _add_missing_columns(conn, "analyzed_files", {"file_mtime_ns": "INTEGER", "settings_hash": "TEXT"})
            _add_missing_columns(conn, "snippets", dict.fromkeys(_QUALITY_KEYS, "REAL"))
            conn.execute("CREATE INDEX IF NOT EXISTS idx_snippets_source ON snippets(source_file)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_snippets_note ON snippets(primary_note)")


def is_file_analyzed(file_path, file_size):
    """Legacy size-only check."""
    with _DB_LOCK, _connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM analyzed_files WHERE file_path = ? AND file_size = ?",
            (_absolute_path(file_path), int(file_size)),
        ).fetchone()
    return row is not None


def is_analysis_current(file_path, signature):
    with _DB_LOCK, _connection() as conn:
        row = conn.execute(
            "SELECT file_size, file_mtime_ns, settings_hash FROM analyzed_files WHERE file_path = ?",
            (_absolute_path(file_path),),
        ).fetchone()
    expected = (int(signature["size"]), int(signature["mtime_ns"]), str(signature["settings"]))
    return row == expected


def log_analyzed_file(file_path, file_size):
    """Legacy API: invalidate the newer settings/mtime signature."""
    with _DB_LOCK, _connection() as conn:
        conn.execute(_UPSERT_ANALYSIS, (_absolute_path(file_path), int(file_size), None, None))


def _snippet_values(snippet, source_file):
    quality = tuple(
        None if snippet.get(key) is None else float(snippet[key])
        for key in _QUALITY_KEYS
    )
    return (
        _absolute_path(snippet["snippet_path"]), int(snippet["primary_note"]),
        round(float(snippet["cents"]), 2), json.dumps([int(n) for n in snippet["detected_notes"]]),
        _absolute_path(source_file), float(snippet["pad_before"]), float(snippet["pad_after"]),
        float(snippet["note_start_time"]), float(snippet["note_duration"]), *quality,
    )


def save_snippet_metadata(snippet_path, primary_note, cents, detected_notes, source_file,
                          pad_before, pad_after, note_start_time, note_duration):
    """Legacy single-snippet API."""
    snippet = {
        "snippet_path": snippet_path, "primary_note": primary_note, "cents": cents,
        "detected_notes": detected_notes, "pad_before": pad_before, "pad_after": pad_after,
        "note_start_time": note_start_time, "note_duration": note_duration,
    }
    with _DB_LOCK, _connection() as conn:
        conn.execute(_INSERT_SQL, _snippet_values(snippet, source_file))


def replace_file_analysis(file_path, signature, snippets):
    """Replace one source's database rows atomically; return its old asset paths."""
    file_path = _absolute_path(file_path)
    values = [_snippet_values(snippet, file_path) for snippet in snippets]

    for row in values:
        if not os.path.isfile(row[0]):
            raise FileNotFoundError(f"New snippet asset does not exist: {row[0]}")

    with _DB_LOCK, _connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        old_paths = [
            row[0] for row in conn.execute(
                "SELECT DISTINCT snippet_path FROM snippets WHERE source_file = ?", (file_path,),
            ) if row[0]
        ]
        conn.execute("DELETE FROM snippets WHERE source_file = ?", (file_path,))
        if values:
            conn.executemany(_INSERT_SQL, values)
        conn.execute(
            _UPSERT_ANALYSIS,
            (file_path, int(signature["size"]), int(signature["mtime_ns"]), str(signature["settings"])),
        )
    return old_paths


def _is_inside_assets(path):
    root, candidate = os.path.realpath(ASSETS_DIR), os.path.realpath(_absolute_path(path))
    try:
        return candidate != root and os.path.commonpath([root, candidate]) == root
    except ValueError:
        return False


def _delete_asset(path):
    """Return a warning on failure; never delete outside the asset directory."""
    if not _is_inside_assets(path):
        return f"Refused to delete a path outside assets: {path}"
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        return f"Could not delete {path}: {exc}"
    return None


def cleanup_unreferenced_assets(paths):
    warnings = []
    with _DB_LOCK, _connection() as conn:
        referenced = {
            _absolute_path(row[0])
            for row in conn.execute("SELECT DISTINCT snippet_path FROM snippets WHERE snippet_path IS NOT NULL")
        }
        for path in set(paths):
            if not path:
                continue
            path = _absolute_path(path)
            if path not in referenced:
                warning = _delete_asset(path)
                if warning:
                    warnings.append(warning)
    return warnings


def fetch_snippets(search_text=""):
    init_db()
    query = f"SELECT {_FETCH_COLUMNS} FROM snippets"
    params = ()
    if search_text:
        query += " WHERE source_file LIKE ? OR CAST(primary_note AS TEXT) LIKE ? OR snippet_path LIKE ?"
        params = (f"%{search_text}%",) * 3
    query += " ORDER BY primary_note ASC, id ASC"

    with _DB_LOCK, _connection() as conn:
        return conn.execute(query, params).fetchall()


def fetch_snippet_quality(snippet_id):
    init_db()
    with _DB_LOCK, _connection() as conn:
        row = conn.execute(
            f"SELECT {', '.join(_QUALITY_KEYS)} FROM snippets WHERE id = ?", (int(snippet_id),),
        ).fetchone()
    return dict(zip(_QUALITY_KEYS, row)) if row is not None else None


def clear_all_data():
    """Clear rows and generated assets. ASSETS_DIR must be dedicated to snippets."""
    warnings = []
    with _DB_LOCK:
        init_db()
        with _connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM snippets")
            conn.execute("DELETE FROM analyzed_files")

        for filename in os.listdir(ASSETS_DIR):
            generated = (
                filename.lower().endswith(".wav")
                or filename == ".analyzer_cache.json"
                or (filename.startswith(".analyzer_cache.json.") and filename.endswith(".tmp"))
            )
            path = os.path.join(ASSETS_DIR, filename)
            if generated and os.path.isfile(path):
                warning = _delete_asset(path)
                if warning:
                    warnings.append(warning)
    return warnings