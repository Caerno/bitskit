"""One JSON line to a usage log: a path (appended) or a callable taking the dict. Never raises: a failing log is a warning."""
import json, time, warnings

LOG_VERSION = 1  # format of a log line: search / turn / step


def emit(sink, rec):
    if not sink: return
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "v": LOG_VERSION, **rec}
    try:
        if callable(sink): sink(rec); return
        with open(sink, "a", encoding="utf-8") as fh: fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        warnings.warn(f"bitskitten usage log not written: {e}")
