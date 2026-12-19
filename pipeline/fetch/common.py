"""Shared helpers for the observational pipeline: event registry, downloads, manifest."""
import json, hashlib, time
from pathlib import Path
import requests

PIPE = Path(__file__).resolve().parent.parent          # severe-storm-project/pipeline
EVENTS_DIR = PIPE / "events"
STORE = PIPE / "store"
MANIFEST = STORE / "manifest.jsonl"

def load_events():
    """All event configs in events/ (single source of truth for fetches)."""
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(EVENTS_DIR.glob("*.json"))]

def load_event(event_id):
    p = EVENTS_DIR / f"{event_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"no event config: {p}")
    return json.loads(p.read_text(encoding="utf-8"))

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, dest, retries=3, timeout=60):
    """Streaming download with retries; records a manifest line. Returns dest."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                n = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk); n += len(chunk)
            tmp.replace(dest)
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "source": url, "dest": str(dest.relative_to(PIPE)),
                   "bytes": n, "sha256": sha256(dest)}
            with open(MANIFEST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            return dest
        except Exception as e:                      # noqa: BLE001
            last_err = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed after {retries} tries: {url}: {last_err}")