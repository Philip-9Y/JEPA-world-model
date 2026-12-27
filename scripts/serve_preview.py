#!/usr/bin/env python3
"""Local live preview server for the JEPA-Grasp project website.

- Serves the REPOSITORY ROOT so existing relative links keep working.
- Injects a tiny no-cache reload script into HTML responses only (files on
  disk are not modified).
- Watches reports/*.json + experiments/m1_toy + reports; when report JSONs
  change, automatically runs export_project_dashboard and reloads the browser.

Usage from repo root:
    .venv\\Scripts\\python.exe scripts\\serve_preview.py
    .venv\\Scripts\\python.exe scripts\\serve_preview.py --port 8765
Open http://127.0.0.1:8765/ (it redirects to experiments/m1_toy/index.html).
For LAN-only access: --host 0.0.0.0 (may trigger Windows Firewall prompt).
Public internet access uses GitHub Pages built by .github/workflows/pages.yml.
"""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
WATCH_DIRS = [ROOT / "experiments/m1_toy", ROOT / "reports"]
SUFFIXES = {".html", ".js", ".css", ".json", ".md", ".png", ".gif", ".jpg", ".jpeg", ".svg", ".webp"}
RELOAD_TAG = """<script data-jepa-live-reload>
(() => {
  let first = null;
  async function tick() {
    try {
      const r = await fetch('/__preview_version__', {cache: 'no-store'});
      const j = await r.json();
      if (first === null) first = j.version;
      else if (j.version !== first) location.reload();
    } catch (e) {}
  }
  tick();
  setInterval(tick, 1000);
})();
</script>
"""


def watch_files():
    for d in WATCH_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() in SUFFIXES:
                yield p


def signature(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        try:
            st = p.stat()
        except FileNotFoundError:
            continue
        h.update(f"{p.relative_to(ROOT)}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def source_signature() -> str:
    return signature(sorted((ROOT / "reports").glob("*.json")))


class LiveState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.version = signature(watch_files())
        self.source = source_signature()
        self.last_export_ok = None
        self.last_export_detail = "not run yet"
        self.stop = threading.Event()

    def get_version(self) -> str:
        with self.lock:
            return self.version

    def run_export(self) -> None:
        print("[preview] reports JSON changed → re-exporting project_dashboard_data.js ...", flush=True)
        r = subprocess.run(
            [sys.executable, "-m", "experiments.m1_toy.export_project_dashboard"],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        if r.returncode == 0:
            with self.lock:
                self.last_export_ok = True
                self.last_export_detail = time.strftime("%H:%M:%S")
            print("[preview] dashboard re-export OK", flush=True)
        else:
            with self.lock:
                self.last_export_ok = False
                self.last_export_detail = r.stderr.strip()[-500:]
            print("[preview] dashboard re-export FAILED:\n" + r.stderr[-1000:], flush=True)

    def watch_loop(self, auto_export: bool) -> None:
        while not self.stop.wait(1.0):
            src = source_signature()
            with self.lock:
                src_changed = src != self.source
                if src_changed:
                    self.source = src
            if src_changed and auto_export:
                try:
                    self.run_export()
                except Exception as e:  # keep preview alive; surface error in console
                    with self.lock:
                        self.last_export_ok = False
                        self.last_export_detail = f"{type(e).__name__}: {e}"
                    print(f"[preview] exporter exception: {type(e).__name__}: {e}", flush=True)
            new_version = signature(watch_files())
            with self.lock:
                if new_version != self.version:
                    self.version = new_version
                    print(f"[preview] change detected → live reload version {new_version}", flush=True)


class PreviewHandler(SimpleHTTPRequestHandler):
    def end_headers(self):  # no cache: always show latest local snapshot
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/experiments/m1_toy/index.html")
            self.end_headers()
            return
        if path == "/__preview_version__":
            with self.server.state.lock:
                payload = {
                    "version": self.server.state.version,
                    "export_ok": self.server.state.last_export_ok,
                    "export_detail": self.server.state.last_export_detail,
                }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        local = Path(self.translate_path(self.path))
        if local.suffix.lower() == ".html" and local.is_file():
            raw = local.read_bytes().decode("utf-8", errors="replace")
            if "</body>" in raw:
                raw = raw.replace("</body>", RELOAD_TAG + "</body>", 1)
            body = raw.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()

    def log_message(self, fmt, *args):
        # Keep console noise low: only errors/404 etc.
        if args and str(args[1] if len(args) > 1 else args[0]).startswith(("4", "5")):
            print("[preview] " + (fmt % args), flush=True)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Live local preview for JEPA-Grasp site")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-watch", action="store_true", help="Disable file watch/live reload")
    parser.add_argument("--no-auto-export", action="store_true", help="Watch/live-reload only; do not rerun exporter on report changes")
    parser.add_argument("--open", action="store_true", help="Open the overview in the default browser after the server starts")
    args = parser.parse_args()
    state = LiveState()
    handler = partial(PreviewHandler, directory=str(ROOT))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.state = state
    if not args.no_watch:
        threading.Thread(target=state.watch_loop, args=(not args.no_auto_export,), daemon=True).start()
    print("JEPA-Grasp live preview server", flush=True)
    print(f"  overview : http://127.0.0.1:{args.port}/experiments/m1_toy/index.html", flush=True)
    print(f"  evidence : http://127.0.0.1:{args.port}/experiments/m1_toy/evidence.html", flush=True)
    print(f"  lab      : http://127.0.0.1:{args.port}/experiments/m1_toy/model_lab.html", flush=True)
    print(f"  watching : {[str(d.relative_to(ROOT)) for d in WATCH_DIRS]} | auto-export reports JSON={not args.no_auto_export and not args.no_watch}", flush=True)
    print("Press Ctrl+C to stop. Public site uses GitHub Pages (see README).", flush=True)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}/experiments/m1_toy/index.html")).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[preview] stopping ...", flush=True)
    finally:
        state.stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
