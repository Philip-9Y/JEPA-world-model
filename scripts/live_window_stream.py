"""Localhost-only live view of an actual Windows console window.

Pillow captures the chosen window by HWND (not the whole desktop) about 5 times
per second. A tiny HTTP server exposes the latest JPEG as an MJPEG stream so the
user can watch the real terminal operations in a browser at 127.0.0.1:8765.
Nothing is uploaded; bind address is loopback only.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
import time

from PIL import ImageGrab


def find_window(substring: str) -> int | None:
    user32 = ctypes.windll.user32
    found: list[int] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    @EnumProc
    def callback(hwnd, lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 2)
                user32.GetWindowTextW(hwnd, buf, n + 2)
                if substring.lower() in buf.value.lower():
                    found.append(int(hwnd))
        return True
    user32.EnumWindows(callback, 0)
    return found[0] if found else None


class SharedFrame:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.hwnd: int | None = None
        self.title = ""
        self.width = 0
        self.height = 0
        self.frames = 0
        self.last_at = 0.0
        self.last_error = ""

    def snapshot(self):
        with self.lock:
            return self.jpeg, {"hwnd": self.hwnd, "title": self.title, "width": self.width, "height": self.height, "frames": self.frames, "last_at": self.last_at, "last_error": self.last_error}


def capture_loop(shared: SharedFrame, title_substr: str, fps: float, quality: int, x: int = 1010, y: int = 70, width: int = 0, height: int = 0):
    global frame_count
    user32 = ctypes.windll.user32
    user32.SetProcessDPIAware()
    frames = 0
    while True:
        try:
            hwnd = find_window(title_substr)
            if not hwnd:
                with shared.lock:
                    shared.last_error = f"waiting for window containing: {title_substr}"
                time.sleep(0.3)
                continue
            # Console windows do not render through PrintWindow (it returns a
            # black bitmap). Capture the visible screen rectangle of this one
            # console window instead. The window is raised briefly so it is
            # not hidden by other apps; only this window's bbox is grabbed.
            # Put our own console on the right side and keep it above other
            # apps while shared; the left side of the desktop stays available
            # for the user's browser viewing this loopback stream.
            # Our own viewer windows are sometimes auto-minimized by the
            # desktop shell; restore only this target window (never a user app).
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            # Configurable position/size lets two loopback streams show a
            # training console on the left and real MuJoCo on the right
            # without one window covering the other (still topmost, still only
            # each target window's own bbox is grabbed, never the whole desktop).
            flags = 0x0001 if (width <= 0 or height <= 0) else 0  # SWP_NOSIZE for default; 0 = topmost + move + resize
            user32.SetWindowPos(hwnd, -1, x, y, width if width > 0 else 0, height if height > 0 else 0, flags)
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            x, y = max(0, rect.left), max(0, rect.top)
            r, b = min(user32.GetSystemMetrics(0), rect.right), min(user32.GetSystemMetrics(1), rect.bottom)
            im = ImageGrab.grab(bbox=(x, y, r, b), all_screens=True)
            buf = BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=False)
            txt = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, txt, 512)
            with shared.lock:
                shared.jpeg = buf.getvalue(); shared.hwnd = hwnd; shared.title = txt.value
                shared.width, shared.height = im.size; shared.frames += 1; shared.last_at = time.time(); shared.last_error = ""
            frames += 1
        except Exception as exc:
            with shared.lock:
                shared.last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.2)
        time.sleep(max(0.02, 1.0 / fps))
    return frames


HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>AGENT LIVE · 实际电脑操作屏幕</title>
<style>
body{margin:0;background:#0b0d10;color:#d7dde8;font-family:Segoe UI,Microsoft YaHei UI,sans-serif}
header{padding:12px 18px;background:#161b22;border-bottom:1px solid #30363d;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.dot{width:11px;height:11px;border-radius:50%;background:#f85149;display:inline-block;margin-right:6px;animation:blink 1s infinite}
@keyframes blink{50%{opacity:.3}}
h1{font-size:17px;margin:0;font-weight:650}.small{color:#8b949e;font-size:13px}
.wrap{padding:12px;display:flex;justify-content:center}
img{width:min(96vw,1560px);height:auto;border:1px solid #30363d;border-radius:5px;background:#000}
.foot{padding:0 18px 16px;color:#8b949e;font-size:13px;line-height:1.7}
code{background:#161b22;padding:2px 6px;border-radius:4px;color:#c9d1d9}
</style></head><body>
<header><h1><span class="dot"></span>AGENT LIVE — 这是我的真实控制台窗口实时屏幕</h1><span class="small" id="meta">连接中…</span></header>
<div class="wrap"><img src="/stream" alt="live actual console window"></div>
<div class="foot">这是本机回环地址 <code>127.0.0.1</code> 上的实时窗口抓取（约 5 帧/秒），不是训练指标仪表盘，也不是录屏回放；画面来自被捕获的 PowerShell 控制台窗口 HWND，只抓这个窗口，不抓你的整个桌面。<br>你在上面应能看到：正在一行行写出的代码、真实 PyTorch 训练输出、真实 MuJoCo 闭环输出。停止：创建停止文件 <code>logs/stop_agent_live.txt</code>，或告诉我停止。</div>
<script>setInterval(async()=>{try{const s=await(await fetch('/status')).json();document.getElementById('meta').textContent=`window ${s.hwnd} · ${s.width}×${s.height} · ${s.frames} frames · ${s.title}`;}catch(e){document.getElementById('meta').textContent='连接中断';}},700);</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="AGENT_LIVE_DSH")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--x", type=int, default=1010); ap.add_argument("--y", type=int, default=70)
    ap.add_argument("--width", type=int, default=0); ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--evidence", default="")
    args = ap.parse_args()
    shared = SharedFrame()
    threading.Thread(target=capture_loop, args=(shared, args.title, args.fps, args.quality, args.x, args.y, args.width, args.height), daemon=True, name="real-window-capture").start()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a): pass
        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
            elif path == "/status":
                _, st = shared.snapshot(); body = json.dumps(st).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif path == "/frame.jpg":
                with shared.lock:
                    jpg = shared.jpeg
                if not jpg:
                    self.send_response(503); self.end_headers(); self.wfile.write(b"waiting for target window")
                else:
                    self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(jpg))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(jpg)
            elif path == "/stream":
                self.send_response(200); self.send_header("Age", "0"); self.send_header("Cache-Control", "no-cache, private"); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
                last = 0
                try:
                    while True:
                        with shared.lock:
                            jpg = shared.jpeg; frames = shared.frames
                        if jpg and frames != last:
                            last = frames
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_response(404); self.end_headers()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="live-viewer-http").start()
    print(f"LOCAL ONLY live viewer: http://127.0.0.1:{args.port}/  (capture title containing {args.title!r}; {args.fps} fps)", flush=True)
    last_write = 0.0
    try:
        while True:
            time.sleep(1.0)
            if args.evidence and time.time() - last_write > 1.5:
                with shared.lock:
                    jpg = shared.jpeg
                if jpg:
                    with open(args.evidence, "wb") as f:
                        f.write(jpg)
                    last_write = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
