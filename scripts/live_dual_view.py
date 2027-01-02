"""Local-only dual live view: training console + real MuJoCo viewer.

Uses two loopback frame streams (8765 real MuJoCo, 8766 real training console)
and serves one auto-refreshing page on 127.0.0.1:8767. No desktop capture and
no images leave this machine.
"""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os

TRAIN_LOG = Path(__file__).resolve().parent.parent / "logs" / "live_demo_gentle_train.log"
CODE_FILE = Path(os.environ.get("LIVE_CODE_FILE", "experiments/m2_sim/train_m2_18_residual_variants.py"))
if not CODE_FILE.is_absolute(): CODE_FILE = Path(__file__).resolve().parent.parent / CODE_FILE


HTML = """<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>JEPA 实时：训练 + MuJoCo</title>
<style>body{margin:0;background:#07101d;color:#e6f0ff;font-family:Segoe UI,Microsoft YaHei,sans-serif}header{padding:12px 18px;background:#0d1c31;display:flex;align-items:center;gap:18px}h1{font-size:18px;margin:0} .hint{color:#9fb3cc;font-size:13px}.row{display:grid;grid-template-columns:1fr 1.7fr;gap:12px;padding:12px}.card{background:#0d1c31;border:1px solid #233b59;border-radius:12px;overflow:hidden}.card h2{font-size:14px;margin:0;padding:9px 12px;background:#10243d;color:#7fd6ff}.card img{display:block;width:100%;height:auto;background:#000}.foot{padding:10px 18px;color:#9fb3cc;font-size:12px}#status{font-size:12px;color:#9fd6b0}img{transition:opacity .2s}</style></head>
<body><header><h1>JEPA-Grasp 实时工作台</h1><span class="hint">左：真实训练控制台 epoch loss · 右：真实 MuJoCo 原生查看器回放 M2.12 beam MPC 从 home 抓起</span><span id="status">连接中…</span></header>
<div class="row"><div class="card"><h2 id="trainhead">当前运行代码（真实源码）+ 实时输出（M2.19路由beam评估；旧训练结果日志不覆盖）</h2><pre id="trainlog" style="margin:0;padding:14px;height:900px;overflow:auto;background:#050b14;color:#d8ecff;font:12px Consolas,monospace;white-space:pre-wrap">正在读取真实源码与输出…</pre></div><div class="card"><h2>仿真：原生 MuJoCo 回放 M2.12 beam MPC（真实物理步进，非重新规划）</h2><img id="sim" alt="MuJoCo live"></div></div>
<div class="foot">本页仅本机回环可见；每 350ms 刷新的是当前真实窗口画面，不是预录视频。仿真为已保存动作序列的真实 MuJoCo 回放；当前 M2.12 正式成绩仍是 21/21、总486步。</div>
<script>
const trainlog=document.getElementById('trainlog'), sim=document.getElementById('sim'), status=document.getElementById('status');
let lastLog='';
function tick(){const t=Date.now(); sim.src='http://127.0.0.1:8775/frame.jpg?t='+t; }
async function getLog(){try{const r=await fetch('/trainlog?t='+Date.now());const s=await r.text();if(s!==lastLog){lastLog=s;trainlog.textContent=s;trainlog.scrollTop=trainlog.scrollHeight;}}catch(e){}}
setInterval(tick,350); tick(); setInterval(getLog,450); getLog();
setInterval(async()=>{try{const b=await fetch('http://127.0.0.1:8775/status').then(r=>r.json());status.textContent=`真实MuJoCo帧 ${b.frames} · ${b.title||'等待 MuJoCo'}`;}catch(e){status.textContent='等待仿真流…';}},1000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass
    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = HTML.encode("utf-8"); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        elif self.path.split("?")[0] == "/trainlog":
            code = CODE_FILE.read_text(encoding="utf-8", errors="replace") if CODE_FILE.exists() else "源码文件不存在"
            log = TRAIN_LOG.read_text(encoding="utf-8", errors="replace") if TRAIN_LOG.exists() else "等待真实输出…"
            body = ("================ 真实源码：" + str(CODE_FILE.name) + " ================\n" + code + "\n\n================ 实时输出（真实运行 stdout） ================\n" + log).encode("utf-8"); self.send_response(200); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8767), Handler).serve_forever()
