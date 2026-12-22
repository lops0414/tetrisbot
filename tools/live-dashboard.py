#!/usr/bin/env python3
"""Live training/eval dashboard over HTTP (no dependencies)."""
import argparse, json, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PIECES = "IOTSZJL"

def latest_round(run_dir: Path):
    files = sorted(run_dir.glob("round*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        return None

def last_line(path: Path):
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", "replace").splitlines()
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
    except Exception:
        return None
    return None

HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>TetrisBot Training</title>
<style>
body{background:#0d1117;color:#c9d1d9;font:14px/1.4 system-ui,Segoe UI,sans-serif;margin:0;padding:18px}
h1{font-size:18px;margin:0 0 12px;color:#58a6ff}
.wrap{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}
.board{display:grid;grid-template-columns:repeat(10,22px);grid-template-rows:repeat(20,22px);gap:1px;background:#30363d;padding:4px;border-radius:6px;outline:none;border:0;width:max-content;height:max-content;overflow:hidden}
.cell{background:#161b22;border-radius:2px}
.cell.on{background:#3fb950;box-shadow:inset 0 0 0 1px #2ea043}
.panel{min-width:300px;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
table{border-collapse:collapse;width:100%}td,th{padding:3px 6px;border-bottom:1px solid #21262d;text-align:left}
.ok{color:#3fb950}.bad{color:#f85149}
.big{font-size:22px;color:#58a6ff}
.piece{display:inline-block;min-width:22px;padding:2px 6px;margin:2px;background:#21262d;border-radius:4px;text-align:center}
.phase{display:inline-block;padding:2px 8px;border-radius:12px;background:#21262d;color:#d29922;margin-left:8px}.phase.gen{color:#d29922}.phase.train{color:#3fb950}.phase.eval{color:#58a6ff}.phase.done{color:#8b949e}
</style></head><body>
<h1>TetrisBot · Live Training</h1>
<div class="wrap">
  <div>
    <div class="panel" style="margin-bottom:12px">
      <div>Round <span id="round" class="big">-</span> <span id="pass"></span> <span id="phase" class="phase">-</span></div>
      <div>game <span id="game">-</span> · move <span id="move">-</span> · H <span id="mh">-</span></div>
    </div>
    <div id="board" class="board"></div>
  </div>
  <div class="panel">
    <h3 style="margin-top:0">Pieces</h3>
    <div>Hold: <span id="hold" class="piece">-</span></div>
    <div>Current: <span id="cur" class="piece">-</span></div>
    <div>Next: <span id="next"></span></div>
    <h3>Live metrics</h3>
    <table id="live"></table>
  </div>
  <div class="panel">
    <h3 style="margin-top:0">Training gates</h3>
    <table id="metrics"></table>
  </div>
</div>
<script>
const cells=[];
const board=document.getElementById('board');
for(let y=0;y<20;y++)for(let x=0;x<10;x++){const d=document.createElement('div');d.className='cell';board.appendChild(d);cells.push(d);}
function piece(id){return (id>=0&&id<7)?'IOTSZJL'[id]:'-';}
function render(s){
  const l=s.live||{};
  document.getElementById('round').textContent=s.round??'-';
  document.getElementById('pass').innerHTML=s.pass===true?'<span class="ok">PASS</span>':s.pass===false?'<span class="bad">FAIL</span>':'';
  const ph=(s.status&&s.status.phase)||'-';
  const pe=document.getElementById('phase'); pe.textContent=ph; pe.className='phase '+ph;
  document.getElementById('game').textContent=l.game??'-';
  document.getElementById('move').textContent=l.move??'-';
  document.getElementById('mh').textContent=l.mh??'-';
  for(let y=0;y<20;y++){
    const row=Number(l.rows?.[y]??0);
    for(let x=0;x<10;x++) cells[(19-y)*10+x].className='cell'+(((row>>x)&1)?' on':'');
  }
  document.getElementById('hold').textContent=piece(l.hold);
  document.getElementById('cur').textContent=piece(l.cur);
  document.getElementById('next').innerHTML=(l.nq||[]).map(v=>'<span class="piece">'+piece(v)+'</span>').join('');
  const liveRows=[['atk','Atk'],['sent','Sent'],['app','APP'],['b2b','B2B%'],['t2','T2'],['t3','T3'],['combo','Combo'],['holes','Holes']];
  document.getElementById('live').innerHTML=liveRows.map(([k,n])=>`<tr><td>${n}</td><td>${l[k]??'-'}</td></tr>`).join('');
  const m=s.metrics||{}, t=s.targets||{};
  const keys=[['app','APP','>='],['b2b_pct','B2B%','>='],['t2_100','T2/100','>='],['t3_100','T3/100','>='],['combo','Combo','>='],['pc','PC','>='],['burst','Burst','>='],['cancel','Cancel','>='],['holes','Holes','<='],['survival','Survival','>=']];
  document.getElementById('metrics').innerHTML=keys.map(([k,n,op])=>{
    const v=m[k], tv=k==='holes'?t.holes_max:t[k];
    let cls=''; if(v!==undefined&&tv!==undefined) cls=(op==='>='?(v>=tv):(v<=tv))?'ok':'bad';
    return `<tr><td>${n}</td><td class="${cls}">${v??'-'}</td><td>${op} ${tv??'-'}</td></tr>`;
  }).join('');
}
try{
  const es=new EventSource('/events');
  es.onmessage=e=>{try{render(JSON.parse(e.data));}catch(_){}};
}catch(e){}
setTimeout(()=>{if(!window.__got){fetch('/api/state').then(r=>r.json()).then(render);}},1000);
</script></body></html>"""

def build_state():
    r = latest_round(Handler.run_dir) or {}
    live = last_line(Handler.live_path)
    status = None
    try:
        status = json.loads((Handler.run_dir / "status.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    targets = {}
    try:
        targets = json.loads(Handler.targets_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"round": r.get("round"), "pass": r.get("pass"),
            "metrics": r.get("metrics", {}), "targets": targets,
            "live": live, "status": status}

class Handler(BaseHTTPRequestHandler):
    run_dir = Path("runs")
    live_path = Path("runs/live.jsonl")
    targets_path = Path("tools/train-targets.json")

    def do_GET(self):
        if self.path.startswith("/events"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            import time
            try:
                for _ in range(240):
                    body = json.dumps(build_state(), ensure_ascii=False)
                    self.wfile.write(("data: " + body + chr(10) + chr(10)).encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.25)
            except Exception:
                pass
            return
        if self.path.startswith("/api/state"):
            body = json.dumps(build_state(), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--live", default="runs/live.jsonl")
    ap.add_argument("--targets", default="tools/train-targets.json")
    a = ap.parse_args()
    Handler.run_dir = Path(a.run_dir)
    Handler.live_path = Path(a.live)
    Handler.targets_path = Path(a.targets)
    print(f"http://127.0.0.1:{a.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()

if __name__ == "__main__":
    main()
