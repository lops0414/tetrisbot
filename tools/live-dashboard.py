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

HTML = (Path(__file__).with_name("dashboard.html")).read_text(encoding="utf-8")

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
