#!/usr/bin/env python3
"""Minimal zero-dependency HTTP/SSE backend for TetrisBot Live Dashboard."""
import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML_PATH = Path(__file__).with_name("dashboard.html")


def read_json(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def load_rounds(run_dir: Path):
    rounds = []
    for p in run_dir.glob("round*.json"):
        m = re.match(r"round(\d+)\.json$", p.name)
        if not m:
            continue
        data = read_json(p)
        if isinstance(data, dict):
            data.setdefault("round", int(m.group(1)))
            rounds.append(data)
    rounds.sort(key=lambda r: r.get("round", 0))
    return rounds


def last_jsonl(path: Path):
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


def build_state(run_dir: Path, live_path: Path, targets_path: Path):
    rounds = load_rounds(run_dir)
    latest = rounds[-1] if rounds else {}
    return {
        "round": latest.get("round"),
        "pass": latest.get("pass"),
        "metrics": latest.get("metrics", {}),
        "rounds": rounds[-50:],
        "targets": read_json(targets_path) or {},
        "live": last_jsonl(live_path),
        "status": read_json(run_dir / "status.json"),
        "train": read_json(run_dir / "train_progress.json"),
        "ts": int(time.time() * 1000),
    }


class Handler(BaseHTTPRequestHandler):
    run_dir = Path("runs")
    live_path = Path("runs/live.jsonl")
    targets_path = Path("tools/train-targets.json")

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/events"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    payload = json.dumps(
                        build_state(self.run_dir, self.live_path, self.targets_path),
                        ensure_ascii=False,
                    )
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return

        if self.path.startswith("/api/state"):
            body = json.dumps(
                build_state(self.run_dir, self.live_path, self.targets_path),
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        body = HTML_PATH.read_text(encoding="utf-8").encode("utf-8")
        self._send(200, "text/html; charset=utf-8", body)

    def log_message(self, *args):
        pass


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    def handle_error(self, request, client_address):
        # 浏览器关闭 SSE/刷新时 Windows 会抛 10053，静默处理
        pass

class QuietServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--live", default="runs/live.jsonl")
    ap.add_argument("--targets", default="tools/train-targets.json")
    a = ap.parse_args()
    Handler.run_dir = Path(a.run_dir)
    Handler.live_path = Path(a.live)
    Handler.targets_path = Path(a.targets)
    print(f"Dashboard listening on http://{a.host}:{a.port}/", flush=True)
    QuietServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
