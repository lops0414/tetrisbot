#!/usr/bin/env python3
"""Minimal zero-dependency HTTP/SSE backend for TetrisBot Live Dashboard (LAN-ready + GPU telemetry)."""
import argparse
import atexit
import json
import os
import re
import socket
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOT_EXE = ROOT / "bin" / "Release" / "bot_experiment.exe"
ZZZ_WORKER = ROOT / "bin-x86" / "Release" / "zzz_worker_x86.exe"
ZZZ_DLL = ROOT / "misamino_fix" / "zzz_toj_v08.dll"
HTML_PATH = Path(__file__).with_name("dashboard.html")
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
GPU_STATE = {"util": None, "mem_used": None, "mem_total": None, "power": None, "temp": None}


class ContinuousBattlefield:
    """Endless smooth 4.5-FPS live gameplay stream (auto-reloads latest champ.nnue, <1% avg CPU)."""

    def __init__(self, run_dir: Path, eval_live_path: Path):
        self.run_dir = run_dir
        self.eval_live_path = eval_live_path
        self.demo_path = run_dir / "live_demo.jsonl"
        self.lock = threading.Lock()
        self.frames: deque[dict] = deque()
        self.current: dict | None = None
        self.game_seq = 0
        self.model_label = "Expert"
        self.proc: subprocess.Popen | None = None
        self.last_eval_key = None
        self.last_eval_change = 0.0
        atexit.register(self._cleanup)

    def _cleanup(self):
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass

    def _pick_model(self) -> tuple[Path | None, str]:
        for name in ("best.nnue", "champ.nnue"):
            p = self.run_dir / name
            if p.exists() and p.stat().st_size > 10000:
                return p, name
        cands = sorted(self.run_dir.glob("cand*.nnue"), key=lambda x: x.stat().st_mtime)
        if cands and cands[-1].stat().st_size > 10000:
            return cands[-1], cands[-1].name
        return None, "Expert MCTS"

    def _produce_loop(self):
        seed = int(time.time()) % 100000
        while True:
            with self.lock:
                buffered = len(self.frames)
            if buffered > 60:
                time.sleep(0.5)
                continue
            if not BOT_EXE.exists():
                time.sleep(2.0)
                continue
            model_path, label = self._pick_model()
            seed += 17
            self.game_seq += 1
            game_file = self.run_dir / f".demo_{os.getpid()}_{self.game_seq}.jsonl"
            if ZZZ_WORKER.exists() and ZZZ_DLL.exists():
                cmd = [
                    str(BOT_EXE), "--mode", "zzz-eval", "--eval-games", "1", "--pieces", "300",
                    "--eval-budget", "220", "--zzz-level", "8",
                    "--zzz-worker", str(ZZZ_WORKER), "--zzz-dll", str(ZZZ_DLL),
                    "--live-out", str(game_file), "--seed", str(seed), "--threads", "1",
                ]
            else:
                cmd = [
                    str(BOT_EXE), "--eval-games", "1", "--pieces", "300",
                    "--eval-budget", "180", "--live-out", str(game_file),
                    "--seed", str(seed), "--threads", "1",
                ]
            if model_path is not None:
                cmd += ["--nnue", str(model_path)]
            try:
                popen_kw = dict(cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if BELOW_NORMAL:
                    popen_kw["creationflags"] = BELOW_NORMAL
                self.proc = subprocess.Popen(cmd, **popen_kw)
                read_pos = 0
                start_t = time.time()
                while True:
                    if game_file.exists():
                        with game_file.open("rb") as f:
                            f.seek(read_pos)
                            chunk = f.read()
                            if chunk:
                                last_nl = chunk.rfind(b"\n")
                                if last_nl >= 0:
                                    read_pos += last_nl + 1
                                    text = chunk[:last_nl + 1].decode("utf-8", "replace")
                                    new_frames = []
                                    for line in text.splitlines():
                                        line = line.strip()
                                        if not line.startswith("{"):
                                            continue
                                        try:
                                            d = json.loads(line)
                                            d["game"] = self.game_seq
                                            d["source"] = "demo"
                                            d["model"] = label
                                            new_frames.append(d)
                                        except Exception:
                                            pass
                                    if new_frames:
                                        with self.lock:
                                            self.model_label = label
                                            self.frames.extend(new_frames)
                    if self.proc.poll() is not None:
                        break
                    if time.time() - start_t > 120:
                        self._cleanup()
                        break
                    time.sleep(0.20)
                try:
                    game_file.unlink(missing_ok=True)
                except Exception:
                    pass
            except Exception:
                self._cleanup()
                time.sleep(1.0)

    def _playback_loop(self):
        while True:
            with self.lock:
                if self.frames:
                    self.current = self.frames.popleft()
            time.sleep(0.22)  # Smooth ~4.5 moves/sec watchable rhythm

    def start(self):
        threading.Thread(target=self._produce_loop, daemon=True).start()
        threading.Thread(target=self._playback_loop, daemon=True).start()

    def get_frame(self):
        # Prefer live EVAL stream ONLY when runs/live.jsonl was modified in the last 3s;
        # otherwise seamlessly stream the endless ContinuousBattlefield showcase!
        now = time.time()
        if self.eval_live_path.exists():
            try:
                if now - self.eval_live_path.stat().st_mtime < 3.0:
                    eval_frame = last_jsonl(self.eval_live_path)
                    if eval_frame is not None:
                        eval_frame["source"] = "eval"
                        eval_frame["model"] = "Eval Stream"
                        return eval_frame
            except Exception:
                pass
        with self.lock:
            if self.current is not None:
                return dict(self.current)
        eval_frame = last_jsonl(self.eval_live_path)
        if eval_frame is not None:
            eval_frame["source"] = "eval"
            eval_frame["model"] = "Last Eval"
        return eval_frame


BATTLEFIELD: ContinuousBattlefield | None = None


def poll_gpu_loop():
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=2, stderr=subprocess.DEVNULL
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 5:
                    GPU_STATE.update({
                        "util": float(parts[0]), "mem_used": float(parts[1]),
                        "mem_total": float(parts[2]), "power": float(parts[3]), "temp": float(parts[4]),
                    })
        except Exception:
            pass
        time.sleep(1.5)


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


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
    live_frame = BATTLEFIELD.get_frame() if BATTLEFIELD is not None else last_jsonl(live_path)
    evo = read_json(run_dir / "evolution_state.json")
    return {
        "round": latest.get("round"),
        "pass": latest.get("pass"),
        "eval_mode": latest.get("eval_mode") or (evo.get("arena_mode") == "zzz" and "zzz_arena" or None),
        "stage": latest.get("stage") or (evo.get("stage") if evo else None),
        "generation": latest.get("generation") if latest.get("generation") is not None else (evo.get("generation") if evo else 0),
        "elo": latest.get("elo") if latest.get("elo") is not None else (evo.get("elo") if evo else None),
        "evolution": evo,
        "metrics": latest.get("metrics", {}),
        "sprint": latest.get("sprint"),
        "combat": latest.get("combat"),
        "rounds": rounds[-80:],
        "targets": read_json(targets_path) or {},
        "live": live_frame,
        "status": read_json(run_dir / "status.json"),
        "train": read_json(run_dir / "train_progress.json"),
        "gpu": dict(GPU_STATE),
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
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/events"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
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


class QuietServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--live", default="runs/live.jsonl")
    ap.add_argument("--targets", default="tools/train-targets.json")
    a = ap.parse_args()
    Handler.run_dir = Path(a.run_dir)
    Handler.live_path = Path(a.live)
    Handler.targets_path = Path(a.targets)
    global BATTLEFIELD
    BATTLEFIELD = ContinuousBattlefield(Handler.run_dir, Handler.live_path)
    BATTLEFIELD.start()
    threading.Thread(target=poll_gpu_loop, daemon=True).start()
    lan_ip = get_lan_ip()
    print(f"Dashboard listening on http://127.0.0.1:{a.port}/ and http://{lan_ip}:{a.port}/", flush=True)
    QuietServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
