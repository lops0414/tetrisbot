#!/usr/bin/env python3
"""Minimal zero-dependency HTTP/SSE backend for TetrisBot Live Dashboard (LAN-ready + GPU telemetry)."""
import argparse
import atexit
import itertools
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


def _build_shape_color_map() -> dict[tuple[tuple[int, int], ...], int]:
    """All 19 fixed tetrominoes mapped to exact piece color IDs 1..7 (I,O,T,S,Z,J,L)."""
    base = {
        1: [(0, 0), (1, 0), (2, 0), (3, 0)],          # I
        2: [(0, 0), (1, 0), (0, 1), (1, 1)],          # O
        3: [(1, 1), (0, 0), (1, 0), (2, 0)],          # T
        4: [(1, 1), (2, 1), (0, 0), (1, 0)],          # S
        5: [(0, 1), (1, 1), (1, 0), (2, 0)],          # Z
        6: [(0, 1), (0, 0), (1, 0), (2, 0)],          # J
        7: [(2, 1), (0, 0), (1, 0), (2, 0)],          # L
    }
    table: dict[tuple[tuple[int, int], ...], int] = {}
    for cid, pts in base.items():
        cur = pts
        for _ in range(4):
            mx = min(x for x, _ in cur)
            my = min(y for _, y in cur)
            norm = tuple(sorted((x - mx, y - my) for x, y in cur))
            table[norm] = cid
            cur = [(-y, x) for x, y in cur]
    return table


SHAPE_COLOR_MAP = _build_shape_color_map()


class BoardColorTracker:
    """Exact per-cell color reconstructor (1..7=I/O/T/S/Z/J/L, 8=Garbage) from consecutive bitmask frames."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.grid = [[0] * 10 for _ in range(20)]
        self.prev_rows = [0] * 20
        self.prev_meta: dict | None = None

    @staticmethod
    def _infer_piece(prev: dict | None, cur: dict) -> int:
        if prev is not None:
            p_cur = int(prev.get("cur", -1))
            p_hold = int(prev.get("hold", 7))
            p_nq = prev.get("nq") or []
            c_hold = int(cur.get("hold", 7))
            if p_hold == 7 and c_hold == p_cur and p_nq:
                pid = int(p_nq[0])
                if 0 <= pid < 7:
                    return pid + 1
            if 0 <= p_hold < 7 and c_hold == p_cur and p_hold != p_cur:
                return p_hold + 1
            if 0 <= p_cur < 7:
                return p_cur + 1
        c_cur = int(cur.get("cur", 0))
        return (c_cur + 1) if 0 <= c_cur < 7 else 1

    def _encode(self, rows: list[int]) -> str:
        out = []
        for y in range(20):
            m = rows[y]
            g = self.grid[y]
            for x in range(10):
                if (m >> x) & 1:
                    out.append(str(g[x] if g[x] else 8))
                else:
                    out.append("0")
        return "".join(out)

    def update(self, frame: dict) -> str:
        raw_rows = frame.get("rows") or []
        rows = [int(raw_rows[y]) & 0x3FF if y < len(raw_rows) else 0 for y in range(20)]
        mv = int(frame.get("move", 0))
        gm = frame.get("game")
        if self.prev_meta is None or mv <= 1 or mv <= int(self.prev_meta.get("move", 0)) or gm != self.prev_meta.get("game"):
            self.reset()

        prev = self.prev_rows
        inferred = self._infer_piece(self.prev_meta, frame)
        matched = False

        # Case 1: No line clear + r in [0..8] bottom garbage rows (popcount == 9)
        for r in range(0, 9):
            if any(rows[y].bit_count() != 9 for y in range(r)):
                break
            ok = True
            added: list[tuple[int, int]] = []
            for y in range(20 - r):
                if (prev[y] & rows[y + r]) != prev[y]:
                    ok = False
                    break
                diff = rows[y + r] & ~prev[y]
                while diff:
                    lb = diff & -diff
                    added.append((lb.bit_length() - 1, y + r))
                    diff ^= lb
                    if len(added) > 4:
                        ok = False
                        break
                if not ok:
                    break
            if ok and len(added) <= 4:
                cid = inferred
                if len(added) == 4:
                    mx = min(x for x, _ in added)
                    my = min(y for _, y in added)
                    norm = tuple(sorted((x - mx, y - my) for x, y in added))
                    cid = SHAPE_COLOR_MAP.get(norm, inferred)
                ng = [[0] * 10 for _ in range(20)]
                for y in range(r):
                    rm = rows[y]
                    ng[y] = [8 if ((rm >> x) & 1) else 0 for x in range(10)]
                for y in range(20 - r):
                    ng[y + r] = list(self.grid[y])
                for x, y in added:
                    ng[y][x] = cid
                self.grid = ng
                matched = True
                break

        # Case 2: 1..4 cleared rows (GarbageBlocking=1 -> 0 rising garbage on clear turn)
        if not matched:
            cand_y = [y for y in range(20) if prev[y].bit_count() >= 6]
            for c in range(1, min(4, len(cand_y)) + 1):
                for cleared in itertools.combinations(cand_y, c):
                    need_fill = sum(10 - prev[y].bit_count() for y in cleared)
                    if need_fill > 4:
                        continue
                    cset = set(cleared)
                    kept_y = [y for y in range(20) if y not in cset]
                    ok = True
                    extra = 0
                    added_k: list[tuple[int, int]] = []
                    for ny, oy in enumerate(kept_y):
                        if (prev[oy] & rows[ny]) != prev[oy]:
                            ok = False
                            break
                        diff = rows[ny] & ~prev[oy]
                        while diff:
                            lb = diff & -diff
                            added_k.append((lb.bit_length() - 1, ny))
                            extra += 1
                            diff ^= lb
                            if need_fill + extra > 4:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        for ny in range(len(kept_y), 20):
                            diff = rows[ny]
                            while diff:
                                lb = diff & -diff
                                added_k.append((lb.bit_length() - 1, ny))
                                extra += 1
                                diff ^= lb
                                if need_fill + extra > 4:
                                    ok = False
                                    break
                            if not ok:
                                break
                    if ok and 1 <= need_fill + extra <= 4:
                        ng = [[0] * 10 for _ in range(20)]
                        for ny, oy in enumerate(kept_y):
                            ng[ny] = list(self.grid[oy])
                        for x, y in added_k:
                            ng[y][x] = inferred
                        self.grid = ng
                        matched = True
                        break
                if matched:
                    break

        # Case 3: Fallback (top-out overflow or skipped frames)
        if not matched:
            ng = [[0] * 10 for _ in range(20)]
            garb_zone = True
            for y in range(20):
                rm = rows[y]
                if garb_zone and rm.bit_count() == 9:
                    ng[y] = [8 if ((rm >> x) & 1) else 0 for x in range(10)]
                else:
                    garb_zone = False
                    for x in range(10):
                        if (rm >> x) & 1:
                            ng[y][x] = self.grid[y][x] if self.grid[y][x] else inferred
            self.grid = ng

        self.prev_rows = rows
        self.prev_meta = {
            "game": gm, "move": mv,
            "cur": frame.get("cur"), "hold": frame.get("hold"), "nq": list(frame.get("nq") or []),
        }
        return self._encode(rows)


class ContinuousBattlefield:
    """Isolated single-game state machine for smooth monotonic playback (zero ping-ponging)."""

    FRAME_INTERVAL = 0.25      # Strict constant playback cadence (4.00 FPS, zero fast-forward)
    END_PAUSE_COMPLETE = 0.90  # Steady pause after a completed game before next game
    END_PAUSE_STALL = 0.25     # Short pause after a stalled incomplete stream

    def __init__(self, run_dir: Path, eval_live_path: Path):
        self.run_dir = run_dir
        self.eval_live_path = eval_live_path
        self.demo_path = run_dir / "live_demo.jsonl"
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition(self.lock)
        self.demo_queue: deque[dict] = deque()
        self.live_eval_game: dict | None = None
        self.last_played_eval_uid: str | None = None
        self.last_completed_eval: list[dict] = []
        self.last_completed_demo: list[dict] = []
        self.active_game: dict | None = None
        self.active_idx = 0
        self.active_end_pause_until = 0.0
        self.current: dict | None = None
        self.frame_seq = 0
        self.game_seq = 0
        self.eval_game_seq = 0
        self.replay_seq = 0
        self.model_label = "Expert"
        self.proc: subprocess.Popen | None = None
        self.eval_tracker = BoardColorTracker()
        self.eval_read_pos = 0
        self.eval_last_move = -1
        self.eval_active_until = 0.0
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

    def _finalize_eval_game_locked(self, game: dict | None):
        if game is None:
            return
        game["complete"] = True
        if len(game["frames"]) >= 8:
            self.last_completed_eval = list(game["frames"])

    def _ingest_eval_file(self, initial: bool = False):
        try:
            now = time.time()
            if self.eval_live_path.exists():
                st = self.eval_live_path.stat()
                if st.st_size < self.eval_read_pos:
                    with self.lock:
                        self._finalize_eval_game_locked(self.live_eval_game)
                        self.live_eval_game = None
                    self.eval_read_pos = 0
                    self.eval_last_move = -1
                    self.eval_tracker.reset()
                if st.st_size > self.eval_read_pos:
                    with self.eval_live_path.open("rb") as f:
                        f.seek(self.eval_read_pos)
                        chunk = f.read()
                    file_stale = (now - st.st_mtime) >= 6.0
                    if initial and file_stale:
                        slice_bytes = chunk
                        self.eval_read_pos += len(chunk)
                    else:
                        last_nl = chunk.rfind(b"\n")
                        if last_nl >= 0:
                            slice_bytes = chunk[:last_nl + 1]
                            self.eval_read_pos += last_nl + 1
                        else:
                            slice_bytes = b""
                    if slice_bytes:
                        added_any = False
                        rx_ts = st.st_mtime if initial else now
                        for line in slice_bytes.decode("utf-8", "replace").splitlines():
                            line = line.strip()
                            if not line.startswith("{"):
                                continue
                            try:
                                d = json.loads(line)
                                mv = int(d.get("move", 0))
                                if self.live_eval_game is None or mv <= 1 or mv < self.eval_last_move:
                                    with self.lock:
                                        self._finalize_eval_game_locked(self.live_eval_game)
                                        self.eval_game_seq += 1
                                        self.live_eval_game = {
                                            "uid": f"eval-{self.eval_game_seq}",
                                            "source": "eval",
                                            "model": "Eval Stream",
                                            "frames": [],
                                            "complete": False,
                                            "last_rx": rx_ts,
                                            "is_replay": False,
                                        }
                                    self.eval_tracker.reset()
                                    self.eval_last_move = -1
                                if mv == self.eval_last_move:
                                    continue
                                self.eval_last_move = mv
                                d["source"] = "eval"
                                d["model"] = "Eval Stream"
                                if "cells" not in d:
                                    d["cells"] = self.eval_tracker.update(d)
                                with self.lock:
                                    g = self.live_eval_game
                                    if g is not None and len(g["frames"]) < 2000:
                                        g["frames"].append(d)
                                        g["last_rx"] = rx_ts
                                added_any = True
                            except Exception:
                                pass
                        if added_any and (now - st.st_mtime) < 6.0:
                            with self.lock:
                                self.eval_active_until = now + 4.0
            with self.lock:
                if (
                    self.live_eval_game is not None
                    and not self.live_eval_game["complete"]
                    and (now - self.live_eval_game["last_rx"]) >= 6.0
                ):
                    self._finalize_eval_game_locked(self.live_eval_game)
        except Exception:
            pass

    def _produce_loop(self):
        seed = int(time.time()) % 100000
        while True:
            with self.lock:
                queued_games = len(self.demo_queue)
            if queued_games >= 2:
                time.sleep(0.5)
                continue
            if not BOT_EXE.exists():
                time.sleep(2.0)
                continue
            eval_busy = time.time() < self.eval_active_until
            if not eval_busy:
                try:
                    if self.eval_live_path.exists() and (time.time() - self.eval_live_path.stat().st_mtime) < 35.0:
                        eval_busy = True
                except OSError:
                    pass
            if not eval_busy:
                try:
                    sp = self.run_dir / "status.json"
                    if sp.exists() and (time.time() - sp.stat().st_mtime) < 240.0:
                        st = json.loads(sp.read_text(encoding="utf-8"))
                        if str(st.get("phase", "")).lower() == "eval":
                            eval_busy = True
                except Exception:
                    pass
            if eval_busy:
                time.sleep(2.0)
                continue
            model_path, label = self._pick_model()
            seed += 17
            self.game_seq += 1
            demo_seq = self.game_seq
            game_file = self.run_dir / f".demo_{os.getpid()}_{demo_seq}.jsonl"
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

            demo_game = {
                "uid": f"demo-{demo_seq}",
                "source": "demo",
                "model": label,
                "frames": [],
                "complete": False,
                "last_rx": time.time(),
                "is_replay": False,
            }
            enqueued = False
            last_mv = -1
            read_pos = 0
            demo_tracker = BoardColorTracker()

            def _drain_file(eof: bool = False):
                nonlocal read_pos, enqueued, last_mv
                if not game_file.exists():
                    return
                try:
                    with game_file.open("rb") as f:
                        f.seek(read_pos)
                        chunk = f.read()
                except OSError:
                    return
                if not chunk:
                    return
                if eof:
                    slice_bytes = chunk
                    read_pos += len(chunk)
                else:
                    last_nl = chunk.rfind(b"\n")
                    if last_nl < 0:
                        return
                    slice_bytes = chunk[:last_nl + 1]
                    read_pos += last_nl + 1
                new_frames = []
                for line in slice_bytes.decode("utf-8", "replace").splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        d = json.loads(line)
                        mv = int(d.get("move", 0))
                        if mv <= last_mv:
                            continue
                        last_mv = mv
                        d["game"] = demo_seq
                        d["source"] = "demo"
                        d["model"] = label
                        if "cells" not in d:
                            d["cells"] = demo_tracker.update(d)
                        new_frames.append(d)
                    except Exception:
                        pass
                if new_frames:
                    with self.lock:
                        self.model_label = label
                        demo_game["frames"].extend(new_frames)
                        demo_game["last_rx"] = time.time()
                        if not enqueued:
                            self.demo_queue.append(demo_game)
                            enqueued = True

            try:
                popen_kw = dict(cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if BELOW_NORMAL:
                    popen_kw["creationflags"] = BELOW_NORMAL
                self.proc = subprocess.Popen(cmd, **popen_kw)
                start_t = time.time()
                try:
                    while True:
                        _drain_file(eof=False)
                        if self.proc.poll() is not None:
                            break
                        if time.time() - start_t > 120:
                            self._cleanup()
                            break
                        time.sleep(0.15)
                finally:
                    _drain_file(eof=True)
                    with self.lock:
                        demo_game["complete"] = True
                        if len(demo_game["frames"]) >= 8:
                            self.last_completed_demo = list(demo_game["frames"])
                    try:
                        game_file.unlink(missing_ok=True)
                    except Exception:
                        pass
            except Exception:
                self._cleanup()
                time.sleep(1.0)

    def _eval_tail_loop(self):
        """Dedicated 50ms tailer that appends eval moves into isolated immutable GameStream records."""
        while True:
            self._ingest_eval_file(initial=False)
            time.sleep(0.05)

    def _select_next_game_locked(self) -> dict | None:
        if (
            self.live_eval_game is not None
            and self.live_eval_game["uid"] != self.last_played_eval_uid
            and len(self.live_eval_game["frames"]) > 0
        ):
            self.last_played_eval_uid = self.live_eval_game["uid"]
            return self.live_eval_game
        while self.demo_queue:
            g = self.demo_queue.popleft()
            if len(g["frames"]) > 0:
                return g
        if self.last_completed_eval:
            self.replay_seq += 1
            return {
                "uid": f"replay-eval-{self.replay_seq}",
                "source": "eval",
                "model": "Eval Replay",
                "frames": [dict(f, source="eval", model="Eval Replay") for f in self.last_completed_eval],
                "complete": True,
                "last_rx": time.time(),
                "is_replay": True,
            }
        if self.last_completed_demo:
            self.replay_seq += 1
            return {
                "uid": f"replay-demo-{self.replay_seq}",
                "source": "demo",
                "model": "Demo Replay",
                "frames": [dict(f, source="demo", model="Demo Replay") for f in self.last_completed_demo],
                "complete": True,
                "last_rx": time.time(),
                "is_replay": True,
            }
        return None

    def _playback_loop(self):
        """Strict single-game, constant-speed monotonic playback (zero ping-ponging, zero fast-forward)."""
        next_emit_at = 0.0
        while True:
            if next_emit_at > 0.0:
                wait_s = next_emit_at - time.monotonic()
                if wait_s > 0.002:
                    time.sleep(wait_s)
                    continue
            sleep_s = 0.0
            with self.frame_cond:
                now = time.time()
                if self.active_game is None:
                    if now < self.active_end_pause_until:
                        next_emit_at = 0.0
                        sleep_s = min(0.08, max(0.02, self.active_end_pause_until - now))
                    else:
                        self.active_game = self._select_next_game_locked()
                        self.active_idx = 0
                if self.active_game is not None:
                    g = self.active_game
                    n = len(g["frames"])
                    if self.active_idx < n:
                        frame = dict(g["frames"][self.active_idx])
                        frame["stream_id"] = g["uid"]
                        self.active_idx += 1
                        self.current = frame
                        self.frame_seq += 1
                        self.frame_cond.notify_all()
                        now_m = time.monotonic()
                        if next_emit_at <= 0.0 or (now_m - next_emit_at) > (self.FRAME_INTERVAL * 0.5):
                            # First frame or recovering from idle/wait/end-of-game pause:
                            # anchor fresh to now_m so it NEVER emits rapid catch-up burst frames.
                            next_emit_at = now_m + self.FRAME_INTERVAL
                        else:
                            # Steady continuous playback: exact fixed cadence without clock drift.
                            next_emit_at += self.FRAME_INTERVAL
                        sleep_s = max(0.0, next_emit_at - time.monotonic())
                    else:
                        stall_limit = 6.0 if g["source"] == "eval" else 15.0
                        if g["complete"] or (now - g["last_rx"]) >= stall_limit:
                            was_complete = g["complete"]
                            if not was_complete:
                                g["complete"] = True
                                if g["source"] == "eval" and n >= 8:
                                    self.last_completed_eval = list(g["frames"])
                                elif g["source"] == "demo" and n >= 8:
                                    self.last_completed_demo = list(g["frames"])
                                self.active_end_pause_until = now + self.END_PAUSE_STALL
                            else:
                                self.active_end_pause_until = now + self.END_PAUSE_COMPLETE
                            self.active_game = None
                            self.active_idx = 0
                            next_emit_at = 0.0
                            sleep_s = 0.05
                        else:
                            # Game still in flight; hold steady on current frame.
                            next_emit_at = 0.0
                            sleep_s = 0.05
                elif sleep_s <= 0.0:
                    next_emit_at = 0.0
                    sleep_s = 0.15
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    def start(self):
        self._ingest_eval_file(initial=True)
        threading.Thread(target=self._eval_tail_loop, daemon=True).start()
        threading.Thread(target=self._produce_loop, daemon=True).start()
        threading.Thread(target=self._playback_loop, daemon=True).start()

    def wait_next_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[int, dict | None]:
        with self.frame_cond:
            if self.frame_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
            return self.frame_seq, (dict(self.current) if self.current is not None else None)

    def get_frame(self):
        with self.lock:
            return dict(self.current) if self.current is not None else None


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


def build_roster_snapshot(run_dir: Path):
    data = read_json(run_dir / "hall_of_fame" / "roster.json")
    if not isinstance(data, dict):
        return None
    ops = data.get("opponents", [])
    if not isinstance(ops, list):
        ops = []
    top = sorted(
        ops,
        key=lambda x: (float(x.get("elo", 0.0)), 1 if x.get("active", True) else 0),
        reverse=True,
    )[:8]
    return {
        "champ_elo": round(float(data.get("champ_elo", 1500.0)), 1),
        "zzz_crush_streak": int(data.get("zzz_crush_streak", 0)),
        "active_hof": sum(1 for o in ops if o.get("type") == "hof" and o.get("active", True)),
        "active_boss": sum(1 for o in ops if o.get("type") == "boss" and o.get("active", True)),
        "top": [
            {
                "id": o.get("id", ""),
                "type": o.get("type", "hof"),
                "elo": round(float(o.get("elo", 1500.0)), 1),
                "wr_vs_champ": round(float(o.get("wr_vs_champ", 0.50)), 4),
                "games": int(o.get("games", 0)),
                "active": bool(o.get("active", True)),
            }
            for o in top
        ],
        "pfsp": (data.get("last_pfsp_dist") or [])[:8],
    }


def build_state(run_dir: Path, live_path: Path, targets_path: Path, frame_override: dict | None = None):
    rounds = load_rounds(run_dir)
    latest = rounds[-1] if rounds else {}
    live_frame = frame_override if frame_override is not None else (
        BATTLEFIELD.get_frame() if BATTLEFIELD is not None else last_jsonl(live_path)
    )
    evo = read_json(run_dir / "evolution_state.json") or {}
    champ_metrics = evo.get("champ_metrics") if isinstance(evo.get("champ_metrics"), dict) and evo.get("champ_metrics") else None
    champ_round = evo.get("champ_round")
    champ_pass = evo.get("champ_pass")
    if champ_metrics is None:
        champ_entry = next((rr for rr in reversed(rounds) if rr.get("promoted") or rr.get("baseline")), None)
        if champ_entry is not None:
            champ_metrics = champ_entry.get("metrics") or {}
            champ_round = champ_entry.get("round")
            champ_pass = champ_entry.get("pass")
        else:
            champ_metrics = latest.get("metrics", {})
            champ_round = latest.get("round")
            champ_pass = latest.get("pass")
    return {
        "round": latest.get("round"),
        "pass": champ_pass if champ_pass is not None else latest.get("pass"),
        "eval_mode": latest.get("eval_mode") or (evo.get("arena_mode") == "zzz" and "zzz_arena" or None),
        "stage": latest.get("stage") or (evo.get("stage") if evo else None),
        "generation": latest.get("generation") if latest.get("generation") is not None else (evo.get("generation") if evo else 0),
        "elo": latest.get("elo") if latest.get("elo") is not None else (evo.get("elo") if evo else None),
        "evolution": evo or None,
        "roster": build_roster_snapshot(run_dir),
        "metrics": champ_metrics,
        "champ_round": champ_round,
        "locked_gates": list(evo.get("locked_gates") or []),
        "latest_round": latest.get("round"),
        "latest_promoted": latest.get("promoted"),
        "latest_reject_reason": latest.get("reject_reason", ""),
        "latest_metrics": latest.get("metrics", {}),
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
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if self.path.startswith("/events"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    frame = None
                    if BATTLEFIELD is not None:
                        last_seq, frame = BATTLEFIELD.wait_next_frame(last_seq, timeout=0.6)
                    else:
                        time.sleep(0.25)
                    payload = json.dumps(
                        build_state(self.run_dir, self.live_path, self.targets_path, frame_override=frame),
                        ensure_ascii=False,
                    )
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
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
