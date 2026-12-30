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
    """Strict real-champion-only single-game stream vs zzztoj_v08 (constant 4.00 FPS, zero replay/stale fallback)."""

    FRAME_INTERVAL = 0.25      # Strict constant playback cadence (4.00 FPS, zero fast-forward)
    END_PAUSE_COMPLETE = 0.90  # Steady pause after a completed game before restarting fresh
    END_PAUSE_STALL = 0.25     # Short pause after a stalled incomplete stream

    def __init__(self, run_dir: Path, eval_live_path: Path):
        self.run_dir = run_dir
        self.eval_live_path = eval_live_path
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition(self.lock)
        self.demo_queue: deque[dict] = deque()
        self.active_game: dict | None = None
        self.active_idx = 0
        self.active_end_pause_until = 0.0
        self.current: dict | None = None
        self.frame_seq = 0
        self.game_seq = 0
        self.model_label = "Champ"
        self.proc: subprocess.Popen | None = None
        atexit.register(self._cleanup)

    def _cleanup(self):
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass

    def _cleanup_stale_demo_files(self):
        for p in self.run_dir.glob(".demo_*.jsonl"):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    def _pick_model(self) -> tuple[Path | None, Path | None, str, tuple]:
        """Strictly pick promoted real champion (best.nnue / champ.nnue) + evolved champ_genome.json."""
        genome_path: Path | None = None
        g_mtime, g_size = 0, 0
        gp = self.run_dir / "champ_genome.json"
        try:
            if gp.exists():
                gst = gp.stat()
                if gst.st_size > 10:
                    genome_path = gp
                    g_mtime, g_size = gst.st_mtime_ns, gst.st_size
        except OSError:
            pass

        candidates: list[tuple[int, str, Path, int]] = []
        for name in ("best.nnue", "champ.nnue"):
            p = self.run_dir / name
            try:
                if p.exists():
                    st = p.stat()
                    if st.st_size > 10000:
                        candidates.append((st.st_mtime_ns, name, p, st.st_size))
            except OSError:
                continue

        evo = read_json(self.run_dir / "evolution_state.json")
        cr, wr_pct = None, None
        if isinstance(evo, dict):
            cr = evo.get("champ_round")
            cm = evo.get("champ_metrics") if isinstance(evo.get("champ_metrics"), dict) else {}
            wr_pct = cm.get("wr_pct")
            if wr_pct is None and cm.get("wr") is not None:
                try:
                    wr_pct = float(cm["wr"]) * 100.0
                except Exception:
                    wr_pct = None

        if not candidates:
            if genome_path is not None:
                lbl = f"Evolved G{cr} ({float(wr_pct):.1f}%)" if (cr is not None and wr_pct is not None) else "Evolved PW-HBTS"
                return None, genome_path, lbl, ("genome", g_mtime, g_size)
            return None, None, "Baseline PW-HBTS", ("baseline", 0, 0)
        candidates.sort(key=lambda item: (item[0], 1 if item[1] == "best.nnue" else 0), reverse=True)
        mtime_ns, name, path, size = candidates[0]
        sig = (str(path), mtime_ns, size, g_mtime, g_size)
        prefix = "Best" if name == "best.nnue" else "Champ"
        label = f"{prefix} ({name})"
        if cr is not None and wr_pct is not None:
            label = f"{prefix} R{cr} ({float(wr_pct):.1f}%)"
        elif cr is not None:
            label = f"{prefix} R{cr}"
        return path, genome_path, label, sig

    def _prune_stale_queue_locked(self, cur_sig: tuple):
        if not self.demo_queue:
            return
        kept = deque(g for g in self.demo_queue if g.get("model_sig") == cur_sig)
        self.demo_queue = kept

    def _produce_loop(self):
        seed = int(time.time()) % 100000
        while True:
            model_path, genome_path, label, model_sig = self._pick_model()
            with self.lock:
                self._prune_stale_queue_locked(model_sig)
                queued_games = len(self.demo_queue)
            if queued_games >= 1:
                time.sleep(0.25)
                continue
            if not BOT_EXE.exists() or not ZZZ_WORKER.exists() or not ZZZ_DLL.exists():
                time.sleep(2.0)
                continue

            seed += 17
            self.game_seq += 1
            demo_seq = self.game_seq
            game_file = self.run_dir / f".demo_{os.getpid()}_{demo_seq}.jsonl"
            cmd = [
                str(BOT_EXE), "--mode", "zzz-eval", "--eval-games", "1", "--pieces", "400",
                "--eval-ms", "100", "--eval-budget", "60000", "--zzz-level", "8",
                "--zzz-worker", str(ZZZ_WORKER), "--zzz-dll", str(ZZZ_DLL),
                "--live-out", str(game_file), "--seed", str(seed), "--threads", "1",
            ]
            if model_path is not None:
                cmd += ["--nnue", str(model_path)]
            if genome_path is not None:
                cmd += ["--genome", str(genome_path)]

            champ_game = {
                "uid": f"champ-{demo_seq}",
                "source": "champ",
                "model": label,
                "model_sig": model_sig,
                "frames": [],
                "complete": False,
                "last_rx": time.time(),
            }
            enqueued = False
            stale_aborted = False
            last_mv = -1
            read_pos = 0
            demo_tracker = BoardColorTracker()

            def _drain_file(eof: bool = False):
                nonlocal read_pos, enqueued, last_mv
                if stale_aborted or not game_file.exists():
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
                        d["source"] = "champ"
                        d["model"] = label
                        if "cells" not in d:
                            d["cells"] = demo_tracker.update(d)
                        new_frames.append(d)
                    except Exception:
                        pass
                if new_frames:
                    with self.lock:
                        self.model_label = label
                        champ_game["frames"].extend(new_frames)
                        champ_game["last_rx"] = time.time()
                        if not enqueued:
                            self.demo_queue.append(champ_game)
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
                        _, _, _, cur_sig = self._pick_model()
                        if cur_sig != model_sig:
                            with self.lock:
                                self._prune_stale_queue_locked(cur_sig)
                            if self.active_game is not champ_game:
                                stale_aborted = True
                                self._cleanup()
                                break
                        if self.proc.poll() is not None:
                            break
                        if time.time() - start_t > 240:
                            self._cleanup()
                            break
                        time.sleep(0.15)
                finally:
                    _drain_file(eof=True)
                    with self.lock:
                        champ_game["complete"] = True
                    try:
                        game_file.unlink(missing_ok=True)
                    except Exception:
                        pass
            except Exception:
                self._cleanup()
                time.sleep(1.0)

    def _select_next_game_locked(self) -> dict | None:
        _, _, _, cur_sig = self._pick_model()
        self._prune_stale_queue_locked(cur_sig)
        while self.demo_queue:
            g = self.demo_queue.popleft()
            if g.get("model_sig") == cur_sig and len(g["frames"]) > 0:
                return g
        return None

    def _playback_loop(self):
        """Strict single-game, constant-speed monotonic playback (zero ping-ponging, zero replay, zero fast-forward)."""
        next_emit_at = 0.0
        while True:
            if next_emit_at > 0.0:
                wait_s = next_emit_at - time.monotonic()
                if wait_s > 0.002:
                    time.sleep(wait_s)
                    continue
            sleep_s = 0.0
            _, _, _, cur_sig = self._pick_model()
            with self.frame_cond:
                self._prune_stale_queue_locked(cur_sig)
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
                            next_emit_at = now_m + self.FRAME_INTERVAL
                        else:
                            next_emit_at += self.FRAME_INTERVAL
                        sleep_s = max(0.0, next_emit_at - time.monotonic())
                    else:
                        if g["complete"] or (now - g["last_rx"]) >= 20.0:
                            was_complete = g["complete"]
                            g["complete"] = True
                            self.active_end_pause_until = now + (self.END_PAUSE_COMPLETE if was_complete else self.END_PAUSE_STALL)
                            self.active_game = None
                            self.active_idx = 0
                            next_emit_at = 0.0
                            sleep_s = 0.05
                        else:
                            next_emit_at = 0.0
                            sleep_s = 0.05
                elif sleep_s <= 0.0:
                    next_emit_at = 0.0
                    sleep_s = 0.15
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    def start(self):
        self._cleanup_stale_demo_files()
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


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    # 1) Enumerate all non-loopback IPv4 addresses bound on this host
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    # 2) Also probe default-route outbound IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
            ips.append(ip)
    except Exception:
        pass
    # Prefer typical physical LAN subnets (192.168.x.x -> 10.x.x.x -> others/virtual)
    def _rank(ip: str) -> tuple[int, str]:
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        return (2, ip)
    ips.sort(key=_rank)
    return ips or ["127.0.0.1"]


def get_lan_ip() -> str:
    return get_lan_ips()[0]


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
        (BATTLEFIELD.get_frame() if BATTLEFIELD is not None else None) or last_jsonl(live_path)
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
    # On Windows, SO_REUSEADDR allows two processes to bind the same port simultaneously (causing a stale
    # zombie dashboard to hijack browser requests!). Disable reuse on Windows to enforce exclusive port bind.
    allow_reuse_address = (os.name != "nt")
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
    lan_ips = get_lan_ips()
    urls = [f"http://127.0.0.1:{a.port}/"] + [f"http://{ip}:{a.port}/" for ip in lan_ips if ip != "127.0.0.1"]
    print(f"Dashboard listening on {a.host}:{a.port} -> " + " | ".join(urls), flush=True)
    QuietServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
