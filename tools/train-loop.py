#!/usr/bin/env python3
"""
3-Track Zero-Wait GPU-Saturated Adversarial & AlphaZero Spiral Trainer for TetrisBot (Pure PW-HBTS + NNUE v2):
  Strict RULE-12: 100% Pure PW-HBTS search (NO Beam Search).

  Modes (--arena-mode):
    1) zzz (default, 3-Stage Evolution):
       - STAGE1_SURVIVAL : Turn-based 1v1 vs zzz_toj_v08.dll (L8). Low-variance survival pieces (surv_pcs + p25_pcs)
                           primary objective + Opponent Winning Trajectory Imitation to rapidly learn TOJ mastery.
       - STAGE2_BEAT_ZZZ : Stable victory convergence vs zzz_toj_v08.dll (L8, 20 symmetric paired-seed games,
                           100 ms/move fair 1-thread). Unlocks Stage 3 after 2 consecutive rounds with WR >= 60% & APL >= 1.30.
       - STAGE3_ALPHAZERO: AlphaZero Self-Play Spiral Ascension (80% champ_vK self-play + 20% ZZZ L8 anti-forgetting anchor).
                           Gated 20-game symmetric Arena vs champ_vK (WR >= 55%) + 10-game ZZZ anchor (WR >= 60%) -> Elo++.
                           Archives every champion generation into runs/hall_of_fame/.
    2) split (legacy): Pure Sprint + Self-Garbage Combat 13-gate training.
"""
import argparse
import atexit
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from gate_ratchet import check_champion_promotion, evaluate_gates
from hall_of_fame import ANCHOR_ELO, ANCHOR_ID, HallOfFameRoster
BOT = ROOT / "bin" / "Release" / "bot_experiment.exe"
ZZZ_WORKER = ROOT / "bin-x86" / "Release" / "zzz_worker_x86.exe"
ZZZ_DLL = ROOT / "misamino_fix" / "zzz_toj_v08.dll"
TRAIN = ROOT / "tools" / "train-nnue.py"

BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
ACTIVE_PROCS: set[subprocess.Popen] = set()
PROC_LOCK = threading.Lock()


def cleanup_procs():
    with PROC_LOCK:
        for p in list(ACTIVE_PROCS):
            try:
                p.kill()
            except Exception:
                pass
        ACTIVE_PROCS.clear()


atexit.register(cleanup_procs)


def run_managed(cmd, log=None, low_priority=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    kwargs = dict(cwd=ROOT, text=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if low_priority and BELOW_NORMAL:
        kwargs["creationflags"] = BELOW_NORMAL
    p = subprocess.Popen([str(c) for c in cmd], **kwargs)
    with PROC_LOCK:
        ACTIVE_PROCS.add(p)
    try:
        out, _ = p.communicate()
    finally:
        with PROC_LOCK:
            ACTIVE_PROCS.discard(p)
    if log is not None:
        log.write(out)
        log.flush()
    if p.returncode != 0:
        print(out[-3000:], flush=True)
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    return out


def parse_kv_line(text: str, prefix: str) -> dict:
    m = re.search(rf"{re.escape(prefix)}\s+(.+)", text)
    if not m:
        raise RuntimeError(f"no {prefix} in output")
    kv = dict(re.findall(r"([a-zA-Z0-9_]+)=([-0-9.]+)", m.group(1)))
    return {k: float(v) for k, v in kv.items()}


def parse_summary(text: str):
    kv = parse_kv_line(text, "EVAL_SUMMARY")
    key_map = {
        "games": "games", "app": "app", "b2b": "b2b_pct", "t2_100": "t2_100", "t3_100": "t3_100",
        "combo": "combo", "pc": "pc", "burst": "burst", "cancel": "cancel",
        "holes": "holes", "mh": "mh", "survival": "survival",
        "apl": "apl", "apbc": "apbc", "s1": "s1", "s2": "s2", "s3": "s3", "t4": "t4",
        "t0": "t0", "t1": "t1", "t2": "t2", "t3": "t3", "wt": "wt", "wi": "wi",
        "ctslot": "ctslot", "inh": "inh",
    }
    out = {dst: kv[src] for src, dst in key_map.items() if src in kv}
    if "t4" in out:
        out["tetris"] = out["t4"]
    return out


def parse_zzz_eval(text: str) -> dict:
    kv = parse_kv_line(text, "ZZZ_EVAL_SUMMARY")
    out = dict(kv)
    if "b2b" in kv:
        out["b2b_pct"] = kv["b2b"]
    if "t4" in kv:
        out["tetris"] = kv["t4"]
    out["survival"] = min(1.0, out.get("surv_pcs", 0.0) / 150.0)
    out["wr_pct"] = out.get("wr", 0.0) * 100.0
    return out


def parse_arena_eval(text: str) -> dict:
    kv = parse_kv_line(text, "ARENA_SUMMARY")
    kv["wr_pct"] = kv.get("wr", 0.0) * 100.0
    return kv


def write_status(run_dir: Path, phase: str, round_no: int, note: str = ""):
    (run_dir / "status.json").write_text(
        json.dumps({"phase": phase, "round": round_no, "note": note}, ensure_ascii=False),
        encoding="utf-8",
    )


def save_evo_state(run_dir: Path, evo: dict):
    tmp = run_dir / ".evolution_state.tmp"
    dst = run_dir / "evolution_state.json"
    tmp.write_text(json.dumps(evo, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(dst)


def load_evo_state(run_dir: Path, zzz_level: int) -> dict:
    p = run_dir / "evolution_state.json"
    default = {
        "arena_mode": "zzz",
        "stage": "STAGE2_BEAT_ZZZ",
        "zzz_level": zzz_level,
        "boss_streak": 0,
        "anchor_fail_streak": 0,
        "generation": 0,
        "elo": ANCHOR_ELO,
        "baseline_score": -1e18,
        "baseline_surv_pcs": 0.0,
        "baseline_wr_zzz": 0.0,
        "best_score": -1e18,
        "best_surv_pcs": 0.0,
        "best_p25_pcs": 0.0,
        "best_wr_zzz": 0.0,
        "champ_round": None,
        "champ_metrics": {},
        "champ_pass": False,
        "locked_gates": [],
        "hall_of_fame": [],
    }
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                default.update(d)
        except Exception:
            pass
    default["zzz_level"] = zzz_level
    return default


def zzz_survival_score(m: dict, stage: str = "STAGE2_BEAT_ZZZ") -> float:
    """Win-Rate-First composite score: Win Rate strictly dominates; aux metrics break exact WR ties only."""
    wr = float(m.get("wr", 0.0) or 0.0)
    surv = float(m.get("surv_pcs", 0.0) or 0.0)
    app = float(m.get("app", 0.0) or 0.0)
    opp_app = float(m.get("opp_app", 1.15) or 1.15)
    holes = float(m.get("holes", 4.5) or 4.5)
    tiebreak = 0.12 * min(surv, 300.0) + 20.0 * app - 1.5 * max(0.0, holes - 2.5)
    return round(10000.0 * wr + tiebreak, 2)


def zzz_gate_check(m: dict, stage: str) -> tuple[bool, list]:
    """Structured gates for ZZZ Adversarial & AlphaZero Spiral dashboard (unified via gate_ratchet)."""
    overall, rows, _passed = evaluate_gates(m, stage)
    return overall, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena-mode", choices=("zzz", "split"), default="zzz")
    ap.add_argument("--zzz-dll", default=str(ZZZ_DLL))
    ap.add_argument("--zzz-worker", default=str(ZZZ_WORKER))
    ap.add_argument("--zzz-level", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--gen-games", type=int, default=24, help="Games per adversarial shard")
    ap.add_argument("--gen-pieces", type=int, default=320)
    ap.add_argument("--gen-budget", type=int, default=450)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-groups", type=int, default=2048)
    ap.add_argument("--h1", type=int, default=128, choices=(128, 256, 512))
    ap.add_argument("--h2", type=int, default=32, choices=(32, 64))
    ap.add_argument("--h3", type=int, default=32, choices=(32, 64))
    ap.add_argument("--eval-games", type=int, default=20, help="Symmetric paired-seed games vs ZZZ / Champ")
    ap.add_argument("--eval-ms", type=int, default=100, help="Fair ms/move in evaluation arena (100ms matches ZZZ L8)")
    ap.add_argument("--eval-budget", type=int, default=600)
    ap.add_argument("--replay-window", type=int, default=12)
    ap.add_argument("--cpu-pct", type=float, default=50.0)
    ap.add_argument("--gen-threads", type=int, default=0)
    ap.add_argument("--eval-threads", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--targets", default=str(ROOT / "tools" / "train-targets.json"))
    ap.add_argument("--run-dir", default=str(ROOT / "runs"))
    args = ap.parse_args()

    total_cpus = os.cpu_count() or 8
    cpu_pct = max(10.0, min(100.0, args.cpu_pct))
    max_cpu_threads = max(2, int(total_cpus * cpu_pct / 100.0))
    if args.gen_threads <= 0 and args.eval_threads <= 0:
        args.eval_threads = max(4, min(6, max_cpu_threads - 2))
        args.gen_threads = max(4, max_cpu_threads - 1)
    else:
        if args.gen_threads <= 0:
            args.gen_threads = max(1, max_cpu_threads - 1)
        if args.eval_threads <= 0:
            args.eval_threads = max(1, min(6, max_cpu_threads - 1))

    run_dir = Path(args.run_dir)
    pool_dir = run_dir / "zzz_pool_v7"
    hof_dir = run_dir / "hall_of_fame"
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)
    hof_dir.mkdir(parents=True, exist_ok=True)
    roster = HallOfFameRoster(hof_dir, initial_champ_elo=ANCHOR_ELO)
    roster.scan_bosses()

    print(f"[Pure PW-HBTS · ZZZ Adversarial -> AlphaZero Spiral]", flush=True)
    print(f"[CPU Cap] total={total_cpus}T target={cpu_pct:.0f}% -> budget={max_cpu_threads}T "
          f"(uncontended mutex: gen={args.gen_threads}T | eval={args.eval_threads}T)", flush=True)
    print(f"[Opponent] DLL={args.zzz_dll} Level=L{args.zzz_level} Worker={args.zzz_worker}", flush=True)
    print(f"[Eval Arena] {args.eval_games} symmetric games @ {args.eval_ms}ms/move (1T fair vs ZZZ L{args.zzz_level})", flush=True)

    if args.clean:
        for pat in ("round*.json", "round*.log", "cand*.nnue", "cand*.pt",
                    "champ.nnue", "champ.pt", "best.nnue", "best.pt",
                    "best_nn_cand.pt", "latest.pt",
                    "train_progress.json", "evolution_state.json"):
            for p in run_dir.glob(pat):
                p.unlink(missing_ok=True)
        for p in pool_dir.glob("*.bin"):
            p.unlink(missing_ok=True)

    best = run_dir / "best.nnue"
    best_pt = run_dir / "best.pt"
    champ = run_dir / "champ.nnue"
    champ_pt = run_dir / "champ.pt"
    best_nn_pt = run_dir / "best_nn_cand.pt"
    latest_pt = run_dir / "latest.pt"
    misa_champ = Path(args.zzz_dll).parent / "champ.nnue"

    evo = load_evo_state(run_dir, args.zzz_level)
    save_evo_state(run_dir, evo)

    state_lock = threading.Lock()
    cpu_lock = threading.Lock()
    eval_waiting = threading.Event()
    stagnant_rounds = [0]
    best_nn_key = [(-1.0, -1e18)]
    stop_all = threading.Event()
    shard_lock = threading.Lock()

    existing_rounds = [int(m.group(1)) for rp in run_dir.glob("round*.json")
                       if (m := re.match(r"round(\d+)\.json$", rp.name))]
    existing_cands = [int(m.group(1)) for cp in run_dir.glob("cand*.nnue")
                      if (m := re.match(r"cand(\d+)\.nnue$", cp.name))]
    start_round = max(existing_rounds + existing_cands, default=0) + 1
    existing_shards = [int(m.group(1)) for sp in pool_dir.glob("shard_*.bin")
                       if (m := re.match(r"shard_(\d+)\.bin$", sp.name))]
    shard_counter = [max(existing_shards, default=0)]
    eval_queue: queue.Queue = queue.Queue(maxsize=3)

    # First-time calibration: evaluate pure heuristic PW-HBTS baseline vs ZZZ L8 if no ZZZ eval yet!
    has_zzz_round = False
    for rp in run_dir.glob("round*.json"):
        try:
            rd = json.loads(rp.read_text(encoding="utf-8"))
            if rd.get("eval_mode") == "zzz_arena":
                has_zzz_round = True
                break
        except Exception:
            pass
    if not has_zzz_round:
        eval_queue.put((start_round, None, True))  # None = pure heuristic PW-HBTS baseline
        start_round += 1

    print(f"[Resume] Round={start_round} Stage={evo['stage']} Gen={evo['generation']} "
          f"Elo={evo['elo']:.1f} BestSurv={evo['best_surv_pcs']:.1f} BestWR={evo['best_wr_zzz']*100:.1f}% "
          f"Shards={shard_counter[0]}", flush=True)

    def list_shards():
        with shard_lock:
            items = []
            for p in pool_dir.glob("shard_*.bin"):
                try:
                    items.append((p.stat().st_mtime, p))
                except FileNotFoundError:
                    continue
            items.sort(key=lambda pair: pair[0])
            return [p for _, p in items]

    # Track 2: Continuous CPU Adversarial / Self-Play Data Producer (100% Pure PW-HBTS)
    def producer_worker():
        while not stop_all.is_set():
            with shard_lock:
                items = []
                for p in pool_dir.glob("shard_*.bin"):
                    try:
                        items.append((p.stat().st_mtime, p))
                    except FileNotFoundError:
                        continue
                items.sort(key=lambda pair: pair[0])
                shards = [p for _, p in items]
                if len(shards) > args.replay_window + 4:
                    for old in shards[: len(shards) - (args.replay_window + 4)]:
                        old.unlink(missing_ok=True)
            idx = shard_counter[0] + 1
            shard_counter[0] = idx
            tmp = pool_dir / f".tmp_shard_{idx:04d}.bin"
            dst = pool_dir / f"shard_{idx:04d}.bin"

            with state_lock:
                stage = evo["stage"]
                base_sc = evo.get("baseline_score", -1e18)
                use_champ = champ.exists() and (
                    stage != "STAGE1_SURVIVAL"
                    or (evo["best_score"] >= base_sc - 20.0 and evo["best_surv_pcs"] >= 0.85 * evo.get("baseline_surv_pcs", 0.0))
                )

            seed = 40000 + idx * 997
            if stage == "STAGE3_ALPHAZERO" and champ.exists():
                roster.scan_bosses()
                q_champ, q_pfsp, _q_zzz = roster.sampling_quotas()
                u = random.random()
                if u < q_champ:
                    # 主线推进：当前冠军左右互搏（kill_focus=true）
                    tag = "AlphaZero-Champ"
                    cmd = [
                        BOT, "--mode", "sp-gen", "--gen-data", tmp,
                        "--nnue", champ,
                        "--games", max(16, args.gen_games),
                        "--pieces", args.gen_pieces,
                        "--budget", args.gen_budget,
                        "--seed", seed, "--threads", args.gen_threads,
                    ]
                elif u < q_champ + q_pfsp:
                    # PFSP 名人堂 / 踢馆怪加权抽签（p_i ∝ (1 - w_i)^2 + 0.05），池空自动并入 champ
                    picked = roster.sample_opponents(1)
                    if picked:
                        opp = picked[0]
                        tag = f"PFSP-{opp['id']}"
                        cmd = [
                            BOT, "--mode", "sp-gen", "--gen-data", tmp,
                            "--nnue", champ, "--opp-nnue", opp["path"],
                            "--games", max(16, args.gen_games),
                            "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget,
                            "--seed", seed, "--threads", args.gen_threads,
                        ]
                    else:
                        tag = "AlphaZero-Champ"
                        cmd = [
                            BOT, "--mode", "sp-gen", "--gen-data", tmp,
                            "--nnue", champ,
                            "--games", max(16, args.gen_games),
                            "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget,
                            "--seed", seed, "--threads", args.gen_threads,
                        ]
                else:
                    # 外部锚点 ZZZ L8 防遗忘（wr_zzz >= 90% 连续 3 轮后自动降频至 5%）
                    tag = "ZZZ-Anchor-RL"
                    cmd = [
                        BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                        "--nnue", champ, "--no-imitate-zzz",
                        "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                        "--zzz-level", args.zzz_level,
                        "--games", max(12, args.gen_games // 2),
                        "--pieces", args.gen_pieces,
                        "--budget", args.gen_budget,
                        "--seed", seed, "--threads", args.gen_threads,
                    ]
            elif stage == "STAGE2_BEAT_ZZZ":
                with state_lock:
                    cur_wr = float(evo.get("best_wr_zzz", 0.0) or 0.0)
                    base_wr = float(evo.get("baseline_wr_zzz", 0.0) or 0.0)
                if cur_wr < 0.35 or not champ.exists():
                    # While WR < 35%, keep 100% high-signal ZZZ-Spar+Imit (zero 99%-loss PureRL or weak SelfPlay!)
                    use_nn_slot = champ.exists() and ((idx % 4 != 0) if cur_wr >= base_wr else (idx % 2 == 0))
                    tag = "ZZZ-Spar+Imit(NN)" if use_nn_slot else "ZZZ-Spar+Imit(0NN)"
                    cmd = [
                        BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                        "--imitate-zzz",
                        "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                        "--zzz-level", args.zzz_level,
                        "--games", args.gen_games, "--pieces", args.gen_pieces,
                        "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                    ]
                    if use_nn_slot:
                        cmd += ["--nnue", champ]
                elif cur_wr < 0.50:
                    # 35% <= WR < 50%: 80% ZZZ-Spar+Imit + 20% ZZZ-PureRL (still zero SelfPlay)
                    slot = idx % 5
                    if slot < 4:
                        tag = "ZZZ-Spar+Imit"
                        cmd = [
                            BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                            "--nnue", champ, "--imitate-zzz",
                            "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                            "--zzz-level", args.zzz_level,
                            "--games", args.gen_games, "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                        ]
                    else:
                        tag = "ZZZ-PureRL"
                        cmd = [
                            BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                            "--nnue", champ, "--no-imitate-zzz",
                            "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                            "--zzz-level", args.zzz_level,
                            "--games", args.gen_games, "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                        ]
                else:
                    # WR >= 50%: 60% ZZZ-Spar+Imit + 20% ZZZ-PureRL + 20% SelfPlay-Warmup
                    slot = idx % 5
                    if slot in (0, 1, 2):
                        tag = "ZZZ-Spar+Imit"
                        cmd = [
                            BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                            "--nnue", champ, "--imitate-zzz",
                            "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                            "--zzz-level", args.zzz_level,
                            "--games", args.gen_games, "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                        ]
                    elif slot == 3:
                        tag = "ZZZ-PureRL"
                        cmd = [
                            BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                            "--nnue", champ, "--no-imitate-zzz",
                            "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                            "--zzz-level", args.zzz_level,
                            "--games", args.gen_games, "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                        ]
                    else:
                        tag = "SelfPlay-Warmup"
                        cmd = [
                            BOT, "--mode", "sp-gen", "--gen-data", tmp,
                            "--nnue", champ,
                            "--games", max(16, args.gen_games), "--pieces", args.gen_pieces,
                            "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                        ]
            else:
                # STAGE1_SURVIVAL: 100% turn-based 1v1 vs ZZZ L8 with DAgger + Grandmaster Mirror (75% champ.nnue!)
                use_nn_now = use_champ and (idx % 4 != 0)
                tag = "ZZZ-Champ+DAgger" if use_nn_now else "ZZZ-HBTS+DAgger"
                gen_g = min(args.gen_games, 16)
                cmd = [
                    BOT, "--mode", "zzz-gen", "--gen-data", tmp,
                    "--imitate-zzz",
                    "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                    "--zzz-level", args.zzz_level,
                    "--games", gen_g, "--pieces", args.gen_pieces,
                    "--budget", args.gen_budget, "--seed", seed, "--threads", args.gen_threads,
                ]
                if use_nn_now:
                    cmd += ["--nnue", champ]

            while eval_waiting.is_set() and not stop_all.is_set():
                time.sleep(0.5)
            if stop_all.is_set():
                break
            try:
                with cpu_lock:
                    if stop_all.is_set():
                        break
                    write_status(run_dir, "gen", idx, f"[{stage}] 采集对抗分片 shard_{idx:04d} ({tag}) || CPU ≤ {cpu_pct:.0f}%")
                    out = run_managed(cmd)
                if tmp.exists():
                    with shard_lock:
                        tmp.replace(dst)
                    summary_line = ""
                    for ln in out.splitlines():
                        if "SUMMARY" in ln or "gen-data" in ln:
                            summary_line = ln.strip()
                    print(f"[Producer] Ready {dst.name} ({tag}) | {summary_line}", flush=True)
            except Exception as e:
                tmp.unlink(missing_ok=True)
                print(f"[Producer] Error ({tag}): {e}", flush=True)
                time.sleep(2.0)

    # Track 3: Async CPU 1v1 Arena Evaluator & 3-Stage Evolution Automaton
    def evaluator_worker():
        while not stop_all.is_set():
            try:
                item = eval_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            r, cand_path, is_baseline = item
            try:
                with state_lock:
                    stage = evo["stage"]
                    cur_gen = evo["generation"]
                    cur_elo = evo["elo"]

                metrics: dict = {}
                arena_m: dict | None = None
                promoted = False
                new_champ = False
                decision = {"promote": False, "reason": "", "regressed": [], "locked_gates": []}

                if stage == "STAGE3_ALPHAZERO" and cand_path is not None and champ.exists():
                    # Stage 3 三道门禁：
                    #   1) 卫冕战 (20g 对称): cand vs champ_v{K}, 要求 wr_champ >= 55%
                    #   2) 名人堂抽检 (10g 对称): PFSP 抽取 2 名 hof/boss 各 5g, 要求综合 wr_hof >= 55%
                    #   3) 锚点回归 (10g 对称): cand vs ZZZ L8 (锁定 1500 Elo), 要求 wr_zzz >= 60%
                    roster.scan_bosses()
                    eval_waiting.set()
                    try:
                        with cpu_lock:
                            write_status(run_dir, "eval", r, f"[STAGE3] 无抢占对称评估 R{r} (eval={args.eval_threads}T)")
                            out_sp = run_managed([
                                BOT, "--mode", "sp-arena",
                                "--nnue", cand_path, "--opp-nnue", champ,
                                "--eval-games", args.eval_games,
                                "--eval-ms", args.eval_ms, "--pieces", 400,
                                "--live-out", run_dir / "live.jsonl",
                                "--seed", 9200, "--threads", args.eval_threads,
                            ], low_priority=False)
                            arena_m = parse_arena_eval(out_sp)

                            # Gate 2: 名人堂 PFSP 抽检（池为空时复用 wr_champ）
                            hof_picks = roster.sample_opponents(2)
                            hof_games_total = 0
                            hof_score_total = 0.0
                            hof_results: list[tuple[str, float, int]] = []
                            for hi, h_opp in enumerate(hof_picks):
                                g_cnt = 5 if len(hof_picks) >= 2 else 10
                                out_h = run_managed([
                                    BOT, "--mode", "sp-arena",
                                    "--nnue", cand_path, "--opp-nnue", h_opp["path"],
                                    "--eval-games", g_cnt,
                                    "--eval-ms", args.eval_ms, "--pieces", 400,
                                    "--seed", 9400 + hi * 173, "--threads", args.eval_threads,
                                ], low_priority=False)
                                hm = parse_arena_eval(out_h)
                                hof_games_total += int(hm["games"])
                                hof_score_total += hm["wr"] * hm["games"]
                                hof_results.append((h_opp["id"], hm["wr"], int(hm["games"])))
                            wr_hof = (hof_score_total / hof_games_total) if hof_games_total > 0 else arena_m["wr"]

                            # Gate 3: ZZZ L8 锚点回归（10g 对称）
                            anchor_games = max(10, args.eval_games // 2)
                            out_zzz = run_managed([
                                BOT, "--mode", "zzz-eval",
                                "--nnue", cand_path,
                                "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                                "--zzz-level", args.zzz_level,
                                "--eval-games", anchor_games,
                                "--eval-ms", args.eval_ms, "--pieces", 400,
                                "--seed", 9000, "--threads", args.eval_threads,
                            ], low_priority=False)
                            zzz_m = parse_zzz_eval(out_zzz)
                    finally:
                        eval_waiting.clear()
                        write_status(run_dir, "gen", r, f"[{stage}] R{r} 评估完成，继续采样训练 || CPU ≤ {cpu_pct:.0f}%")
                    metrics = dict(zzz_m)
                    metrics["wr_champ"] = arena_m["wr"]
                    metrics["wr_champ_pct"] = arena_m["wr_pct"]
                    metrics["wr_hof"] = wr_hof
                    metrics["wr_hof_pct"] = wr_hof * 100.0
                    metrics["arena_elo_delta"] = arena_m["elo_delta"]
                    metrics["elo"] = cur_elo
                    sc = 400.0 * arena_m["wr"] + 250.0 * wr_hof + 250.0 * zzz_m["wr"] + 0.3 * zzz_m["surv_pcs"]

                    ok, rows = zzz_gate_check(metrics, stage)
                    hof_str = ", ".join(f"{oid}:{w*100:.0f}%({gn}g)" for oid, w, gn in hof_results) or "empty"
                    print(f"\n=== [Stage 3 · PFSP League] Round {r} (Gen {cur_gen}) | "
                          f"vs Champ WR={arena_m['wr_pct']:.1f}% ({int(arena_m['wins'])}W-{int(arena_m['losses'])}L) | "
                          f"vs HoF WR={wr_hof*100:.1f}% [{hof_str}] | "
                          f"vs ZZZ L{args.zzz_level} WR={zzz_m['wr_pct']:.1f}% "
                          f"Surv={zzz_m['surv_pcs']:.1f} APP={zzz_m['app']:.3f} APL={zzz_m['apl']:.2f} ===", flush=True)

                    with state_lock:
                        # 同步更新 PFSP 交手对象的 Elo 与胜率（zzz_l8 永远锁 1500.0）
                        cand_elo = cur_elo
                        champ_id = f"champ_v{cur_gen}"
                        if any(o.get("id") == champ_id for o in roster.opponents):
                            cand_elo, _, _ = roster.record_match(champ_id, arena_m["wr"], int(arena_m["games"]), cand_elo=cand_elo, k_cand=32.0, k_opp=16.0, commit_opp=True)
                        for oid, w_o, gn_o in hof_results:
                            cand_elo, _, _ = roster.record_match(oid, w_o, gn_o, cand_elo=cand_elo, k_cand=32.0, k_opp=16.0, commit_opp=True)
                        cand_elo, _, _ = roster.record_match(ANCHOR_ID, zzz_m["wr"], anchor_games, cand_elo=cand_elo, k_cand=32.0, k_opp=16.0, commit_opp=True)

                        league_ok = (arena_m["wr"] >= 0.55 and wr_hof >= 0.55 and zzz_m["wr"] >= 0.60)
                        decision = check_champion_promotion(
                            evo, metrics, sc, stage, r, is_baseline=False, stage3_league_ok=league_ok
                        )
                        if decision["promote"]:
                            evo["generation"] += 1
                            gen_id = evo["generation"]
                            evo["elo"] = round(cand_elo, 1)
                            evo["anchor_fail_streak"] = 0
                            evo["best_wr_zzz"] = max(evo["best_wr_zzz"], zzz_m["wr"])
                            evo["best_surv_pcs"] = max(evo["best_surv_pcs"], zzz_m["surv_pcs"])
                            stagnant_rounds[0] = 0
                            shutil.copyfile(cand_path, champ)
                            shutil.copyfile(cand_path, best)
                            if cand_path.with_suffix(".pt").exists():
                                shutil.copyfile(cand_path.with_suffix(".pt"), champ_pt)
                                shutil.copyfile(cand_path.with_suffix(".pt"), best_pt)
                            hof_nn = hof_dir / f"champ_v{gen_id}.nnue"
                            shutil.copyfile(cand_path, hof_nn)
                            roster.add_champion(gen_id, hof_nn, evo["elo"], r)
                            crush = roster.update_zzz_crush(zzz_m["wr"])
                            try:
                                shutil.copyfile(cand_path, misa_champ)
                            except Exception:
                                pass
                            evo["hall_of_fame"].append({
                                "gen": gen_id, "round": r, "elo": evo["elo"],
                                "wr_champ": round(arena_m["wr"], 4), "wr_hof": round(wr_hof, 4),
                                "wr_zzz": round(zzz_m["wr"], 4), "surv_pcs": round(zzz_m["surv_pcs"], 1),
                                "app": round(zzz_m["app"], 4), "apl": round(zzz_m["apl"], 3),
                                "path": str(hof_nn.name),
                            })
                            evo["hall_of_fame"] = evo["hall_of_fame"][-50:]
                            save_evo_state(run_dir, evo)
                            promoted = new_champ = True
                            metrics["elo"] = evo["elo"]
                            print(f"  >>> PFSP ASCENSION! champ_v{gen_id} PROMOTED | Elo={evo['elo']:.1f} Locked={len(decision['locked_gates'])} ({decision['reason']}, ZZZ crush={crush}/3) -> {hof_nn.name} <<<", flush=True)
                        else:
                            stagnant_rounds[0] += 1
                            roster.update_zzz_crush(zzz_m["wr"])
                            if decision["regressed"]:
                                print(f"  [GateGuard] REJECTED Stage3 R{r}: regressed locked gate(s) {decision['regressed']}", flush=True)
                            else:
                                print(f"  [GateGuard] REJECTED Stage3 R{r}: {decision['reason']}", flush=True)
                            if zzz_m["wr"] < 0.50:
                                evo["anchor_fail_streak"] += 1
                                if evo["anchor_fail_streak"] >= 2:
                                    evo["stage"] = "STAGE2_BEAT_ZZZ"
                                    evo["boss_streak"] = 0
                                    print("  [Guard] ZZZ anchor WR dropped <50% twice -> reinforcing in STAGE2_BEAT_ZZZ", flush=True)
                            else:
                                evo["anchor_fail_streak"] = 0
                            save_evo_state(run_dir, evo)
                else:
                    # Stage 1 (Survival) & Stage 2 (Beat ZZZ L8)
                    eval_cmd = [
                        BOT, "--mode", "zzz-eval",
                        "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
                        "--zzz-level", args.zzz_level,
                        "--eval-games", args.eval_games,
                        "--eval-ms", args.eval_ms, "--pieces", 400,
                        "--live-out", run_dir / "live.jsonl",
                        "--seed", 9000, "--threads", args.eval_threads,
                    ]
                    if cand_path is not None:
                        eval_cmd += ["--nnue", cand_path]
                    eval_waiting.set()
                    try:
                        with cpu_lock:
                            write_status(run_dir, "eval", r, f"[{stage}] 无抢占对称评估 R{r} (eval={args.eval_threads}T · 100ms 公平对战)")
                            out_zzz = run_managed(eval_cmd, low_priority=False)
                            zzz_m = parse_zzz_eval(out_zzz)
                            metrics = dict(zzz_m)
                            metrics["elo"] = zzz_m["elo_est"]
                            sc = zzz_survival_score(metrics, stage)
                            ok, rows = zzz_gate_check(metrics, stage)

                            # Fair 40-game symmetric verification for BOTH Baseline and any WR-tying/beating contender
                            recheck_note = ""
                            with state_lock:
                                champ_wr_cur = float(evo.get("best_wr_zzz", 0.0) or 0.0)
                            do_recheck = is_baseline or ok or (metrics["wr"] >= champ_wr_cur - 1e-6)
                            if do_recheck:
                                re_why = "baseline_40g" if is_baseline else f"wr={metrics['wr_pct']:.1f}%>=champ={champ_wr_cur*100:.1f}%"
                                print(f"  [Recheck] R{r} triggered 40g verification ({re_why}, ok={ok}) -> running independent seed=19000...", flush=True)
                                recheck_cmd = list(eval_cmd)
                                try:
                                    lo_i = recheck_cmd.index("--live-out")
                                    del recheck_cmd[lo_i:lo_i + 2]
                                except ValueError:
                                    pass
                                try:
                                    sd_i = recheck_cmd.index("--seed")
                                    recheck_cmd[sd_i + 1] = 19000
                                except ValueError:
                                    recheck_cmd += ["--seed", 19000]
                                out_zzz2 = run_managed(recheck_cmd, low_priority=False)
                                zzz_m2 = parse_zzz_eval(out_zzz2)
                                merged = {}
                                sum_keys = {"games", "wins", "losses", "draws", "zzz_err"}
                                for k in set(zzz_m.keys()) | set(zzz_m2.keys()):
                                    if k in sum_keys:
                                        merged[k] = zzz_m.get(k, 0.0) + zzz_m2.get(k, 0.0)
                                    else:
                                        merged[k] = 0.5 * (zzz_m.get(k, 0.0) + zzz_m2.get(k, 0.0))
                                g_tot = max(1.0, merged.get("games", 40.0))
                                wr_m = (merged.get("wins", 0.0) + 0.5 * merged.get("draws", 0.0)) / g_tot
                                wr_cl = max(0.02, min(0.98, wr_m))
                                merged["wr"] = wr_m
                                merged["wr_pct"] = wr_m * 100.0
                                merged["elo_est"] = round(1500.0 + 400.0 * math.log10(wr_cl / (1.0 - wr_cl)), 1)
                                merged["elo"] = merged["elo_est"]
                                merged["survival"] = min(1.0, merged.get("surv_pcs", 0.0) / 150.0)
                                if "b2b" in merged:
                                    merged["b2b_pct"] = merged["b2b"]
                                if "t4" in merged:
                                    merged["tetris"] = merged["t4"]
                                recheck_note = f" [40g: {zzz_m['wr_pct']:.0f}%+{zzz_m2['wr_pct']:.0f}%={merged['wr_pct']:.1f}%]"
                                metrics = merged
                                sc = zzz_survival_score(metrics, stage)
                                ok, rows = zzz_gate_check(metrics, stage)
                    finally:
                        eval_waiting.clear()
                        write_status(run_dir, "gen", r, f"[{stage}] R{r} 评估完成，继续采样训练 || CPU ≤ {cpu_pct:.0f}%")

                    tag = "Pure PW-HBTS Baseline" if is_baseline else f"NNUE v2 Round {r}"
                    print(
                        f"\n=== [{stage}] {tag}{recheck_note} | {'BOSS PASS' if ok else 'TRAINING'} | "
                        f"Score={sc:.1f} | Surv={metrics['surv_pcs']:.1f} (P25={metrics['p25_pcs']:.1f}, Med={metrics['med_pcs']:.1f}) | "
                        f"WR={metrics['wr_pct']:.1f}% ({int(metrics['wins'])}W-{int(metrics['losses'])}L) | "
                        f"APP={metrics['app']:.3f}/opp={metrics['opp_app']:.3f} | "
                        f"APL={metrics['apl']:.2f}/opp={metrics['opp_apl']:.2f} | "
                        f"T2={metrics['t2_100']:.1f} T3={metrics['t3_100']:.1f} B2B={metrics['b2b_pct']:.1f}% "
                        f"Holes={metrics.get('holes', 0.0):.2f} (self={metrics.get('self_holes', 0.0):.2f}/opp={metrics.get('opp_holes', 0.0):.2f}) "
                        f"CD={metrics.get('clear_dist', 0.0):.2f}/{metrics.get('opp_clear_dist', 0.0):.2f} Gap={metrics.get('clear_gap', 0.0):.2f}/{metrics.get('opp_clear_gap', 0.0):.2f} "
                        f"SD={metrics.get('sd_rate', 0.0)*100:.1f}% "
                        f"Elo={metrics['elo']:.0f} (err={int(metrics.get('zzz_err', 0))}) ===",
                        flush=True,
                    )

                    with state_lock:
                        # Track best NNUE checkpoint strictly by (WR, tiebreak_score)
                        if not is_baseline and cand_path is not None and cand_path.with_suffix(".pt").exists():
                            cand_key = (float(metrics.get("wr", 0.0)), float(sc))
                            if cand_key > best_nn_key[0]:
                                best_nn_key[0] = cand_key
                                try:
                                    shutil.copyfile(cand_path.with_suffix(".pt"), best_nn_pt)
                                except Exception:
                                    pass
                        decision = check_champion_promotion(evo, metrics, sc, stage, r, is_baseline=is_baseline)
                        if is_baseline:
                            evo["baseline_surv_pcs"] = round(metrics["surv_pcs"], 1)
                            evo["baseline_wr_zzz"] = round(metrics["wr"], 4)
                            evo["best_surv_pcs"] = max(evo["best_surv_pcs"], metrics["surv_pcs"])
                            evo["best_p25_pcs"] = max(evo["best_p25_pcs"], metrics["p25_pcs"])
                            evo["best_wr_zzz"] = max(evo["best_wr_zzz"], metrics["wr"])
                            evo["elo"] = max(evo["elo"], round(metrics["elo"], 1))
                            save_evo_state(run_dir, evo)
                            if decision["locked_gates"]:
                                print(f"  [GateGuard] Baseline locked gates ({len(decision['locked_gates'])}): {decision['locked_gates']}", flush=True)
                        else:
                            if decision["promote"]:
                                evo["best_surv_pcs"] = max(evo["best_surv_pcs"], metrics["surv_pcs"])
                                evo["best_p25_pcs"] = max(evo["best_p25_pcs"], metrics["p25_pcs"])
                                evo["best_wr_zzz"] = max(evo["best_wr_zzz"], metrics["wr"])
                                evo["elo"] = round(metrics["elo"], 1)
                                stagnant_rounds[0] = 0
                                new_champ = True
                                if cand_path is not None and cand_path.resolve() != champ.resolve():
                                    shutil.copyfile(cand_path, champ)
                                    if cand_path.with_suffix(".pt").exists():
                                        shutil.copyfile(cand_path.with_suffix(".pt"), champ_pt)
                                    if sc >= evo.get("baseline_score", -1e18) or decision["newly_unlocked"]:
                                        try:
                                            shutil.copyfile(cand_path, misa_champ)
                                        except Exception:
                                            pass
                                print(f"  >>> NEW CHAMP ({stage}) Score={sc:.1f} Surv={metrics['surv_pcs']:.1f} "
                                      f"WR={metrics['wr_pct']:.1f}% Locked={len(decision['locked_gates'])} "
                                      f"({decision['reason']}) -> {champ} <<<", flush=True)
                            else:
                                stagnant_rounds[0] += 1
                                print(f"  [GateGuard] REJECTED R{r}: {decision['reason']} "
                                      f"(stagnant={stagnant_rounds[0]}, best={evo['best_score']:.1f}, locked={decision['locked_gates']})", flush=True)

                            # Stage transition requires a real promoted Champion + solid win rate & survival (never a rejected 0W-20L model!)
                            if decision["promote"] and not decision["regressed"] and evo["stage"] == "STAGE1_SURVIVAL":
                                if (metrics["wr"] >= 0.25 and metrics["surv_pcs"] >= 175.0 and metrics["p25_pcs"] >= 100.0):
                                    evo["stage"] = "STAGE2_BEAT_ZZZ"
                                    evo["best_score"] = round(zzz_survival_score(evo["champ_metrics"], "STAGE2_BEAT_ZZZ"), 2)
                                    print(f"  >>> STAGE PROMOTION: STAGE1_SURVIVAL -> STAGE2_BEAT_ZZZ! (rebased best_score={evo['best_score']:.1f}) <<<", flush=True)

                            if ok and not decision["regressed"]:
                                evo["boss_streak"] += 1
                                promoted = True
                                if cand_path is not None:
                                    shutil.copyfile(cand_path, best)
                                    if cand_path.with_suffix(".pt").exists():
                                        shutil.copyfile(cand_path.with_suffix(".pt"), best_pt)
                                print(f"  >>> BOSS GATE PASSED (streak={evo['boss_streak']}/2) -> {best} <<<", flush=True)
                                if evo["boss_streak"] >= 2 and evo["stage"] != "STAGE3_ALPHAZERO":
                                    evo["stage"] = "STAGE3_ALPHAZERO"
                                    evo["generation"] = max(1, evo["generation"] + 1)
                                    evo["elo"] = round(max(1550.0, metrics["elo"]), 1)
                                    hof_nn = hof_dir / f"champ_v{evo['generation']}.nnue"
                                    if champ.exists():
                                        shutil.copyfile(champ, hof_nn)
                                    elif cand_path is not None:
                                        shutil.copyfile(cand_path, hof_nn)
                                    roster.add_champion(evo["generation"], hof_nn, evo["elo"], r)
                                    roster.update_zzz_crush(metrics["wr"])
                                    evo["hall_of_fame"].append({
                                        "gen": evo["generation"], "round": r, "elo": evo["elo"],
                                        "wr_champ": 1.0, "wr_zzz": round(metrics["wr"], 4),
                                        "surv_pcs": round(metrics["surv_pcs"], 1), "app": round(metrics["app"], 4),
                                        "apl": round(metrics["apl"], 3), "path": str(hof_nn.name),
                                    })
                                    print(f"  >>> ZZZ TOJ v0.8 CONQUERED! ENTERING STAGE 3: PFSP HALL-OF-FAME LEAGUE (champ_v{evo['generation']}, Elo={evo['elo']:.1f})! <<<", flush=True)
                            else:
                                evo["boss_streak"] = 0
                            save_evo_state(run_dir, evo)

                with state_lock:
                    cur_stage_out = evo["stage"]
                    cur_gen_out = evo["generation"]
                    cur_elo_out = evo["elo"]

                (run_dir / f"round{r}.json").write_text(json.dumps({
                    "round": r, "pass": ok, "promoted": promoted or new_champ,
                    "eval_mode": "zzz_arena", "baseline": is_baseline,
                    "stage": cur_stage_out, "generation": cur_gen_out, "elo": cur_elo_out,
                    "score": round(sc, 2), "metrics": metrics, "arena": arena_m,
                    "reject_reason": "" if (promoted or new_champ or is_baseline) else decision["reason"],
                    "regressed_gates": decision["regressed"],
                    "locked_gates": decision["locked_gates"],
                }, indent=2), encoding="utf-8")

                # Overnight disk hygiene: keep only the latest 6 candidate checkpoints (+ champ/best/hall_of_fame)
                try:
                    cands_nn = sorted(
                        run_dir.glob("cand*.nnue"),
                        key=lambda p: int(m.group(1)) if (m := re.match(r"cand(\d+)\.nnue$", p.name)) else 0,
                    )
                    for old_nn in cands_nn[:-6]:
                        old_nn.unlink(missing_ok=True)
                        old_nn.with_suffix(".pt").unlink(missing_ok=True)
                except Exception:
                    pass
            except Exception as e:
                print(f"[Eval] Round {r} error: {e}", flush=True)
            finally:
                eval_queue.task_done()

    # Cold-start 3 adversarial shards (~20k clean unsaturated groups) before Round 2 training!
    min_init_shards = 3
    while len(list_shards()) < min_init_shards and not stop_all.is_set():
        idx = shard_counter[0] + 1
        shard_counter[0] = idx
        cold_g = min(args.gen_games, 16)
        write_status(run_dir, "gen", start_round, f"冷启动对抗采样 {idx}/{min_init_shards} ({cold_g} 局/分片 vs ZZZ L{args.zzz_level})")
        tmp_init = pool_dir / f".tmp_shard_{idx:04d}.bin"
        dst_init = pool_dir / f"shard_{idx:04d}.bin"
        cold_cmd = [
            BOT, "--mode", "zzz-gen", "--gen-data", tmp_init,
            "--imitate-zzz",
            "--zzz-dll", args.zzz_dll, "--zzz-worker", args.zzz_worker,
            "--zzz-level", args.zzz_level,
            "--games", cold_g, "--pieces", args.gen_pieces,
            "--budget", args.gen_budget, "--seed", 40000 + idx * 997,
            "--threads", args.gen_threads,
        ]
        out_c = run_managed(cold_cmd)
        if tmp_init.exists():
            tmp_init.replace(dst_init)
            sline = next((ln.strip() for ln in out_c.splitlines() if "SUMMARY" in ln), "")
            print(f"[ColdStart] Ready {dst_init.name} ({idx}/{min_init_shards}) | {sline}", flush=True)

    threading.Thread(target=producer_worker, daemon=True).start()
    threading.Thread(target=evaluator_worker, daemon=True).start()

    # Track 1 (Main): RTX 4060 High-Speed Training + Automatic Local-Optimum Escape Controller
    def _shard_idx(p: Path) -> int:
        m = re.match(r"shard_(\d+)\.bin$", p.name)
        return int(m.group(1)) if m else 0

    last_trained_shards: tuple[str, ...] = ()
    last_trained_max_shard: int = -1
    try:
        for r in range(start_round, start_round + args.rounds):
            active_shards = list_shards()[-args.replay_window:]
            shard_sig = tuple(s.name for s in active_shards)
            max_shard = max((_shard_idx(s) for s in active_shards), default=0)
            need_fresh = 2 if (last_trained_max_shard >= 0 and len(active_shards) >= 5) else 1
            if shard_sig == last_trained_shards or (last_trained_max_shard >= 0 and max_shard < last_trained_max_shard + need_fresh):
                with state_lock:
                    st_lbl = evo["stage"]
                write_status(run_dir, "gen", r,
                             f"[{st_lbl}] 等待新对抗分片 (+{need_fresh} fresh, {len(active_shards)} shards) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)")
                while not stop_all.is_set():
                    time.sleep(2.0)
                    cur_shards = list_shards()[-args.replay_window:]
                    cur_sig = tuple(s.name for s in cur_shards)
                    cur_max = max((_shard_idx(s) for s in cur_shards), default=0)
                    cur_need = 2 if (last_trained_max_shard >= 0 and len(cur_shards) >= 5) else 1
                    if cur_shards and cur_sig != last_trained_shards and (last_trained_max_shard < 0 or cur_max >= last_trained_max_shard + cur_need):
                        active_shards, shard_sig, max_shard = cur_shards, cur_sig, cur_max
                        break
            last_trained_shards = shard_sig
            last_trained_max_shard = max_shard

            with state_lock:
                stag = stagnant_rounds[0]
                st_lbl = evo["stage"]
                gen_no = evo["generation"]
                locked_cnt = len(evo.get("locked_gates") or [])
                resume_pt = champ_pt if champ_pt.exists() else (best_nn_pt if best_nn_pt.exists() else None)
                fresh_lim = 14 if champ_pt.exists() else 10
            if (resume_pt is None) or stag >= fresh_lim:
                escape_mode, lr_str, tag_cn = "fresh", "2.6e-3", "Fresh重铸"
                with state_lock:
                    if stag >= fresh_lim:
                        stagnant_rounds[0] = 0
            elif stag in (6, 10):
                escape_mode, lr_str, tag_cn = "perturb", "1.8e-3", "Perturb跳出"
            else:
                escape_mode = "none"
                lr_str = "1.0e-3" if locked_cnt >= 3 else "1.4e-3"
                tag_cn = "Anchor+EMA收敛" if champ_pt.exists() else "BestNN+EMA增量收敛"

            log_path = run_dir / f"round{r}.log"
            cand = run_dir / f"cand{r}.nnue"
            train_ok = False
            with log_path.open("w", encoding="utf-8") as log:
                write_status(
                    run_dir, "train", r,
                    f"[{st_lbl}{f'·Gen{gen_no}' if gen_no else ''}] RTX 4060 {tag_cn} "
                    f"({args.h1}-{args.h2}-{args.h3} · {len(active_shards)} shards · lr={lr_str}) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)",
                )
                train_cmd = [
                    sys.executable, TRAIN,
                    "--data", *[str(s) for s in active_shards],
                    "--out", cand,
                    "--progress", run_dir / "train_progress.json",
                    "--mode", "rl",
                    "--h1", str(args.h1), "--h2", str(args.h2), "--h3", str(args.h3),
                    "--epochs", min(args.epochs, 24),
                    "--batch-groups", args.batch_groups,
                    "--lr", lr_str,
                    "--escape-mode", escape_mode,
                ]
                # Resume from verified Champion if available, otherwise best WR NNUE checkpoint
                # Only anchor once Champion clearly beats 0-NNUE baseline (+4% WR) to prevent anchor lock-in!
                if escape_mode != "fresh" and resume_pt is not None and r > 1:
                    train_cmd += ["--resume", resume_pt]
                    if (escape_mode == "none" and champ_pt.exists()
                            and float(evo.get("best_wr_zzz", 0.0)) >= float(evo.get("baseline_wr_zzz", 0.0)) + 0.04):
                        train_cmd += ["--anchor-ckpt", champ_pt, "--anchor-lambda", "0.008"]
                for attempt in range(1, 4):
                    try:
                        run_managed(train_cmd, log)
                        train_ok = True
                        break
                    except RuntimeError as e:
                        print(f"[TrainRetry] Round {r} attempt {attempt}/3 failed: {e}", flush=True)
                        log.write(f"\n[TrainRetry] attempt {attempt}/3 failed: {e}\n")
                        log.flush()
                        if attempt < 3 and not stop_all.is_set():
                            time.sleep(5.0)
                if train_ok and cand.with_suffix(".pt").exists():
                    shutil.copyfile(cand.with_suffix(".pt"), latest_pt)
            if not train_ok or not cand.exists():
                print(f"[TrainRetry] Round {r} skipped after 3 failed attempts; continuing loop.", flush=True)
                continue

            if escape_mode != "none":
                eval_queue.put((r, cand, False))
            else:
                try:
                    eval_queue.put_nowait((r, cand, False))
                except queue.Full:
                    try:
                        old_item = eval_queue.get_nowait()
                        eval_queue.task_done()
                        if old_item and old_item[2]:
                            eval_queue.put_nowait(old_item)
                            continue
                    except queue.Empty:
                        pass
                    eval_queue.put_nowait((r, cand, False))
    finally:
        stop_all.set()
        cleanup_procs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
