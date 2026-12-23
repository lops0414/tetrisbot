#!/usr/bin/env python3
"""
3-Track Zero-Wait GPU-Saturated Training Orchestrator for TetrisBot NNUE v2:
  - Track 1 (Main / RTX 4060): Continuously trains NNUE v2 (20-row + vertical + 512-64-64) with ZERO idle wait!
  - Track 2 (Background CPU Producer): Continuously generates fresh dySpawn=-18 expert (or elite self-play) shards.
  - Track 3 (Background CPU Evaluator): Asynchronously evaluates each exported candN.nnue on fixed seed 9000,
    streams live gameplay to the Shadcn dashboard, and promotes champ.nnue / best.nnue.
"""
import argparse
import atexit
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "bin" / "Release" / "bot_experiment.exe"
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


def parse_summary(text: str):
    m = re.search(r"EVAL_SUMMARY\s+(.+)", text)
    if not m:
        raise RuntimeError("no EVAL_SUMMARY in output")
    kv = dict(re.findall(r"([a-zA-Z0-9_]+)=([0-9.]+)", m.group(1)))
    key_map = {
        "games": "games", "app": "app", "b2b": "b2b_pct", "t2_100": "t2_100", "t3_100": "t3_100",
        "combo": "combo", "pc": "pc", "burst": "burst", "cancel": "cancel",
        "holes": "holes", "mh": "mh", "survival": "survival",
        "apl": "apl", "apbc": "apbc", "s1": "s1", "s2": "s2", "s3": "s3", "t4": "t4",
        "t0": "t0", "t1": "t1", "t2": "t2", "t3": "t3", "wt": "wt", "wi": "wi",
        "ctslot": "ctslot", "inh": "inh",
    }
    out = {}
    for src, dst in key_map.items():
        if src in kv:
            out[dst] = float(kv[src])
    if "t4" in out:
        out["tetris"] = out["t4"]
    for req in ("games", "app", "b2b_pct", "t2_100", "t3_100", "combo", "pc", "burst", "cancel", "holes", "mh", "survival"):
        if req not in out:
            raise RuntimeError(f"missing {req} in EVAL_SUMMARY")
    return out


def write_status(run_dir: Path, phase: str, round_no: int, note: str = ""):
    (run_dir / "status.json").write_text(
        json.dumps({"phase": phase, "round": round_no, "note": note}, ensure_ascii=False),
        encoding="utf-8")


def check(metrics, targets):
    rows, ok = [], True
    for key in ("app", "b2b_pct", "t2_100", "t3_100", "ctslot", "tetris", "combo", "pc", "burst", "cancel", "survival"):
        if key not in targets:
            continue
        val = metrics.get(key, metrics.get("t4", 0.0) if key == "tetris" else 0.0)
        good = val >= targets[key]
        ok &= good
        rows.append((key, val, ">=", targets[key], good))
    good = metrics["holes"] <= targets["holes_max"]
    ok &= good
    rows.append(("holes", metrics["holes"], "<=", targets["holes_max"], good))
    return ok, rows


def composite_score(m):
    return (
        m["app"] * 100.0 + m["b2b_pct"] * 0.75 + m["t2_100"] * 7.5 + m["t3_100"] * 30.0
        + m.get("ctslot", 0.0) * 14.0
        + m.get("apl", 0.0) * 18.0 + m.get("apbc", 0.0) * 22.0
        + m["combo"] * 3.0 + m["pc"] * 18.0 + m["burst"] * 2.0 + m["cancel"] * 40.0
        + m["survival"] * 80.0 - m["holes"] * 2.5
        - m.get("wt", 0.0) * 0.65 - m.get("wi", 0.0) * 0.25
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--gen-games", type=int, default=100)
    ap.add_argument("--gen-pieces", type=int, default=190)
    ap.add_argument("--gen-budget", type=int, default=650)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-groups", type=int, default=2048)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--eval-budget", type=int, default=400)
    ap.add_argument("--replay-window", type=int, default=12)
    ap.add_argument("--cpu-pct", type=float, default=50.0,
                    help="Max CPU usage percentage (10-100); auto-computes gen/eval threads unless explicitly overridden")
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
        # Leave headroom for GPU main thread & OS: split ~70% producer / ~30% evaluator within cpu-pct cap
        worker_budget = max(2, max_cpu_threads - 1)
        args.eval_threads = max(1, min(6, round(worker_budget * 0.30)))
        args.gen_threads = max(1, worker_budget - args.eval_threads)
    else:
        if args.gen_threads <= 0:
            args.gen_threads = max(1, max_cpu_threads - max(1, args.eval_threads))
        if args.eval_threads <= 0:
            args.eval_threads = max(1, max_cpu_threads - args.gen_threads)
    print(f"[CPU Cap] total={total_cpus}T target={cpu_pct:.0f}% -> budget={max_cpu_threads}T "
          f"(gen={args.gen_threads}T + eval={args.eval_threads}T, priority=BELOW_NORMAL)", flush=True)

    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    pool_dir = run_dir / "v2_pool"
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)

    if args.clean:
        for pat in ("round*.json", "round*.log", "cand*.nnue", "cand*.pt",
                    "champ.nnue", "champ.pt", "train_progress.json"):
            for p in run_dir.glob(pat):
                p.unlink(missing_ok=True)
        for p in pool_dir.glob("*.bin"):
            p.unlink(missing_ok=True)

    best = run_dir / "best.nnue"
    best_pt = run_dir / "best.pt"
    champ = run_dir / "champ.nnue"
    champ_pt = run_dir / "champ.pt"
    latest_pt = run_dir / "latest.pt"

    state_lock = threading.Lock()
    best_score = [-1e18]
    elite_selfplay_unlocked = threading.Event()
    stop_all = threading.Event()
    shard_lock = threading.Lock()

    # Auto-resume round number, best score, and shard counter when --clean is not passed
    existing_rounds = []
    for rp in run_dir.glob("round*.json"):
        m = re.match(r"round(\d+)\.json$", rp.name)
        if m:
            existing_rounds.append(int(m.group(1)))
            try:
                rd = json.loads(rp.read_text(encoding="utf-8"))
                sc = float(rd.get("score", -1e18))
                if sc > best_score[0]:
                    best_score[0] = sc
                rm = rd.get("metrics") or {}
                if rm.get("app", 0) >= 0.65 and rm.get("b2b_pct", 0) >= 48.0 and rm.get("survival", 0) >= 0.95:
                    elite_selfplay_unlocked.set()
            except Exception:
                pass
    existing_cands = [int(m.group(1)) for cp in run_dir.glob("cand*.nnue")
                      if (m := re.match(r"cand(\d+)\.nnue$", cp.name))]
    start_round = max(existing_rounds + existing_cands, default=0) + 1
    existing_shards = [int(m.group(1)) for sp in pool_dir.glob("shard_*.bin")
                       if (m := re.match(r"shard_(\d+)\.bin$", sp.name))]
    shard_counter = [max(existing_shards, default=0)]
    eval_queue: queue.Queue = queue.Queue(maxsize=2)
    if start_round > 1:
        print(f"[Resume] Continuing from Round {start_round} (best_score={best_score[0]:.2f}, "
              f"shards={shard_counter[0]}, elite_selfplay={elite_selfplay_unlocked.is_set()})", flush=True)

    def list_shards():
        with shard_lock:
            return sorted(pool_dir.glob("shard_*.bin"), key=lambda p: p.stat().st_mtime)

    # Track 2: Continuous CPU Data Producer
    def producer_worker():
        while not stop_all.is_set():
            shards = list_shards()
            if len(shards) > args.replay_window + 4:
                for old in shards[: len(shards) - (args.replay_window + 4)]:
                    old.unlink(missing_ok=True)
            idx = shard_counter[0] + 1
            shard_counter[0] = idx
            tmp = pool_dir / f".tmp_shard_{idx:04d}.bin"
            dst = pool_dir / f"shard_{idx:04d}.bin"
            use_self = elite_selfplay_unlocked.is_set() and champ.exists() and (idx % 2 == 0)
            cmd = [BOT, "--gen-data", tmp, "--games", args.gen_games,
                   "--pieces", args.gen_pieces, "--budget", args.gen_budget,
                   "--seed", 30000 + idx * 997, "--threads", args.gen_threads]
            if use_self:
                cmd += ["--nnue", champ]
            try:
                run_managed(cmd)
                if tmp.exists():
                    with shard_lock:
                        tmp.replace(dst)
                    print(f"[Producer] Ready {dst.name} ({'NNUE-SelfPlay' if use_self else 'Expert-MCTS'})", flush=True)
            except Exception as e:
                tmp.unlink(missing_ok=True)
                print(f"[Producer] Error: {e}", flush=True)
                time.sleep(2.0)

    # Track 3: Async CPU Evaluator (never blocks GPU!)
    def evaluator_worker():
        while not stop_all.is_set():
            try:
                item = eval_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            r, cand_path = item
            try:
                out_eval = run_managed([
                    BOT, "--eval-games", args.eval_games, "--eval-budget", args.eval_budget,
                    "--nnue", cand_path, "--live-out", run_dir / "live.jsonl",
                    "--seed", 9000, "--threads", args.eval_threads,
                ])
                metrics = parse_summary(out_eval)
                ok, rows = check(metrics, targets)
                sc = composite_score(metrics)
                print(f"\n=== [Eval] NNUE v2 Round {r} | {'PASS' if ok else 'FAIL'} | Score={sc:.1f} ===", flush=True)
                for key, got, op, need, good in rows:
                    print(f"  {key:10s} {got:8.3f} {op} {need:8.3f}  {'OK' if good else '--'}", flush=True)
                promoted = False
                with state_lock:
                    if ok:
                        shutil.copyfile(cand_path, best)
                        if cand_path.with_suffix(".pt").exists():
                            shutil.copyfile(cand_path.with_suffix(".pt"), best_pt)
                        promoted = True
                        print(f"  >>> PROMOTED TO {best} <<<", flush=True)
                    if sc > best_score[0]:
                        best_score[0] = sc
                        shutil.copyfile(cand_path, champ)
                        if cand_path.with_suffix(".pt").exists():
                            shutil.copyfile(cand_path.with_suffix(".pt"), champ_pt)
                        print(f"  >>> NEW CHAMP v2 (Score={sc:.1f}) -> {champ} <<<", flush=True)
                        if metrics["app"] >= 0.65 and metrics["b2b_pct"] >= 48.0 and metrics["survival"] >= 0.95:
                            elite_selfplay_unlocked.set()
                            print("  >>> UNLOCKED ELITE SELF-PLAY! <<<", flush=True)
                (run_dir / f"round{r}.json").write_text(json.dumps({
                    "round": r, "pass": ok, "promoted": promoted,
                    "score": round(sc, 2), "metrics": metrics,
                }, indent=2), encoding="utf-8")
            except Exception as e:
                print(f"[Eval] Round {r} error: {e}", flush=True)
            finally:
                eval_queue.task_done()

    if not list_shards():
        write_status(run_dir, "gen", 1, f"冷启动采样 {args.gen_games} 局 (dySpawn=-18 专家)")
        first_shard = pool_dir / "shard_0001.bin"
        shard_counter[0] = 1
        run_managed([BOT, "--gen-data", first_shard, "--games", args.gen_games,
                     "--pieces", args.gen_pieces, "--budget", args.gen_budget,
                     "--seed", 30997, "--threads", args.gen_threads + args.eval_threads])

    threading.Thread(target=producer_worker, daemon=True).start()
    threading.Thread(target=evaluator_worker, daemon=True).start()

    # Track 1 (Main): RTX 4060 Training (strictly waits for a fresh shard before re-training to avoid overfitting)
    last_trained_shards: tuple[str, ...] = ()
    try:
        for r in range(start_round, start_round + args.rounds):
            active_shards = list_shards()[-args.replay_window:]
            shard_sig = tuple(s.name for s in active_shards)
            if shard_sig == last_trained_shards:
                write_status(run_dir, "gen", r,
                             f"等待新双轨评估分片就绪 ({len(active_shards)} shards) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)")
                while not stop_all.is_set():
                    time.sleep(2.0)
                    cur_shards = list_shards()[-args.replay_window:]
                    cur_sig = tuple(s.name for s in cur_shards)
                    if cur_sig != last_trained_shards and cur_shards:
                        active_shards, shard_sig = cur_shards, cur_sig
                        break
            last_trained_shards = shard_sig
            log_path = run_dir / f"round{r}.log"
            cand = run_dir / f"cand{r}.nnue"
            with log_path.open("w", encoding="utf-8") as log:
                write_status(run_dir, "train", r,
                             f"RTX 4060 训练 NNUE v2 ({len(active_shards)} shards · {args.epochs} ep) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)")
                train_cmd = [
                    sys.executable, TRAIN,
                    "--data", *[str(s) for s in active_shards],
                    "--out", cand,
                    "--progress", run_dir / "train_progress.json",
                    "--mode", "rl",
                    "--epochs", args.epochs,
                    "--batch-groups", args.batch_groups,
                ]
                resume_src = champ_pt if champ_pt.exists() else (latest_pt if latest_pt.exists() else None)
                if resume_src is not None and r > 1:
                    train_cmd += ["--resume", resume_src, "--lr", "1.4e-3"]
                run_managed(train_cmd, log)
                if cand.with_suffix(".pt").exists():
                    shutil.copyfile(cand.with_suffix(".pt"), latest_pt)

            # Enqueue for async evaluation (non-blocking if queue has room, else drop stale pending eval)
            try:
                eval_queue.put_nowait((r, cand))
            except queue.Full:
                try:
                    eval_queue.get_nowait()
                    eval_queue.task_done()
                except queue.Empty:
                    pass
                eval_queue.put_nowait((r, cand))
    finally:
        stop_all.set()
        cleanup_procs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
