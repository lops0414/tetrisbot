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


GATE_SPECS = [
    # 纯净火力局 (Sprint · 无垃圾干扰)：纯构筑火力上限、B2B、T-Spin、复合 T-Slot、PC、爆发与堆叠整洁度
    ("sprint", "app", "app", ">="),
    ("sprint", "b2b_pct", "b2b_pct", ">="),
    ("sprint", "t2_100", "t2_100", ">="),
    ("sprint", "t3_100", "t3_100", ">="),
    ("sprint", "ctslot", "ctslot", ">="),
    ("sprint", "pc", "pc", ">="),
    ("sprint", "burst", "burst", ">="),
    ("sprint", "holes", "holes_max", "<="),
    # 抗压实战局 (Combat · 100% 自反垃圾高压)：实战火力保留、借垃圾井消四、挖掘连击、抵消与生存
    ("combat", "combat_app", "combat_app", ">="),
    ("combat", "tetris", "tetris", ">="),
    ("combat", "combo", "combo", ">="),
    ("combat", "cancel", "cancel", ">="),
    ("combat", "survival", "survival", ">="),
]


def merge_split_metrics(sprint: dict, combat: dict) -> dict:
    """Merge Sprint (纯净火力局) + Combat (抗压实战局) into unified gate metrics."""
    m = dict(sprint)
    m["games"] = sprint.get("games", 0.0) + combat.get("games", 0.0)
    m["sprint_games"] = sprint.get("games", 0.0)
    m["combat_games"] = combat.get("games", 0.0)
    # 抗压实战局专属门禁指标：实战火力、借井消四、挖掘连击、抵消率、生存率
    m["combat_app"] = combat["app"]
    m["combat_b2b_pct"] = combat["b2b_pct"]
    m["combat_t2_100"] = combat["t2_100"]
    m["combat_holes"] = combat["holes"]
    m["tetris"] = combat.get("tetris", combat.get("t4", 0.0))
    m["combo"] = combat["combo"]
    m["cancel"] = combat["cancel"]
    m["survival"] = combat["survival"]
    return m


def check(metrics, targets):
    rows, ok = [], True
    for arena, key, tkey, op in GATE_SPECS:
        if tkey not in targets:
            continue
        if key == "combat_app":
            val = metrics.get("combat_app", metrics.get("app", 0.0))
        elif key == "tetris":
            val = metrics.get("tetris", metrics.get("t4", 0.0))
        else:
            val = metrics.get(key, 0.0)
        need = targets[tkey]
        good = (val >= need) if op == ">=" else (val <= need)
        ok &= good
        rows.append((arena, key, val, op, need, good))
    return ok, rows


def composite_score(m, targets=None):
    # 双轨拆分门禁驱动综合分（纯净火力 Sprint + 抗压实战 Combat 均衡牵引）：
    # 已达标项边际衰减，重奖每项新通关门禁 (+25) 并强力牵引 Sprint(APP/T3/C-TSlot/PC/Holes) + Combat(C-APP/Tetris/Combo/Cancel/Surv)！
    s_app = m.get("app", 0.0)
    c_app = m.get("combat_app", s_app)
    s_app_eff = min(s_app, 0.90) * 95.0 + max(0.0, s_app - 0.90) * 25.0
    c_app_eff = min(c_app, 0.95) * 75.0 + max(0.0, c_app - 0.95) * 20.0
    holes = m.get("holes", 0.0)
    holes_pen = holes * 7.0 + max(0.0, holes - 3.0) * 10.0
    c_holes = m.get("combat_holes", holes)
    c_holes_pen = max(0.0, c_holes - 5.0) * 3.0
    base = (
        s_app_eff
        + c_app_eff
        + min(m.get("b2b_pct", 0.0), 80.0) * 1.15 + max(0.0, m.get("b2b_pct", 0.0) - 80.0) * 0.25
        + min(m.get("t2_100", 0.0), 10.0) * 8.5 + max(0.0, m.get("t2_100", 0.0) - 10.0) * 2.0
        + m.get("t3_100", 0.0) * 65.0
        + m.get("ctslot", 0.0) * 34.0
        + m.get("pc", 0.0) * 36.0
        + min(m.get("burst", 0.0), 12.0) * 4.0
        + min(m.get("tetris", m.get("t4", 0.0)), 14.0) * 3.2
        + min(m.get("combo", 0.0), 10.0) * 3.0
        + min(m.get("cancel", 0.0), 0.35) * 40.0
        + m.get("survival", 0.0) * 90.0
        + m.get("apl", 0.0) * 10.0 + m.get("apbc", 0.0) * 12.0
        - holes_pen - c_holes_pen
        - m.get("wt", 0.0) * 0.45 - m.get("wi", 0.0) * 0.15
    )
    if targets:
        _, rows = check(m, targets)
        passed = sum(1 for *_, good in rows if good)
        base += passed * 25.0
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--gen-games", type=int, default=100)
    ap.add_argument("--gen-pieces", type=int, default=190)
    ap.add_argument("--gen-budget", type=int, default=650)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-groups", type=int, default=2048)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--eval-sprint-games", type=int, default=0,
                    help="Pure Sprint (no garbage) eval games; 0 = auto eval_games // 2")
    ap.add_argument("--eval-combat-games", type=int, default=0,
                    help="Combat (100% self-garbage) eval games; 0 = auto eval_games - sprint_games")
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
    sprint_games = args.eval_sprint_games if args.eval_sprint_games > 0 else max(4, args.eval_games // 2)
    combat_games = args.eval_combat_games if args.eval_combat_games > 0 else max(4, args.eval_games - sprint_games)
    print(f"[CPU Cap] total={total_cpus}T target={cpu_pct:.0f}% -> budget={max_cpu_threads}T "
          f"(gen={args.gen_threads}T + eval={args.eval_threads}T, priority=BELOW_NORMAL)", flush=True)
    print(f"[Eval Split] Sprint(纯净火力)={sprint_games}g (seed=9500) + Combat(抗压实战)={combat_games}g (seed=9000)", flush=True)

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
    stagnant_rounds = [0]
    elite_selfplay_unlocked = threading.Event()
    super_selfplay_unlocked = threading.Event()
    stop_all = threading.Event()
    shard_lock = threading.Lock()

    # Auto-resume round number, split-eval best score, and shard counter when --clean is not passed
    existing_rounds = []
    has_split_round = False
    for rp in run_dir.glob("round*.json"):
        m = re.match(r"round(\d+)\.json$", rp.name)
        if m:
            existing_rounds.append(int(m.group(1)))
            try:
                rd = json.loads(rp.read_text(encoding="utf-8"))
                rm = rd.get("metrics") or {}
                if rd.get("eval_mode") == "split" and rm:
                    has_split_round = True
                    sc = composite_score(rm, targets)
                    if sc > best_score[0]:
                        best_score[0] = sc
                c_app = max(rm.get("app", 0), rm.get("combat_app", 0))
                if (c_app >= 0.78 and rm.get("b2b_pct", 0) >= 52.0
                        and rm.get("t2_100", 0) >= 4.5 and rm.get("survival", 0) >= 0.92):
                    elite_selfplay_unlocked.set()
                if (c_app >= 0.88 and rm.get("t2_100", 0) >= 6.0 and rm.get("survival", 0) >= 0.95):
                    super_selfplay_unlocked.set()
            except Exception:
                pass
    existing_cands = [int(m.group(1)) for cp in run_dir.glob("cand*.nnue")
                      if (m := re.match(r"cand(\d+)\.nnue$", cp.name))]
    start_round = max(existing_rounds + existing_cands, default=0) + 1
    existing_shards = [int(m.group(1)) for sp in pool_dir.glob("shard_*.bin")
                       if (m := re.match(r"shard_(\d+)\.bin$", sp.name))]
    shard_counter = [max(existing_shards, default=0)]
    eval_queue: queue.Queue = queue.Queue(maxsize=3)
    # 首次切入双轨拆分评估时，优先对当前 champ.nnue 跑一次 Split Baseline 定标，确保新旧候选同口径公平竞争！
    if not has_split_round and champ.exists():
        eval_queue.put((start_round, champ, True))
        start_round += 1
    if start_round > 1:
        print(f"[Resume] Continuing from Round {start_round} (split_best={best_score[0]:.2f}, "
              f"has_split={has_split_round}, shards={shard_counter[0]}, "
              f"elite_sp={elite_selfplay_unlocked.is_set()}, super_sp={super_selfplay_unlocked.is_set()})", flush=True)

    def list_shards():
        with shard_lock:
            return sorted(pool_dir.glob("shard_*.bin"), key=lambda p: p.stat().st_mtime)

    # Track 2: Continuous CPU Data Producer (adapts self-play ratio automatically once NNUE surpasses Teacher!)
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
            # 自适应自博弈比例：
            #   - NNUE 已大幅超越教师（APP>=0.90 & T2>=6.0 & Surv>=0.95）：75% 高预算冠军自博弈 + 25% 专项教师注入(TST/PC/DT)
            #   - 精英阶段：25% 自博弈 + 75% 教师；冷启动阶段：100% 极速专家教师
            if super_selfplay_unlocked.is_set() and champ.exists():
                use_self = (idx % 4 != 0)
            elif elite_selfplay_unlocked.is_set() and champ.exists():
                use_self = (idx % 4 == 0)
            else:
                use_self = False
            g_games = max(32, args.gen_games * 2 // 5) if use_self else args.gen_games
            g_pieces = max(200, args.gen_pieces) if use_self else args.gen_pieces
            g_budget = max(450, args.gen_budget) if use_self else args.gen_budget
            cmd = [BOT, "--gen-data", tmp, "--games", g_games,
                   "--pieces", g_pieces, "--budget", g_budget,
                   "--seed", 30000 + idx * 997, "--threads", args.gen_threads]
            if use_self:
                cmd += ["--nnue", champ]
            try:
                run_managed(cmd)
                if tmp.exists():
                    with shard_lock:
                        tmp.replace(dst)
                    print(f"[Producer] Ready {dst.name} ({'SuperSelfPlay' if (use_self and super_selfplay_unlocked.is_set()) else ('NNUE-SelfPlay' if use_self else 'Expert-MCTS')})", flush=True)
            except Exception as e:
                tmp.unlink(missing_ok=True)
                print(f"[Producer] Error: {e}", flush=True)
                time.sleep(2.0)

    # Track 3: Async CPU Split Evaluator (Sprint 纯净火力局 + Combat 抗压实战局, never blocks GPU!)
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
                out_sprint = run_managed([
                    BOT, "--eval-games", sprint_games, "--eval-budget", args.eval_budget,
                    "--eval-sprint", "--nnue", cand_path, "--live-out", run_dir / "live.jsonl",
                    "--seed", 9500, "--threads", args.eval_threads,
                ])
                sprint_m = parse_summary(out_sprint)
                out_combat = run_managed([
                    BOT, "--eval-games", combat_games, "--eval-budget", args.eval_budget,
                    "--nnue", cand_path, "--live-out", run_dir / "live.jsonl",
                    "--seed", 9000, "--threads", args.eval_threads,
                ])
                combat_m = parse_summary(out_combat)
                metrics = merge_split_metrics(sprint_m, combat_m)
                ok, rows = check(metrics, targets)
                sc = composite_score(metrics, targets)
                sp_rows = [row for row in rows if row[0] == "sprint"]
                cb_rows = [row for row in rows if row[0] == "combat"]
                sp_ok = sum(1 for *_, good in sp_rows if good)
                cb_ok = sum(1 for *_, good in cb_rows if good)
                passed_cnt = sp_ok + cb_ok
                tag = "Baseline champ.nnue" if is_baseline else f"NNUE v2 Round {r}"
                print(f"\n=== [Split Eval] {tag} | {'PASS' if ok else 'FAIL'} "
                      f"({passed_cnt}/{len(rows)} : Sprint {sp_ok}/{len(sp_rows)} + Combat {cb_ok}/{len(cb_rows)}) "
                      f"| Score={sc:.1f} ===", flush=True)
                print("  [纯净火力 · Sprint]", flush=True)
                for _, key, got, op, need, good in sp_rows:
                    print(f"    {key:11s} {got:8.3f} {op} {need:8.3f}  {'OK' if good else '--'}", flush=True)
                print("  [抗压实战 · Combat]", flush=True)
                for _, key, got, op, need, good in cb_rows:
                    print(f"    {key:11s} {got:8.3f} {op} {need:8.3f}  {'OK' if good else '--'}", flush=True)
                promoted = False
                with state_lock:
                    if ok:
                        if cand_path.resolve() != best.resolve():
                            shutil.copyfile(cand_path, best)
                            if cand_path.with_suffix(".pt").exists():
                                shutil.copyfile(cand_path.with_suffix(".pt"), best_pt)
                        promoted = True
                        print(f"  >>> PROMOTED TO {best} <<<", flush=True)
                    if sc > best_score[0]:
                        best_score[0] = sc
                        stagnant_rounds[0] = 0
                        if cand_path.resolve() != champ.resolve():
                            shutil.copyfile(cand_path, champ)
                            if cand_path.with_suffix(".pt").exists():
                                shutil.copyfile(cand_path.with_suffix(".pt"), champ_pt)
                        print(f"  >>> {'BASELINE CALIBRATED' if is_baseline else 'NEW CHAMP v2'} "
                              f"(Score={sc:.1f}, Gates={passed_cnt}/{len(rows)}) -> {champ} <<<", flush=True)
                        c_app = max(metrics["app"], metrics.get("combat_app", 0.0))
                        if (c_app >= 0.78 and metrics["b2b_pct"] >= 52.0
                                and metrics["t2_100"] >= 4.5 and metrics["survival"] >= 0.92):
                            elite_selfplay_unlocked.set()
                        if (c_app >= 0.88 and metrics["t2_100"] >= 6.0 and metrics["survival"] >= 0.95):
                            super_selfplay_unlocked.set()
                            print("  >>> UNLOCKED 75% SUPER-ELITE SELF-PLAY! <<<", flush=True)
                    elif not is_baseline:
                        stagnant_rounds[0] += 1
                        print(f"  [Stagnation] {stagnant_rounds[0]} consecutive non-improving eval(s) (best={best_score[0]:.1f})", flush=True)
                (run_dir / f"round{r}.json").write_text(json.dumps({
                    "round": r, "pass": ok, "promoted": promoted,
                    "eval_mode": "split", "baseline": is_baseline,
                    "score": round(sc, 2), "metrics": metrics,
                    "sprint": sprint_m, "combat": combat_m,
                }, indent=2), encoding="utf-8")
            except Exception as e:
                print(f"[Eval] Round {r} error: {e}", flush=True)
            finally:
                eval_queue.task_done()

    if not list_shards():
        write_status(run_dir, "gen", 1, f"冷启动采样 {args.gen_games} 局 (dySpawn=-18 双轨专家)")
        first_shard = pool_dir / "shard_0001.bin"
        shard_counter[0] = 1
        run_managed([BOT, "--gen-data", first_shard, "--games", args.gen_games,
                     "--pieces", args.gen_pieces, "--budget", args.gen_budget,
                     "--seed", 30997, "--threads", args.gen_threads + args.eval_threads])

    threading.Thread(target=producer_worker, daemon=True).start()
    threading.Thread(target=evaluator_worker, daemon=True).start()

    # Track 1 (Main): RTX 4060 High-Speed Training + Automatic Local-Optimum Escape Controller
    last_trained_shards: tuple[str, ...] = ()
    trained_in_session = 0
    try:
        for r in range(start_round, start_round + args.rounds):
            active_shards = list_shards()[-args.replay_window:]
            shard_sig = tuple(s.name for s in active_shards)
            if shard_sig == last_trained_shards:
                write_status(run_dir, "gen", r,
                             f"等待新双轨专家分片 ({len(active_shards)} shards) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)")
                while not stop_all.is_set():
                    time.sleep(2.0)
                    cur_shards = list_shards()[-args.replay_window:]
                    cur_sig = tuple(s.name for s in cur_shards)
                    if cur_sig != last_trained_shards and cur_shards:
                        active_shards, shard_sig = cur_shards, cur_sig
                        break
            last_trained_shards = shard_sig
            trained_in_session += 1

            # 自动跳出局部最优调度器：
            #   - 无可用 champ 或停滞 >= 4 轮：Fresh-Init 干净重训（彻底摆脱旧局部最优盆地，在新全量分片池重铸表示）
            #   - 停滞 >= 2 轮：Perturb 权重扰动 + row_res 0.45x 收缩 + 高 LR SGDR 震荡跳出
            #   - 正常轮：从 champ.pt 平滑微调（SGDR + EMA + 早停）
            with state_lock:
                stag = stagnant_rounds[0]
            if (not champ_pt.exists()) or stag >= 4:
                escape_mode, lr_str, tag_cn = "fresh", "3.2e-3", "Fresh重铸跳出局部最优"
                with state_lock:
                    if stag >= 4:
                        stagnant_rounds[0] = 0
            elif stag >= 2:
                escape_mode, lr_str, tag_cn = "perturb", "2.6e-3", "Perturb扰动+SGDR跳出"
            else:
                escape_mode, lr_str, tag_cn = "none", "1.8e-3", "EMA+SGDR极速收敛"

            log_path = run_dir / f"round{r}.log"
            cand = run_dir / f"cand{r}.nnue"
            with log_path.open("w", encoding="utf-8") as log:
                write_status(run_dir, "train", r,
                             f"RTX 4060 {tag_cn} ({len(active_shards)} shards · lr={lr_str}) || CPU ≤ {cpu_pct:.0f}% ({args.gen_threads}+{args.eval_threads}T)")
                train_cmd = [
                    sys.executable, TRAIN,
                    "--data", *[str(s) for s in active_shards],
                    "--out", cand,
                    "--progress", run_dir / "train_progress.json",
                    "--mode", "rl",
                    "--epochs", args.epochs,
                    "--batch-groups", args.batch_groups,
                    "--lr", lr_str,
                    "--escape-mode", escape_mode,
                ]
                resume_src = champ_pt if champ_pt.exists() else (latest_pt if latest_pt.exists() else None)
                if escape_mode != "fresh" and resume_src is not None and r > 1:
                    train_cmd += ["--resume", resume_src]
                run_managed(train_cmd, log)
                if cand.with_suffix(".pt").exists():
                    shutil.copyfile(cand.with_suffix(".pt"), latest_pt)

            # Enqueue for async evaluation (never drop perturb/fresh escape candidates or baseline!)
            if escape_mode != "none":
                eval_queue.put((r, cand, False))
            else:
                try:
                    eval_queue.put_nowait((r, cand, False))
                except queue.Full:
                    try:
                        old_item = eval_queue.get_nowait()
                        eval_queue.task_done()
                        if old_item and old_item[2]:  # Never evict baseline calibration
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
