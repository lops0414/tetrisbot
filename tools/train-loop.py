#!/usr/bin/env python3
"""Iterative NNUE train/eval loop with quantified gates.

Metrics: APP, B2B%, T2/T3 per 100 pieces, max combo, PC, burst attack,
cancel rate (downstack), holes, max height, survival.
"""
import argparse, json, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "bin" / "Release" / "bot_experiment.exe"
TRAIN = ROOT / "tools" / "train-nnue.py"

def run(cmd, log):
    print("+", " ".join(map(str, cmd)), flush=True)
    p = subprocess.run([str(c) for c in cmd], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write(p.stdout)
    log.flush()
    if p.returncode != 0:
        print(p.stdout[-4000:])
        raise SystemExit(f"command failed: {cmd}")

def parse_summary(text):
    m = re.search(
        r"EVAL_SUMMARY games=(\d+) app=([0-9.]+) b2b=([0-9.]+) "
        r"t2_100=([0-9.]+) t3_100=([0-9.]+) combo=([0-9.]+) pc=([0-9.]+) "
        r"burst=([0-9.]+) cancel=([0-9.]+) holes=([0-9.]+) mh=([0-9.]+) "
        r"survival=([0-9.]+)", text, re.S)
    if not m:
        raise SystemExit("no EVAL_SUMMARY in output")
    keys = ["games", "app", "b2b_pct", "t2_100", "t3_100", "combo", "pc",
            "burst", "cancel", "holes", "mh", "survival"]
    return {k: float(v) for k, v in zip(keys, m.groups())}

def write_status(run_dir, phase, round_no, note=""):
    (run_dir / "status.json").write_text(
        json.dumps({"phase": phase, "round": round_no, "note": note}, ensure_ascii=False),
        encoding="utf-8")

def check(metrics, targets):
    rows = []
    ok = True
    for key in ("app", "b2b_pct", "t2_100", "t3_100", "combo", "pc", "burst", "cancel", "survival"):
        good = metrics[key] >= targets[key]
        ok &= good
        rows.append((key, metrics[key], ">=", targets[key], good))
    good = metrics["holes"] <= targets["holes_max"]
    ok &= good
    rows.append(("holes", metrics["holes"], "<=", targets["holes_max"], good))
    return ok, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--gen-games", type=int, default=2)
    ap.add_argument("--gen-pieces", type=int, default=80)
    ap.add_argument("--gen-budget", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eval-games", type=int, default=2)
    ap.add_argument("--eval-budget", type=int, default=200)
    ap.add_argument("--targets", default=str(ROOT / "tools" / "train-targets.json"))
    ap.add_argument("--run-dir", default=str(ROOT / "runs"))
    args = ap.parse_args()
    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best = run_dir / "best.nnue"
    best_pt = run_dir / "best.pt"
    for r in range(1, args.rounds + 1):
        log_path = run_dir / f"round{r}.log"
        data = run_dir / f"gen{r}.bin"
        cand = run_dir / f"cand{r}.nnue"
        with log_path.open("w", encoding="utf-8") as log:
            write_status(run_dir, "gen", r, f"CPU 采样 {args.gen_games} 局")
            run([BOT, "--gen-data", data, "--games", args.gen_games,
                 "--pieces", args.gen_pieces, "--budget", args.gen_budget,
                 "--seed", 5000 + r], log)
            write_status(run_dir, "train", r, f"GPU 训练 {args.epochs} epochs")
            train = [sys.executable, TRAIN, "--data", data, "--out", cand,
                     "--mode", "rl", "--epochs", args.epochs]
            if best_pt.exists():
                train += ["--resume", best_pt]
            run(train, log)
            write_status(run_dir, "eval", r, "CPU 评估")
            run([BOT, "--eval-games", args.eval_games, "--eval-budget", args.eval_budget,
                 "--nnue", cand, "--live-out", run_dir / "live.jsonl",
                 "--seed", 6000 + r], log)
            text = log_path.read_text(encoding="utf-8")
            metrics = parse_summary(text)
            ok, rows = check(metrics, targets)
            print(f"\n=== round {r} / {'PASS' if ok else 'FAIL'} ===")
            for key, got, op, need, good in rows:
                print(f"{key:10s} {got:8.3f} {op} {need:8.3f}  {'OK' if good else '--'}")
            write_status(run_dir, "done", r, "PASS" if ok else "FAIL")
            (run_dir / f"round{r}.json").write_text(
                json.dumps({"round": r, "pass": ok, "metrics": metrics}, indent=2),
                encoding="utf-8")
            if ok:
                shutil.copyfile(cand, best)
                pt = cand.with_suffix(".pt")
                if pt.exists():
                    shutil.copyfile(pt, best_pt)
                print(f"promoted -> {best}")
            else:
                print("candidate not promoted; keep best")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
