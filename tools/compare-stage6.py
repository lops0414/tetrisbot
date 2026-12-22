#!/usr/bin/env python3
"""Stage 6A/6B/6C benchmark parity: reference oracle vs bot_experiment."""
import argparse, re, subprocess

def run(cmd):
    p = subprocess.run(cmd, text=True, capture_output=True)
    return p.stdout + p.stderr

def parse(out):
    r = {}
    m = re.search(
        r"\[PW-HBTS Sprint\s*\] Pcs=(\d+) \| Atk=(\d+) \| Sent=(\d+) \| Can=(\d+) \| "
        r"APP=([0-9.]+) \| B2B%=([0-9.]+)% \| T1/2/3/M=(\d+)/(\d+)/(\d+)/(\d+) \| "
        r"4L=(\d+).*?PC=(\d+)", out, re.S)
    if m:
        r["6A"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)),
                       app=float(m.group(5)), b2b=float(m.group(6)),
                       t2=int(m.group(8)), t3=int(m.group(9)),
                       tetris=int(m.group(10)), pc=int(m.group(11)))
    m = re.search(r"=== 6B Summary.*?WINNER: ([^\n]+)", out, re.S)
    if m:
        r["6B_winner"] = m.group(1)
    m = re.search(
        r"=== 6C Summary.*?\[Self-Attack AI\s*\] Pcs=(\d+) \| Atk=(\d+) \| "
        r"Sent=(\d+) \| Can=(\d+) \| APP=([0-9.]+) \| B2B%=([0-9.]+)%", out, re.S)
    if m:
        r["6C"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)),
                       app=float(m.group(5)), b2b=float(m.group(6)))
    m = re.search(r"\[Eval-TT Stats\].*?HitRate=([0-9.]+)%", out, re.S)
    if m:
        r["tt"] = float(m.group(1))
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="./bin/Release/ref_bench.exe")
    ap.add_argument("--ours", default="./bin/Release/bot_experiment.exe")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    ref_out = run([args.ref, "--vs"])
    ours_out = ""
    for stage in ("6a", "6b", "6c"):
        ours_out += run([args.ours, "--stage" + stage])
    if args.verbose:
        print("=== ref ===")
        print(ref_out)
        print("=== ours ===")
        print(ours_out)

    ref, ours = parse(ref_out), parse(ours_out)
    print("\n=== Stage 6 parity (ref_bench vs bot_experiment --stage6a) ===")
    print(f"{'metric':22s} {'ref':>14s} {'ours':>14s} {'equal':>7s}")
    rows = [
        ("6A pcs", ref.get("6A", {}).get("pcs"), ours.get("6A", {}).get("pcs")),
        ("6A atk", ref.get("6A", {}).get("atk"), ours.get("6A", {}).get("atk")),
        ("6A sent", ref.get("6A", {}).get("sent"), ours.get("6A", {}).get("sent")),
        ("6A app", ref.get("6A", {}).get("app"), ours.get("6A", {}).get("app")),
        ("6A t2", ref.get("6A", {}).get("t2"), ours.get("6A", {}).get("t2")),
        ("6A t3", ref.get("6A", {}).get("t3"), ours.get("6A", {}).get("t3")),
        ("6A pc", ref.get("6A", {}).get("pc"), ours.get("6A", {}).get("pc")),
        ("6B winner", ref.get("6B_winner"), ours.get("6B_winner")),
        ("6C atk", ref.get("6C", {}).get("atk"), ours.get("6C", {}).get("atk")),
        ("6C app", ref.get("6C", {}).get("app"), ours.get("6C", {}).get("app")),
    ]
    bad = 0
    for name, rv, ov in rows:
        eq = (rv == ov)
        if not eq:
            bad += 1
        print(f"{name:22s} {str(rv):>14s} {str(ov):>14s} {str(eq):>7s}")
    print(f"\nparity: {len(rows) - bad}/{len(rows)} equal")
    raise SystemExit(0 if bad == 0 else 2)

if __name__ == "__main__":
    main()
