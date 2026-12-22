#!/usr/bin/env python3
"""Stage 6A/6B/6C oracle comparison: ref_bench vs bot_experiment."""
import argparse, re, subprocess, sys

def run(cmd):
    p = subprocess.run(cmd, text=True, capture_output=True)
    return p.stdout + p.stderr

def first(pattern, text, default="-"):
    m = re.search(pattern, text, re.S)
    return m.group(1) if m else default

def parse_ours(out):
    a = {}
    m = re.search(r"Stage 6A pcs=(\d+) atk=(\d+) sent=(\d+) can=(\d+) app=([0-9.]+).*?b2b%=([0-9.]+).*?t1/2/3=(\d+)/(\d+)/(\d+).*?4L=(\d+).*?pc=(\d+).*?tt_hit=([0-9.]+)", out, re.S)
    if m:
        a["6A"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)),
                       canceled=int(m.group(4)), app=float(m.group(5)), b2b=float(m.group(6)),
                       t2=int(m.group(8)), t3=int(m.group(9)), tetris=int(m.group(10)),
                       pc=int(m.group(11)), tt=float(m.group(12)))
    m = re.search(r"Stage 6B A\(pcs=(\d+) atk=(\d+) sent=(\d+) app=([0-9.]+)\).*?B\(pcs=(\d+) atk=(\d+) sent=(\d+) app=([0-9.]+)\).*?tt_hit=([0-9.]+)", out, re.S)
    if m:
        a["6B"] = dict(apcs=int(m.group(1)), aatk=int(m.group(2)), asent=int(m.group(3)), aapp=float(m.group(4)),
                       bpcs=int(m.group(5)), batk=int(m.group(6)), bsent=int(m.group(7)), bapp=float(m.group(8)),
                       tt=float(m.group(9)))
    m = re.search(r"Stage 6C pcs=(\d+) atk=(\d+) sent=(\d+) app=([0-9.]+).*?b2b%=([0-9.]+).*?tt_hit=([0-9.]+)", out, re.S)
    if m:
        a["6C"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)), app=float(m.group(4)),
                       b2b=float(m.group(5)), tt=float(m.group(6)))
    return a

def parse_ref(out):
    r = {}
    m = re.search(r"=== 6A .*?\[PW-HBTS Sprint\] Pcs=(\d+) \| Atk=(\d+) \| Sent=(\d+) \| Can=(\d+) \| APP=([0-9.]+) \| B2B%=([0-9.]+) \| T1/2/3/M=(\d+)/(\d+)/(\d+)/(\d+) \| 4L=(\d+).*?PC=(\d+)", out, re.S)
    if m:
        r["6A"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)),
                       canceled=int(m.group(4)), app=float(m.group(5)), b2b=float(m.group(6)),
                       t2=int(m.group(8)), t3=int(m.group(9)), tetris=int(m.group(10)), pc=int(m.group(11)))
    m = re.search(r"=== 6B Summary.*?\[PW-HBTS-1600\].*?Pcs=(\d+) \| Atk=(\d+) \| Sent=(\d+) \| Can=(\d+) \| APP=([0-9.]+)", out, re.S)
    if m:
        r["6B_A"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)), app=float(m.group(5)))
    m = re.search(r"=== 6B Summary.*?\[Heur-1600\].*?Pcs=(\d+) \| Atk=(\d+) \| Sent=(\d+) \| Can=(\d+) \| APP=([0-9.]+)", out, re.S)
    if m:
        r["6B_B"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)), app=float(m.group(5)))
    m = re.search(r"=== 6C Summary.*?\[Self-Attack AI\].*?Pcs=(\d+) \| Atk=(\d+) \| Sent=(\d+) \| Can=(\d+) \| APP=([0-9.]+) \| B2B%=([0-9.]+)", out, re.S)
    if m:
        r["6C"] = dict(pcs=int(m.group(1)), atk=int(m.group(2)), sent=int(m.group(3)), app=float(m.group(5)), b2b=float(m.group(6)))
    m = re.search(r"\[Eval-TT Stats\].*?HitRate=([0-9.]+)%", out, re.S)
    if m:
        r["tt"] = float(m.group(1))
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="./bin/Release/ref_bench.exe")
    ap.add_argument("--ours", default="./bin/Release/bot_experiment.exe")
    args = ap.parse_args()
    print("[ref]", args.ref, "--vs")
    ref_out = run([args.ref, "--vs"])
    print(ref_out)
    ours = {}
    for stage in ("6a", "6b", "6c"):
        print("[ours]", args.ours, "--stage" + stage)
        ours.update(parse_ours(run([args.ours, "--stage" + stage])))
    ref = parse_ref(ref_out)
    print("\n=== Stage 6 oracle comparison ===")
    print(f"{'metric':28s} {'ref':>12s} {'ours':>12s}")
    pairs = [
        ("6A pcs", ref.get("6A", {}).get("pcs"), ours.get("6A", {}).get("pcs")),
        ("6A atk", ref.get("6A", {}).get("atk"), ours.get("6A", {}).get("atk")),
        ("6A sent", ref.get("6A", {}).get("sent"), ours.get("6A", {}).get("sent")),
        ("6A app", ref.get("6A", {}).get("app"), ours.get("6A", {}).get("app")),
        ("6A t2", ref.get("6A", {}).get("t2"), ours.get("6A", {}).get("t2")),
        ("6A t3", ref.get("6A", {}).get("t3"), ours.get("6A", {}).get("t3")),
        ("6A pc", ref.get("6A", {}).get("pc"), ours.get("6A", {}).get("pc")),
        ("6B A atk", ref.get("6B_A", {}).get("atk"), ours.get("6B", {}).get("aatk")),
        ("6B B atk", ref.get("6B_B", {}).get("atk"), ours.get("6B", {}).get("batk")),
        ("6C atk", ref.get("6C", {}).get("atk"), ours.get("6C", {}).get("atk")),
        ("6C app", ref.get("6C", {}).get("app"), ours.get("6C", {}).get("app")),
        ("TT hit %", ref.get("tt"), max([v.get("tt", 0) for v in ours.values()], default=None)),
    ]
    for name, rv, ov in pairs:
        print(f"{name:28s} {str(rv):>12s} {str(ov):>12s}")
    print("\n注意：ref_bench 使用参考 TetrisVersusEnv/hb_mcts；ours 使用项目 TetrisEnv/TreeContext，")
    print("      规则、发垃圾时机与随机序列不同，逐项数值不保证相等；本表用于定位差异。")

if __name__ == "__main__":
    main()
