#!/usr/bin/env python3
"""
4-Hour Closed-Loop Evolutionary + RL Trainer for TetrisBot (Pure PW-HBTS + Residual NNUE)
  Strict RULE-12: 100% Pure PW-HBTS search (NO Beam Search).
  Strict RULE-15: C7/C10 infinite-time completeness bounds enforced (pw_pow >= 0.16, anytime_eps >= 0.03).

Architecture ("哪个参数变异了导致胜率上升就往那边靠"):
  1. Phase A (Hours 0.0 -> 2.5, or early exit once Held-Out 40g WR >= 55%):
     - Sep-CMA-ES + Antithetic/Mirrored Perturbation (lambda=10 = 5 mirrored +/-z pairs, mu=4)
     - Common Random Numbers (CRN) 16 paired-seed games/candidate vs zzz_toj_v08.dll L8 @ 100ms/move
     - WR-first continuous tie-break fitness + per-parameter WR-sensitivity directional tracking
     - Strict Stage-2 Held-Out 40g Verification Ratchet (fixed unseen seed=90001) -> runs/champ_genome.json
  2. Phase B (Hours 2.5 -> 4.0):
     - On-policy high-budget (900 sims) ZZZ+DAgger data generation using the promoted champ_genome.json
     - Leak-free RTX 4060 Residual NNUE training (per-shard tail val split, loss_v_rank=0, frozen row_res warmup)
     - Joint Sep-CMA-ES Co-Evolution of NNUE Fusion Gate + Eval/Search Genome with the same 40g Held-Out WR Ratchet
       (NNUE is ONLY promoted to champ.nnue if it strictly beats Pure PW-HBTS Champion on held-out 40g WR!)
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "bin" / "Release" / "bot_experiment.exe"
ZZZ_WORKER = ROOT / "bin-x86" / "Release" / "zzz_worker_x86.exe"
ZZZ_DLL = ROOT / "misamino_fix" / "zzz_toj_v08.dll"
TRAIN_NNUE = ROOT / "tools" / "train-nnue.py"

BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
ACTIVE_PROCS: set[subprocess.Popen] = set()


def cleanup_procs() -> None:
    for p in list(ACTIVE_PROCS):
        try:
            if p.poll() is None:
                p.kill()
        except Exception:
            pass
    ACTIVE_PROCS.clear()


atexit.register(cleanup_procs)


@dataclass(frozen=True)
class GeneSpec:
    name: str
    default: float
    lo: float
    hi: float
    kind: str  # "log", "lin", "int"
    phase: str  # "A" or "B"

    def encode(self, val: float) -> float:
        """Map physical parameter value -> normalized [-1, 1] coordinate."""
        v = max(self.lo, min(self.hi, float(val)))
        if self.kind == "log":
            a, b = math.log(self.lo), math.log(self.hi)
            u = (math.log(v) - a) / max(1e-9, b - a)
        else:
            u = (v - self.lo) / max(1e-9, self.hi - self.lo)
        return 2.0 * u - 1.0

    def decode(self, z: float) -> float | int:
        """Map normalized [-1, 1] coordinate -> physical parameter value."""
        u = max(0.0, min(1.0, 0.5 * (float(z) + 1.0)))
        if self.kind == "log":
            a, b = math.log(self.lo), math.log(self.hi)
            v = math.exp(a + u * (b - a))
            return round(v, 4)
        v = self.lo + u * (self.hi - self.lo)
        if self.kind == "int":
            return int(round(v))
        return round(v, 4)


# 38-dim Orthogonal Wave-2 Genome (centered on baked Wave-1 120g Champion + new T-Mini/T2/Split-Garb genes)
GENOME_SPECS: list[GeneSpec] = [
    # --- Terrain & Downstack (11) ---
    GeneSpec("g_height", 1.00, 0.50, 1.85, "log", "A"),
    GeneSpec("g_htrans", 1.00, 0.45, 1.85, "log", "A"),
    GeneSpec("g_vtrans", 1.00, 0.45, 1.85, "log", "A"),
    GeneSpec("g_secwell", 1.00, 0.40, 2.00, "log", "A"),
    GeneSpec("open_well_bonus", 60.0, 0.0, 200.0, "int", "A"),
    GeneSpec("g_cav", 1.00, 0.50, 1.85, "log", "A"),
    GeneSpec("g_hlines", 1.00, 0.50, 1.85, "log", "A"),
    GeneSpec("g_blk", 1.00, 0.50, 1.85, "log", "A"),
    GeneSpec("g_overhang", 1.00, 0.45, 1.85, "log", "A"),
    GeneSpec("g_garb_blk", 1.00, 0.40, 2.60, "log", "A"),
    GeneSpec("g_garb_open", 1.00, 0.40, 2.60, "log", "A"),
    # --- T-Spin / T-Mini / B2B / APL / Discipline (14) ---
    GeneSpec("g_tslot", 1.00, 0.50, 1.85, "log", "A"),
    GeneSpec("g_tvalley", 1.00, 0.35, 2.40, "log", "A"),
    GeneSpec("t_partial_overhang_relief", 320.0, 0.0, 750.0, "int", "A"),
    GeneSpec("mini_b2b_bonus", 280.0, -80.0, 680.0, "int", "A"),
    GeneSpec("g_ts1", 1.00, 0.55, 2.10, "log", "A"),
    GeneSpec("g_hold", 1.00, 0.45, 2.00, "log", "A"),
    GeneSpec("g_atk", 1.00, 0.55, 1.85, "log", "A"),
    GeneSpec("g_tspin", 1.00, 0.60, 1.85, "log", "A"),
    GeneSpec("g_tetris", 1.00, 0.50, 1.90, "log", "A"),
    GeneSpec("g_b2b", 1.00, 0.45, 2.20, "log", "A"),
    GeneSpec("g_combo", 1.00, 0.50, 1.90, "log", "A"),
    GeneSpec("g_clear_pen", 1.00, 0.45, 1.90, "log", "A"),
    GeneSpec("g_waste", 1.00, 0.45, 1.90, "log", "A"),
    GeneSpec("leaf_b2b_bonus", 118.0, 0.0, 380.0, "int", "A"),
    GeneSpec("leaf_combo_bonus", 38.0, 0.0, 160.0, "int", "A"),
    # --- Chain Tempo / Burst Rail (4) ---
    GeneSpec("tempo_dry_start", 7.0, 5.0, 10.0, "int", "A"),
    GeneSpec("tempo_dry_lin", 1.16, 0.0, 2.20, "lin", "A"),
    GeneSpec("tempo_atk_pen", 0.65, 0.0, 1.80, "lin", "A"),
    GeneSpec("burst_lin", 0.22, 0.0, 1.00, "lin", "A"),
    # --- Pure PW-HBTS Search & C7/C10 Schedule (9, RULE-12 & RULE-15 compliant) ---
    GeneSpec("spread_c", 0.23, 0.05, 0.50, "lin", "A"),
    GeneSpec("bv_w_base", 0.49, 0.35, 0.85, "lin", "A"),
    GeneSpec("getbest_bv_w", 0.81, 0.55, 0.98, "lin", "A"),
    GeneSpec("d0_min_top_cap", 29.0, 12.0, 46.0, "int", "A"),
    GeneSpec("d0_check_lim", 6.0, 3.0, 9.0, "int", "A"),
    GeneSpec("inherit_n_cap", 10.0, 4.0, 18.0, "int", "A"),
    GeneSpec("pw_d0_c", 1.52, 1.00, 2.40, "lin", "A"),
    GeneSpec("pw_d0_pow", 0.28, 0.20, 0.42, "lin", "A"),
    GeneSpec("anytime_eps", 0.34, 0.05, 0.40, "lin", "A"),
    # --- Phase B: NNUE Fusion Gate (7, strictly decoupled policy/value) ---
    GeneSpec("nn_heur_leaf_scale", 0.92, 0.65, 1.25, "lin", "B"),
    GeneSpec("nn_leaf_val_scale", 1.24, 0.00, 3.20, "lin", "B"),
    GeneSpec("nn_leaf_cap", 3.18, 0.50, 5.50, "lin", "B"),
    GeneSpec("nn_prior_heur_w", 0.53, 0.15, 0.95, "lin", "B"),
    GeneSpec("nn_prior_pol_w", 1.82, 0.20, 2.80, "lin", "B"),
    GeneSpec("nn_root_pol_scale", 0.20, 0.00, 0.85, "lin", "B"),
    GeneSpec("nn_max_depth", 2.0, 0.0, 3.0, "int", "B"),
]

SPEC_BY_NAME = {s.name: s for s in GENOME_SPECS}
PHASE_A_IDX = [i for i, s in enumerate(GENOME_SPECS) if s.phase == "A"]
PHASE_B_IDX = list(range(len(GENOME_SPECS)))


def default_vector() -> np.ndarray:
    return np.array([s.encode(s.default) for s in GENOME_SPECS], dtype=np.float64)


def vector_to_genome(vec: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, s in enumerate(GENOME_SPECS):
        out[s.name] = s.decode(float(vec[i]))
    # Always enforce P0-1 safety invariant: policy_logit never leaks into leaf terrain!
    out["nn_leaf_pol_scale"] = 0.0
    out["nn_horizon_enable"] = 0
    return out


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def parse_zzz_eval_summary(text: str) -> dict[str, float]:
    """Parse ZZZ_EVAL_SUMMARY line from bot_experiment.exe stdout."""
    m_line = None
    for line in text.splitlines():
        if "ZZZ_EVAL_SUMMARY" in line:
            m_line = line
    if not m_line:
        return {}
    out: dict[str, float] = {}
    for tok in re.findall(r"([A-Za-z0-9_/]+)=([-+]?\d+(?:\.\d+)?)", m_line):
        k, v = tok
        k_norm = "sims_s" if k == "sims/s" else k
        try:
            out[k_norm] = float(v)
        except ValueError:
            pass
    if "wr" in out:
        out["wr_pct"] = round(out["wr"] * 100.0, 2)
    if "b2b" in out:
        out["b2b_pct"] = out["b2b"]
    if "t4" in out:
        out["tetris"] = out["t4"]
    if "elo_est" in out:
        out["elo"] = out["elo_est"]
    out["survival"] = 1.0
    return out


def compute_fitness(m: dict[str, float]) -> float:
    """
    WR-first continuous tie-break fitness vs ZZZ L8:
      - +6.25% WR (1 more win in 16g) = +625 pts -> strictly dominates tie-breakers!
      - Tie-breakers reward ZZZ-beating fundamentals: APP edge, APL edge, clean holes (<=3.0), T2/100, B2B%, p25_pcs.
    """
    wr = float(m.get("wr", 0.0))
    app_diff = float(m.get("app", 0.0)) - float(m.get("opp_app", 1.19))
    apl_diff = float(m.get("apl", 0.0)) - float(m.get("opp_apl", 1.70))
    holes = float(m.get("holes", 5.0))
    t2_100 = float(m.get("t2_100", 0.0))
    b2b = float(m.get("b2b", 0.0))
    p25 = float(m.get("p25_pcs", 0.0))
    surv = float(m.get("surv_pcs", 0.0))
    return (
        10000.0 * wr
        + 350.0 * app_diff
        + 160.0 * apl_diff
        - 90.0 * max(0.0, holes - 3.0)
        + 18.0 * t2_100
        + 4.0 * b2b
        + 0.45 * p25
        + 0.25 * surv
    )


def run_cmd(cmd: list[str], log_file: Path | None = None) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=BELOW_NORMAL,
    )
    ACTIVE_PROCS.add(proc)
    lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if log_file is not None:
                with log_file.open("a", encoding="utf-8") as lf:
                    lf.write(line)
        rc = proc.wait()
    finally:
        ACTIVE_PROCS.discard(proc)
    return rc, "".join(lines)


def eval_candidate(
    genome_path: Path,
    games: int,
    seed: int,
    eval_ms: int,
    threads: int,
    zzz_level: int,
    nnue_path: Path | None = None,
    live_out: Path | None = None,
) -> dict[str, float]:
    cmd = [
        str(BOT),
        "--mode", "zzz-eval",
        "--eval-games", str(games),
        "--pieces", "350",
        "--eval-ms", str(eval_ms),
        "--eval-budget", "60000",
        "--zzz-level", str(zzz_level),
        "--zzz-worker", str(ZZZ_WORKER),
        "--zzz-dll", str(ZZZ_DLL),
        "--seed", str(seed),
        "--threads", str(threads),
        "--genome", str(genome_path),
    ]
    if nnue_path is not None and nnue_path.exists():
        cmd += ["--nnue", str(nnue_path)]
    if live_out is not None:
        cmd += ["--live-out", str(live_out)]
    t0 = time.time()
    rc, out = run_cmd(cmd)
    dt = time.time() - t0
    m = parse_zzz_eval_summary(out)
    m["wall_s"] = round(dt, 2)
    if rc != 0 or not m:
        print(f"[EvalWarn] rc={rc} genome={genome_path.name} output_tail={out[-300:]!r}", flush=True)
    return m


class SepCMAES:
    """Separable CMA-ES with antithetic mirrored sampling + per-dimension WR-sensitivity tracking."""

    def __init__(self, active_idx: list[int], mean: np.ndarray, sigma: float = 0.22):
        self.active_idx = list(active_idx)
        self.dim = len(self.active_idx)
        self.mean = mean.copy()
        self.sigma = float(sigma)
        self.C_diag = np.ones(self.dim, dtype=np.float64)
        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.gen = 0
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim * self.dim))

    def set_active_idx(self, new_active_idx: list[int], new_sigma: float = 0.20) -> None:
        """Expand active subspace (Phase A -> Phase B) while preserving evolved mean."""
        old_map = {idx: pos for pos, idx in enumerate(self.active_idx)}
        new_C = np.ones(len(new_active_idx), dtype=np.float64)
        for pos, idx in enumerate(new_active_idx):
            if idx in old_map:
                new_C[pos] = max(0.35, min(1.5, self.C_diag[old_map[idx]]))
        self.active_idx = list(new_active_idx)
        self.dim = len(self.active_idx)
        self.C_diag = new_C
        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.sigma = float(new_sigma)
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim * self.dim))

    def ask_mirrored(self, rng: np.random.Generator, n_pairs: int = 5) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """
        Return 2*n_pairs candidates as (full_vec, step_z_active, pair_sign) where each pair is (+z, -z).
        """
        std_diag = np.sqrt(np.clip(self.C_diag, 0.04, 4.0))
        cands: list[tuple[np.ndarray, np.ndarray, int]] = []
        # Draw orthogonalized Gaussian basis via QR on blocks when possible for ultra-low variance
        Z = rng.standard_normal((n_pairs, self.dim))
        if n_pairs <= self.dim:
            Q, _ = np.linalg.qr(Z.T)
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            Z = Q.T * norms
        for k in range(n_pairs):
            z = Z[k]
            for sgn in (+1, -1):
                step = sgn * self.sigma * std_diag * z
                full = self.mean.copy()
                full[self.active_idx] = np.clip(full[self.active_idx] + step, -1.0, 1.0)
                eff_z = (full[self.active_idx] - self.mean[self.active_idx]) / (self.sigma * std_diag + 1e-12)
                cands.append((full, eff_z, sgn))
        return cands

    def tell(
        self,
        cands: list[tuple[np.ndarray, np.ndarray, int]],
        fitnesses: list[float],
        wrs: list[float],
        mu: int = 4,
    ) -> list[tuple[str, float, float]]:
        """Update mean, C_diag, sigma toward top-mu elites & return top WR-boosting parameter sensitivities."""
        lam = len(cands)
        mu = max(2, min(mu, lam // 2))
        order = sorted(range(lam), key=lambda i: fitnesses[i], reverse=True)
        raw_w = np.array([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=np.float64)
        weights = raw_w / raw_w.sum()
        mu_eff = 1.0 / float(np.sum(weights * weights))

        std_diag = np.sqrt(np.clip(self.C_diag, 0.04, 4.0))
        old_m = self.mean[self.active_idx].copy()

        # Weighted recombination of top-mu elites (strictly pulling toward WR-winning mutations!)
        z_w = np.zeros(self.dim, dtype=np.float64)
        y_w = np.zeros(self.dim, dtype=np.float64)
        new_m = np.zeros(self.dim, dtype=np.float64)
        for rank, idx in enumerate(order[:mu]):
            w_r = weights[rank]
            x_r = cands[idx][0][self.active_idx]
            new_m += w_r * x_r
            y_r = (x_r - old_m) / max(1e-9, self.sigma)
            y_w += w_r * y_r
            z_w += w_r * (y_r / (std_diag + 1e-12))

        self.mean[self.active_idx] = np.clip(new_m, -1.0, 1.0)

        # Standard Sep-CMA-ES learning rates
        n = float(self.dim)
        c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_sigma
        c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        c_1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
        # Separable speedup boost (Ros & Hansen 2008)
        c_1_sep = min(0.25, c_1 * (n + 1.5) / 3.0)
        c_mu_sep = min(0.35, c_mu * (n + 1.5) / 3.0)

        self.p_sigma = (1.0 - c_sigma) * self.p_sigma + math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * z_w
        p_norm = float(np.linalg.norm(self.p_sigma))
        h_sig = 1.0 if p_norm / math.sqrt(max(1e-12, 1.0 - (1.0 - c_sigma) ** (2 * (self.gen + 1)))) < (1.4 + 2.0 / (n + 1.0)) * self.chi_n else 0.0
        self.p_c = (1.0 - c_c) * self.p_c + h_sig * math.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w

        rank_mu = np.zeros(self.dim, dtype=np.float64)
        for rank, idx in enumerate(order[:mu]):
            y_r = (cands[idx][0][self.active_idx] - old_m) / max(1e-9, self.sigma)
            rank_mu += weights[rank] * (y_r * y_r)

        self.C_diag = (
            (1.0 - c_1_sep - c_mu_sep) * self.C_diag
            + c_1_sep * (self.p_c * self.p_c + (1.0 - h_sig) * c_c * (2.0 - c_c) * self.C_diag)
            + c_mu_sep * rank_mu
        )
        self.C_diag = np.clip(self.C_diag, 0.08, 2.5)
        self.sigma *= math.exp((c_sigma / d_sigma) * (p_norm / self.chi_n - 1.0))
        self.sigma = max(0.06, min(0.42, self.sigma))
        self.gen += 1

        # Compute exact mirrored WR sensitivity per parameter: positive means +delta improved WR!
        sens: list[tuple[str, float, float]] = []
        n_pairs = lam // 2
        for pos, gidx in enumerate(self.active_idx):
            gname = GENOME_SPECS[gidx].name
            wr_corr = 0.0
            fit_corr = 0.0
            for k in range(n_pairs):
                i_plus, i_minus = 2 * k, 2 * k + 1
                dz = float(cands[i_plus][0][gidx] - cands[i_minus][0][gidx])
                if abs(dz) > 1e-6:
                    wr_corr += (wrs[i_plus] - wrs[i_minus]) * (1.0 if dz > 0 else -1.0)
                    fit_corr += (fitnesses[i_plus] - fitnesses[i_minus]) * (1.0 if dz > 0 else -1.0)
            delta_m = float(self.mean[gidx] - old_m[pos])
            sens.append((gname, wr_corr / max(1, n_pairs), delta_m))
        sens.sort(key=lambda t: abs(t[1]) * 10.0 + abs(t[2]), reverse=True)
        return sens[:8]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_idx": self.active_idx,
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "C_diag": self.C_diag.tolist(),
            "p_sigma": self.p_sigma.tolist(),
            "p_c": self.p_c.tolist(),
            "gen": self.gen,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SepCMAES":
        obj = cls(d["active_idx"], np.array(d["mean"], dtype=np.float64), float(d["sigma"]))
        obj.C_diag = np.array(d["C_diag"], dtype=np.float64)
        obj.p_sigma = np.array(d["p_sigma"], dtype=np.float64)
        obj.p_c = np.array(d["p_c"], dtype=np.float64)
        obj.gen = int(d["gen"])
        return obj


def update_dashboard_files(
    run_dir: Path,
    round_num: int,
    stage: str,
    metrics: dict[str, float],
    champ_metrics: dict[str, float],
    champ_round: int,
    champ_wr: float,
    champ_fitness: float,
    baseline_wr: float,
    baseline_fitness: float,
    baseline_surv: float,
    promoted: bool,
    reject_reason: str,
    generation: int,
    phase: str,
    top_shifts: list[tuple[str, float, float]] | None = None,
) -> None:
    """Keep live-dashboard.py (0.0.0.0:8765) 100% synced in real time."""
    wr = float(metrics.get("wr", 0.0))
    elo = float(metrics.get("elo", 1500.0))
    fit = compute_fitness(metrics)
    round_doc = {
        "round": round_num,
        "pass": bool(wr >= 0.50),
        "promoted": promoted,
        "eval_mode": "zzz_arena",
        "baseline": (round_num == 1),
        "stage": stage,
        "phase": phase,
        "generation": generation,
        "elo": round(elo, 1),
        "score": round(fit, 2),
        "metrics": metrics,
        "arena": None,
        "reject_reason": reject_reason,
        "regressed_gates": [],
        "locked_gates": [],
        "top_param_shifts": [
            {"param": k, "wr_dir": round(w, 4), "mean_delta": round(dm, 4)}
            for (k, w, dm) in (top_shifts or [])
        ],
    }
    write_json_atomic(run_dir / f"round{round_num}.json", round_doc)

    evo_doc = {
        "arena_mode": "zzz",
        "stage": stage,
        "phase": phase,
        "zzz_level": 8,
        "boss_streak": 1 if champ_wr >= 0.55 else 0,
        "anchor_fail_streak": 0,
        "generation": generation,
        "elo": round(float(champ_metrics.get("elo", 1500.0)), 1),
        "baseline_score": round(baseline_fitness, 2),
        "baseline_surv_pcs": round(baseline_surv, 1),
        "baseline_wr_zzz": round(baseline_wr, 4),
        "best_score": round(champ_fitness, 2),
        "best_surv_pcs": round(float(champ_metrics.get("surv_pcs", 0.0)), 2),
        "best_p25_pcs": round(float(champ_metrics.get("p25_pcs", 0.0)), 1),
        "best_wr_zzz": round(champ_wr, 4),
        "champ_round": champ_round,
        "champ_metrics": champ_metrics,
        "champ_pass": bool(champ_wr >= 0.50),
        "locked_gates": [],
        "hall_of_fame": [],
    }
    write_json_atomic(run_dir / "evolution_state.json", evo_doc)


def write_status(run_dir: Path, round_num: int, phase_txt: str, stage: str, gen: int, extra: dict[str, Any] | None = None) -> None:
    doc = {
        "round": round_num,
        "phase": phase_txt,
        "stage": stage,
        "generation": gen,
        "ts": time.time(),
    }
    if extra:
        doc.update(extra)
    write_json_atomic(run_dir / "status.json", doc)


def eval_dual_seed(
    genome_path: Path,
    total_games: int,
    anchor_seed: int,
    unseen_seed: int,
    eval_ms: int,
    threads: int,
    zzz_level: int,
    nnue_path: Path | None = None,
    live_out: Path | None = None,
) -> tuple[dict[str, float], float, float]:
    """
    Zero Winner's Curse dual-seed confirmation:
      - Half games on fixed anchor_seed (apples-to-apples continuity)
      - Half games on fresh rotating unseen_seed (strict out-of-sample generalization!)
    """
    g1 = max(2, (total_games // 2) & ~1)
    g2 = max(2, (total_games - g1) & ~1)
    m1 = eval_candidate(genome_path, g1, anchor_seed, eval_ms, threads, zzz_level, nnue_path=nnue_path, live_out=live_out)
    m2 = eval_candidate(genome_path, g2, unseen_seed, eval_ms, threads, zzz_level, nnue_path=nnue_path, live_out=None)
    if not m1 or not m2:
        return (m1 or m2), float((m1 or {}).get("wr", 0.0)), float((m2 or {}).get("wr", 0.0))
    n1, n2 = float(m1.get("games", g1)), float(m2.get("games", g2))
    nt = max(1.0, n1 + n2)
    comb: dict[str, float] = {}
    sum_keys = {"games", "wins", "losses", "draws", "time", "wall_s", "zzz_err"}
    for k in set(m1.keys()) | set(m2.keys()):
        v1 = float(m1.get(k, 0.0))
        v2 = float(m2.get(k, 0.0))
        if k in sum_keys:
            comb[k] = round(v1 + v2, 4)
        else:
            comb[k] = round((v1 * n1 + v2 * n2) / nt, 4)
    wr = (comb.get("wins", 0.0) + 0.5 * comb.get("draws", 0.0)) / nt
    comb["wr"] = round(wr, 4)
    comb["wr_pct"] = round(wr * 100.0, 2)
    wr_c = max(0.02, min(0.98, wr))
    elo = 1500.0 + 400.0 * math.log10(wr_c / (1.0 - wr_c))
    comb["elo_est"] = round(elo, 1)
    comb["elo"] = round(elo, 1)
    comb["b2b_pct"] = comb.get("b2b", 0.0)
    comb["tetris"] = comb.get("t4", 0.0)
    comb["survival"] = 1.0
    return comb, float(m1.get("wr", 0.0)), float(m2.get("wr", 0.0))


def train_phase_b_nnue(
    run_dir: Path,
    champ_genome_path: Path,
    pool_dir: Path,
    nnue_idx: int,
    threads: int,
    zzz_level: int,
    prev_pt: Path | None = None,
    gen_games: int = 32,
    gen_budget: int = 1000,
    num_new_shards: int = 1,
    gen_nnue_path: Path | None = None,
) -> Path | None:
    """Phase B: Generate clean on-policy champion shards + train leak-free RTX 4060 Residual NNUE."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(pool_dir.glob("evolve_shard_*.bin"))
    next_sid = 1
    for p in existing:
        m = re.search(r"evolve_shard_(\d+)\.bin$", p.name)
        if m:
            next_sid = max(next_sid, int(m.group(1)) + 1)

    for s_i in range(max(1, num_new_shards)):
        sid = next_sid + s_i
        shard_path = pool_dir / f"evolve_shard_{sid:03d}.bin"
        tmp_shard = pool_dir / f".tmp_evolve_shard_{sid:03d}.bin"
        seed = 77001 + sid * 9199
        print(f"\n[Phase B] Generating on-policy shard #{sid} ({gen_games}g @ budget={gen_budget}, nnue={gen_nnue_path.name if gen_nnue_path else '0NN'})...", flush=True)
        gen_cmd = [
            str(BOT),
            "--mode", "zzz-gen",
            "--gen-data", str(tmp_shard),
            "--imitate-zzz",
            "--zzz-dll", str(ZZZ_DLL),
            "--zzz-worker", str(ZZZ_WORKER),
            "--zzz-level", str(zzz_level),
            "--games", str(gen_games),
            "--pieces", "320",
            "--budget", str(gen_budget),
            "--seed", str(seed),
            "--threads", str(threads),
            "--genome", str(champ_genome_path),
        ]
        if gen_nnue_path is not None and gen_nnue_path.exists():
            gen_cmd += ["--nnue", str(gen_nnue_path)]
        rc, out = run_cmd(gen_cmd, log_file=run_dir / f"phaseb_gen_{sid}.log")
        if rc != 0 or not tmp_shard.exists() or tmp_shard.stat().st_size < 4096:
            print(f"[Phase B] Shard #{sid} generation failed rc={rc}", flush=True)
            continue
        os.replace(tmp_shard, shard_path)
        for line in out.splitlines():
            if "ZZZ_GEN_SUMMARY" in line:
                print(f"  {line}", flush=True)

    shards = sorted(str(p) for p in pool_dir.glob("evolve_shard_*.bin"))[-10:]
    if not shards:
        return None
    out_nnue = run_dir / f"evolve_nnue_v{nnue_idx}.nnue"
    print(f"[Phase B] Training leak-free RTX 4060 Residual NNUE v{nnue_idx} on {len(shards)} shard(s) -> {out_nnue.name}...", flush=True)
    tr_cmd = [
        sys.executable, str(TRAIN_NNUE),
        "--data", *shards,
        "--out", str(out_nnue),
        "--progress", str(run_dir / "train_progress.json"),
        "--mode", "rl",
        "--h1", "128", "--h2", "64", "--h3", "64",
        "--epochs", "28",
        "--min-epochs", "10",
        "--patience", "6",
        "--batch-groups", "1024",
        "--lr", "1.5e-3",
        "--val-weight", "1.40",
        "--loss-v-rank", "0.0",
        "--res-freeze-epochs", "3",
        "--escape-mode", "none" if (prev_pt and prev_pt.exists()) else "fresh",
    ]
    if prev_pt and prev_pt.exists():
        tr_cmd += ["--resume", str(prev_pt)]
    rc, out = run_cmd(tr_cmd, log_file=run_dir / f"phaseb_train_{nnue_idx}.log")
    if rc != 0 or not out_nnue.exists():
        print(f"[Phase B] NNUE training failed rc={rc}", flush=True)
        return None
    tail = [ln for ln in out.splitlines() if ("Epoch " in ln or "[Export]" in ln or "[EarlyStop]" in ln or "[Split]" in ln)]
    for ln in tail[-6:]:
        print(f"  {ln}", flush=True)
    return out_nnue


def main() -> int:
    ap = argparse.ArgumentParser(description="4-Hour Closed-Loop Sep-CMA-ES + Residual NNUE Trainer")
    ap.add_argument("--run-dir", type=str, default=str(ROOT / "runs"))
    ap.add_argument("--hours", type=float, default=4.0, help="Total wall-clock training budget in hours")
    ap.add_argument("--phase-a-hours", type=float, default=2.6, help="Max hours in Phase A before launching Phase B NNUE Co-Evolution")
    ap.add_argument("--eval-ms", type=int, default=100, help="Fair ms/move vs ZZZ L8")
    ap.add_argument("--zzz-level", type=int, default=8)
    ap.add_argument("--screen-games", type=int, default=16, help="Stage-1 CRN paired games per candidate")
    ap.add_argument("--confirm-games", type=int, default=60, help="Stage-2 unbiased dual-seed games (30 anchor + 30 unseen)")
    ap.add_argument("--pairs", type=int, default=4, help="Antithetic mirrored pairs per generation (lambda = 2*pairs)")
    ap.add_argument("--mu", type=int, default=3, help="Top-mu elites for Sep-CMA-ES update")
    ap.add_argument("--threads", type=int, default=16, help="Parallel CPU threads (out of 22T)")
    ap.add_argument("--heldout-seed", type=int, default=90001, help="Fixed anchor seed for half of Stage-2 confirmation")
    ap.add_argument("--wave2-shards", type=int, default=3, help="Initial high-budget on-policy shards when starting directly in Phase B")
    ap.add_argument("--nnue-refresh-every", type=int, default=4, help="Generate 2 fresh on-policy shards + retrain NNUE every K Phase-B gens")
    ap.add_argument("--init-nnue", type=str, default="", help="Optional existing clean NNUE to warm-start Phase B immediately")
    ap.add_argument("--fresh", action="store_true", help="Archive previous round*.json/evolve_state.json and start clean")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = run_dir / "evolve_cands"
    cand_dir.mkdir(parents=True, exist_ok=True)
    hof_dir = run_dir / "hall_of_fame"
    hof_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = run_dir / "evolve_nnue_pool"

    state_file = run_dir / "evolve_state.json"
    hist_file = run_dir / "evolve_history.json"
    champ_genome_path = run_dir / "champ_genome.json"
    champ_nnue_path = run_dir / "champ.nnue"
    best_nnue_path = run_dir / "best.nnue"

    warm_nnue_backup: Path | None = None
    if args.init_nnue and Path(args.init_nnue).exists():
        warm_nnue_backup = run_dir / "wave2_warm_init.nnue"
        if Path(args.init_nnue).resolve() != warm_nnue_backup.resolve():
            shutil.copyfile(args.init_nnue, warm_nnue_backup)
            src_pt = Path(args.init_nnue).with_suffix(".pt")
            if src_pt.exists():
                shutil.copyfile(src_pt, warm_nnue_backup.with_suffix(".pt"))

    if args.fresh:
        arch = run_dir / f"archive_pre_evolve_{int(time.time())}"
        arch.mkdir(parents=True, exist_ok=True)
        for pat in ("round*.json", "round*.log", "evolution_state.json", "evolve_state.json", "evolve_history.json", "champ_genome.json", "cand*.nnue", "cand*.pt", "champ.nnue", "best.nnue"):
            for p in run_dir.glob(pat):
                try:
                    shutil.move(str(p), str(arch / p.name))
                except Exception:
                    pass
        print(f"[Fresh] Archived previous run artifacts to {arch}", flush=True)

    t_global_start = time.time()
    t_deadline = t_global_start + args.hours * 3600.0
    t_phase_b_start = t_global_start + args.phase_a_hours * 3600.0
    rng = np.random.default_rng(20261231)

    # Load or initialize state
    if state_file.exists() and not args.fresh:
        st = json.loads(state_file.read_text(encoding="utf-8"))
        cma = SepCMAES.from_dict(st["cma"])
        phase = str(st.get("phase", "PHASE_A_PURE_HBTS"))
        round_num = int(st.get("round_num", 1))
        champ_vec = np.array(st["champ_vec"], dtype=np.float64)
        champ_metrics = dict(st["champ_metrics"])
        champ_wr = float(st["champ_wr"])
        champ_fitness = float(st["champ_fitness"])
        champ_round = int(st["champ_round"])
        baseline_wr = float(st["baseline_wr"])
        baseline_fitness = float(st["baseline_fitness"])
        baseline_surv = float(st["baseline_surv"])
        active_nnue_str = st.get("active_nnue")
        active_nnue = Path(active_nnue_str) if active_nnue_str else None
        nnue_ver = int(st.get("nnue_ver", 0))
        last_nnue_gen = int(st.get("last_nnue_gen", 0))
        history = json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.exists() else []
        print(f"[Resume] Phase={phase} Gen={cma.gen} Round={round_num} ChampWR={champ_wr*100:.1f}% Fit={champ_fitness:.1f}", flush=True)
    else:
        start_phase_b = (args.phase_a_hours <= 0.001) or (warm_nnue_backup is not None)
        phase = "PHASE_B_NNUE_COEVOLVE" if start_phase_b else "PHASE_A_PURE_HBTS"
        init_vec = default_vector()
        cma = SepCMAES(PHASE_B_IDX if start_phase_b else PHASE_A_IDX, init_vec, sigma=0.20)
        write_json_atomic(champ_genome_path, vector_to_genome(init_vec))
        active_nnue = None
        nnue_ver = 0
        last_nnue_gen = 0

        if start_phase_b:
            if warm_nnue_backup is not None and warm_nnue_backup.exists():
                shutil.copyfile(warm_nnue_backup, champ_nnue_path)
                active_nnue = champ_nnue_path
            write_status(run_dir, 1, "wave2_gen_train_nnue", "STAGE2_BEAT_ZZZ", 0)
            nnue_ver = 2
            trained_nn = train_phase_b_nnue(
                run_dir, champ_genome_path, pool_dir, nnue_ver,
                threads=args.threads, zzz_level=args.zzz_level,
                prev_pt=warm_nnue_backup.with_suffix(".pt") if (warm_nnue_backup and warm_nnue_backup.with_suffix(".pt").exists()) else None,
                gen_games=32, gen_budget=1000,
                num_new_shards=max(1, args.wave2_shards),
                gen_nnue_path=active_nnue,
            )
            if trained_nn is not None and trained_nn.exists():
                active_nnue = trained_nn
                shutil.copyfile(trained_nn, champ_nnue_path)

        write_status(run_dir, 1, f"baseline_{args.confirm_games}g", "STAGE2_BEAT_ZZZ", 0)
        print(f"\n=== [Wave-2 Closed-Loop Spiral] Unbiased Baseline ({args.confirm_games}g Dual-Seed @ {args.eval_ms}ms vs ZZZ L{args.zzz_level}, {args.threads}T, NNUE={active_nnue.name if active_nnue else '0NN'}) ===", flush=True)
        base_m, b_wr1, b_wr2 = eval_dual_seed(
            champ_genome_path, args.confirm_games, args.heldout_seed, 55555,
            args.eval_ms, args.threads, args.zzz_level,
            nnue_path=active_nnue, live_out=run_dir / "live.jsonl",
        )
        baseline_wr = float(base_m.get("wr", 0.0))
        baseline_fitness = compute_fitness(base_m)
        baseline_surv = float(base_m.get("surv_pcs", 0.0))
        champ_vec = init_vec.copy()
        champ_metrics = dict(base_m)
        champ_wr = baseline_wr
        champ_fitness = baseline_fitness
        champ_round = 1
        round_num = 1
        history = [{
            "gen": 0, "round": 1, "phase": phase, "promoted": True,
            "heldout_wr": baseline_wr, "anchor_wr": b_wr1, "unseen_wr": b_wr2,
            "heldout_fitness": round(baseline_fitness, 2),
            "app": base_m.get("app"), "apl": base_m.get("apl"),
            "holes": base_m.get("holes"), "t2_100": base_m.get("t2_100"),
            "b2b": base_m.get("b2b"), "sims_s": base_m.get("sims_s"),
        }]
        print(
            f"[Baseline {args.confirm_games}g] WR={baseline_wr*100:.1f}% (anchor={b_wr1*100:.1f}%, unseen={b_wr2*100:.1f}% | "
            f"{int(base_m.get('wins',0))}W-{int(base_m.get('losses',0))}L) Fit={baseline_fitness:.1f} "
            f"APP={base_m.get('app',0):.3f}/{base_m.get('opp_app',0):.3f} APL={base_m.get('apl',0):.2f} "
            f"Holes={base_m.get('holes',0):.2f} T2/100={base_m.get('t2_100',0):.2f} B2B={base_m.get('b2b',0):.1f}% sims/s={base_m.get('sims_s',0):.0f}",
            flush=True,
        )
        update_dashboard_files(
            run_dir, round_num, "STAGE2_BEAT_ZZZ", base_m, champ_metrics,
            champ_round, champ_wr, champ_fitness, baseline_wr, baseline_fitness, baseline_surv,
            promoted=True, reject_reason="", generation=0, phase=phase,
        )
        write_json_atomic(hist_file, history)
        write_json_atomic(state_file, {
            "cma": cma.to_dict(), "phase": phase, "round_num": round_num,
            "champ_vec": champ_vec.tolist(), "champ_metrics": champ_metrics,
            "champ_wr": champ_wr, "champ_fitness": champ_fitness, "champ_round": champ_round,
            "baseline_wr": baseline_wr, "baseline_fitness": baseline_fitness, "baseline_surv": baseline_surv,
            "active_nnue": str(active_nnue) if active_nnue else None,
            "nnue_ver": nnue_ver, "last_nnue_gen": last_nnue_gen,
        })

    def save_state() -> None:
        write_json_atomic(state_file, {
            "cma": cma.to_dict(), "phase": phase, "round_num": round_num,
            "champ_vec": champ_vec.tolist(), "champ_metrics": champ_metrics,
            "champ_wr": champ_wr, "champ_fitness": champ_fitness, "champ_round": champ_round,
            "baseline_wr": baseline_wr, "baseline_fitness": baseline_fitness, "baseline_surv": baseline_surv,
            "active_nnue": str(active_nnue) if active_nnue else None,
            "nnue_ver": nnue_ver, "last_nnue_gen": last_nnue_gen,
        })

    print(f"\n[Loop] Starting closed-loop evolution: deadline={args.hours:.2f}h | Phase-B switch @ {args.phase_a_hours:.2f}h | {args.pairs*2} cands/gen x {args.screen_games}g CRN -> {args.confirm_games}g Held-Out", flush=True)

    gens_since_promote = 0
    while time.time() < t_deadline:
        elapsed_h = (time.time() - t_global_start) / 3600.0
        rem_min = (t_deadline - time.time()) / 60.0

        # Check Phase A -> Phase B transition (time-based OR early graduation once pure PW-HBTS crushes ZZZ >= 55%!)
        if phase == "PHASE_A_PURE_HBTS" and (time.time() >= t_phase_b_start or (champ_wr >= 0.55 and cma.gen >= 6)):
            print(f"\n============================================================", flush=True)
            print(f"[Phase Transition] Entering PHASE_B_NNUE_COEVOLVE @ {elapsed_h:.2f}h (Pure PW-HBTS Champ WR={champ_wr*100:.1f}%)", flush=True)
            print(f"============================================================", flush=True)
            write_status(run_dir, round_num + 1, "phaseB_gen_train_nnue", "STAGE2_BEAT_ZZZ", cma.gen)
            nnue_ver += 1
            new_nn = train_phase_b_nnue(
                run_dir, champ_genome_path, pool_dir, nnue_ver,
                threads=args.threads, zzz_level=args.zzz_level, prev_pt=None,
                gen_games=32, gen_budget=900,
            )
            if new_nn is not None:
                phase = "PHASE_B_NNUE_COEVOLVE"
                active_nnue = new_nn
                # Anchor CMA-ES mean at the promoted pure PW-HBTS champion and unlock Phase-B NNUE fusion dims!
                cma.mean = champ_vec.copy()
                cma.set_active_idx(PHASE_B_IDX, new_sigma=0.22)
                save_state()
            else:
                print("[Phase B] NNUE build failed, continuing Phase A Pure PW-HBTS evolution.", flush=True)
                t_phase_b_start = time.time() + 1800.0

        # Periodic on-policy NNUE spiral refresh every K generations in Phase B!
        if (
            phase == "PHASE_B_NNUE_COEVOLVE"
            and cma.gen > 0
            and (cma.gen - last_nnue_gen) >= args.nnue_refresh_every
            and rem_min > 30.0
        ):
            write_status(run_dir, round_num + 1, f"phaseB_refresh_nnue_v{nnue_ver+1}", "STAGE2_BEAT_ZZZ", cma.gen)
            prev_pt = active_nnue.with_suffix(".pt") if active_nnue else None
            nnue_ver += 1
            new_nn = train_phase_b_nnue(
                run_dir, champ_genome_path, pool_dir, nnue_ver,
                threads=args.threads, zzz_level=args.zzz_level, prev_pt=prev_pt,
                gen_games=32, gen_budget=1000, num_new_shards=2,
                gen_nnue_path=champ_nnue_path if champ_nnue_path.exists() else active_nnue,
            )
            last_nnue_gen = cma.gen
            if new_nn is not None:
                active_nnue = new_nn
                save_state()

        gen_id = cma.gen + 1
        gen_seed = 20001 + gen_id * 10007
        cands = cma.ask_mirrored(rng, n_pairs=args.pairs)
        lam = len(cands)
        print(
            f"\n--- [Gen {gen_id} | {phase} | t={elapsed_h:.2f}h | rem={rem_min:.0f}m | sigma={cma.sigma:.3f} | ChampWR={champ_wr*100:.1f}%] ---",
            flush=True,
        )

        # Also evaluate current champion on the EXACT same CRN gen_seed (anchor comparison!)
        write_status(run_dir, round_num + 1, f"gen{gen_id}_anchor", "STAGE2_BEAT_ZZZ", gen_id)
        champ_crn_m = eval_candidate(
            champ_genome_path, args.screen_games, gen_seed,
            args.eval_ms, args.threads, args.zzz_level,
            nnue_path=champ_nnue_path if champ_nnue_path.exists() else None,
        )
        champ_crn_wr = float(champ_crn_m.get("wr", 0.0))
        champ_crn_fit = compute_fitness(champ_crn_m)
        print(
            f"  [Anchor Champ @ seed={gen_seed} {args.screen_games}g] WR={champ_crn_wr*100:.1f}% Fit={champ_crn_fit:.1f} "
            f"APP={champ_crn_m.get('app',0):.3f} APL={champ_crn_m.get('apl',0):.2f} Holes={champ_crn_m.get('holes',0):.2f} T2/100={champ_crn_m.get('t2_100',0):.2f}",
            flush=True,
        )

        fitnesses: list[float] = []
        wrs: list[float] = []
        metrics_list: list[dict[str, float]] = []
        cand_paths: list[Path] = []
        for idx, (vec, _z, sgn) in enumerate(cands):
            if time.time() >= t_deadline:
                break
            g_dict = vector_to_genome(vec)
            gp = cand_dir / f"gen{gen_id:03d}_c{idx:02d}.json"
            write_json_atomic(gp, g_dict)
            cand_paths.append(gp)
            write_status(
                run_dir, round_num + 1, f"gen{gen_id}_cand{idx+1}/{lam}",
                "STAGE2_BEAT_ZZZ", gen_id,
                {"cand_idx": idx + 1, "cand_total": lam, "champ_wr_pct": round(champ_wr * 100.0, 1)},
            )
            m = eval_candidate(
                gp, args.screen_games, gen_seed,
                args.eval_ms, args.threads, args.zzz_level,
                nnue_path=active_nnue if phase == "PHASE_B_NNUE_COEVOLVE" else None,
            )
            fit = compute_fitness(m)
            wr = float(m.get("wr", 0.0))
            fitnesses.append(fit)
            wrs.append(wr)
            metrics_list.append(m)
            tag = "+" if sgn > 0 else "-"
            star = " *" if fit > champ_crn_fit else ""
            print(
                f"  [G{gen_id} C{idx+1:02d}/{lam} ({tag}{idx//2+1})] WR={wr*100:5.1f}% Fit={fit:7.1f} "
                f"APP={m.get('app',0):.3f} APL={m.get('apl',0):.2f} Holes={m.get('holes',0):.2f} "
                f"T2={m.get('t2_100',0):.2f} B2B={m.get('b2b',0):.1f}% ({m.get('wall_s',0):.1f}s){star}",
                flush=True,
            )

        if len(fitnesses) < lam:
            print("[Loop] Reached time deadline mid-generation; stopping cleanly.", flush=True)
            break

        # Sep-CMA-ES update: move mean & covariance strictly toward WR-winning mutations!
        top_shifts = cma.tell(cands, fitnesses, wrs, mu=args.mu)
        best_i = int(np.argmax(fitnesses))
        best_fit = fitnesses[best_i]
        best_wr = wrs[best_i]
        best_vec = cands[best_i][0].copy()
        best_m = metrics_list[best_i]

        shift_str = ", ".join(f"{k}(dWR={w*100:+.1f}%, dm={dm:+.2f})" for k, w, dm in top_shifts[:5])
        print(f"  [Direction] Top WR-driving mutations: {shift_str}", flush=True)

        # Stage-2 Held-Out 40g Confirmation Ratchet:
        # Confirm best candidate if it beat Anchor on CRN seeds, AND every 2 gens also test the newly updated CMA-ES mean!
        verify_queue: list[tuple[str, np.ndarray]] = []
        if best_fit > champ_crn_fit or best_wr > champ_crn_wr:
            verify_queue.append((f"G{gen_id}_bestC{best_i+1}", best_vec))
        if gen_id % 2 == 0 or not verify_queue:
            verify_queue.append((f"G{gen_id}_mean", cma.mean.copy()))

        round_num += 1
        any_promoted = False
        best_confirm_m = best_m
        reject_reason = ""
        for label, v_vec in verify_queue:
            if time.time() >= t_deadline:
                break
            vp = cand_dir / f"confirm_{label}.json"
            write_json_atomic(vp, vector_to_genome(v_vec))
            unseen_seed = 600001 + round_num * 7919
            write_status(run_dir, round_num, f"confirm_{args.confirm_games}g_{label}", "STAGE2_BEAT_ZZZ", gen_id)
            cm, c_wr_anchor, c_wr_unseen = eval_dual_seed(
                vp, args.confirm_games, args.heldout_seed, unseen_seed,
                args.eval_ms, args.threads, args.zzz_level,
                nnue_path=active_nnue if phase == "PHASE_B_NNUE_COEVOLVE" else None,
                live_out=run_dir / "live.jsonl",
            )
            c_wr = float(cm.get("wr", 0.0))
            c_fit = compute_fitness(cm)
            best_confirm_m = cm
            # Strict Unbiased Dual-Seed WR Ratchet: NEVER allow WR regression or anchor-only fluke!
            unseen_ok = (c_wr_unseen >= max(0.25, champ_wr - 0.06))
            is_better = unseen_ok and (
                (c_wr > champ_wr + 1e-6)
                or (abs(c_wr - champ_wr) <= 1e-6 and c_fit > champ_fitness + 60.0)
            )
            if is_better:
                old_wr = champ_wr
                champ_vec = v_vec.copy()
                champ_metrics = dict(cm)
                champ_wr = c_wr
                champ_fitness = c_fit
                champ_round = round_num
                any_promoted = True
                gens_since_promote = 0
                write_json_atomic(champ_genome_path, vector_to_genome(champ_vec))
                write_json_atomic(hof_dir / f"gen{gen_id:03d}_wr{int(round(champ_wr*1000))}.json", vector_to_genome(champ_vec))
                if phase == "PHASE_B_NNUE_COEVOLVE" and active_nnue is not None and active_nnue.exists():
                    shutil.copyfile(active_nnue, champ_nnue_path)
                    if champ_wr >= 0.50:
                        shutil.copyfile(active_nnue, best_nnue_path)
                # Gently anchor CMA-ES mean 35% toward new confirmed champion to lock in gains
                cma.mean = 0.65 * cma.mean + 0.35 * champ_vec
                print(
                    f"  >>> [PROMOTED CHAMP! {label}] Dual-Seed {args.confirm_games}g WR: {old_wr*100:.1f}% -> {champ_wr*100:.1f}% "
                    f"(anchor={c_wr_anchor*100:.1f}%, unseen={c_wr_unseen*100:.1f}% | {int(cm.get('wins',0))}W-{int(cm.get('losses',0))}L) "
                    f"Fit={champ_fitness:.1f} APP={cm.get('app',0):.3f}/{cm.get('opp_app',0):.3f} APL={cm.get('apl',0):.2f} "
                    f"Holes={cm.get('holes',0):.2f} T2/100={cm.get('t2_100',0):.2f} B2B={cm.get('b2b',0):.1f}% <<<",
                    flush=True,
                )
            else:
                reject_reason = (
                    f"unseen_low({c_wr_unseen*100:.1f}%)" if not unseen_ok
                    else f"dual_wr({c_wr*100:.1f}%<={champ_wr*100:.1f}%)"
                )
                print(
                    f"  [Dual-Seed {args.confirm_games}g {label}] WR={c_wr*100:.1f}% (anchor={c_wr_anchor*100:.1f}%, unseen={c_wr_unseen*100:.1f}%) "
                    f"Fit={c_fit:.1f} (Champ={champ_wr*100:.1f}% / {champ_fitness:.1f}) -> KEPT CHAMP",
                    flush=True,
                )

        if not any_promoted:
            gens_since_promote += 1
            # Anti-stagnation escape: if 4 consecutive generations don't beat held-out champ, re-center on champ & widen sigma!
            if gens_since_promote >= 4:
                print(f"  [Escape] {gens_since_promote} gens without held-out promotion -> re-centering on Champ & boosting sigma -> 0.28", flush=True)
                cma.mean = champ_vec.copy()
                cma.sigma = max(cma.sigma, 0.28)
                cma.C_diag = np.clip(cma.C_diag * 1.15, 0.25, 2.0)
                gens_since_promote = 0

        history.append({
            "gen": gen_id,
            "round": round_num,
            "phase": phase,
            "elapsed_h": round(elapsed_h, 3),
            "sigma": round(cma.sigma, 4),
            "crn_anchor_wr": champ_crn_wr,
            "crn_best_wr": best_wr,
            "crn_mean_wr": round(float(np.mean(wrs)), 4),
            "promoted": any_promoted,
            "champ_wr": champ_wr,
            "champ_fitness": round(champ_fitness, 2),
            "top_shifts": [{"param": k, "wr_dir": round(w, 4), "dm": round(dm, 4)} for k, w, dm in top_shifts[:6]],
        })
        write_json_atomic(hist_file, history)
        update_dashboard_files(
            run_dir, round_num, "STAGE2_BEAT_ZZZ", best_confirm_m, champ_metrics,
            champ_round, champ_wr, champ_fitness, baseline_wr, baseline_fitness, baseline_surv,
            promoted=any_promoted, reject_reason="" if any_promoted else reject_reason,
            generation=gen_id, phase=phase, top_shifts=top_shifts,
        )
        save_state()

    print(
        f"\n=== [4H Evolution Complete] Final Held-Out {args.confirm_games}g Champ WR = {champ_wr*100:.1f}% "
        f"(Baseline {baseline_wr*100:.1f}% -> +{(champ_wr-baseline_wr)*100:.1f}%) | Genome -> {champ_genome_path} ===",
        flush=True,
    )
    write_status(run_dir, round_num, "completed", "STAGE2_BEAT_ZZZ", cma.gen, {"champ_wr_pct": round(champ_wr * 100.0, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
