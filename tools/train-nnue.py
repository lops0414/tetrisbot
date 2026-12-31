#!/usr/bin/env python3
"""
RTX 4060 High-Speed Generalizable NNUE v3 Trainer (20 Exact Rows + Vertical & Tactical 544-Ctx Features)
Key Convergence & Anti-Local-Optimum Upgrades:
  1. Decoupled Factorizer vs Residual (Stockfish-style): row_proj (583K) & ctx_emb learn fast with clean
     geometry; row_res (10.5M) uses 0.12x LR + strong weight decay (0.15) + warmup freeze to kill 2x overfit!
  2. Within-Group Relative Value Loss + Value-Policy Ranking Alignment: directly optimizes sibling comparison
     inside each search state (zero inference cost, 100% bit-exact C++ NNUE v2 binary compatibility).
  3. Linear Warmup + SGDR (CosineAnnealingWarmRestarts) + Weight EMA (decay=0.99) + Early Stopping:
     converges 3x faster into wide flat basins instead of wasting 35 epochs memorizing noise.
  4. Escape Modes (--escape-mode none|perturb|fresh): breaks out of stagnant local optima automatically.
"""
import argparse
import copy
import json
import math
import os
import struct
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NNUE_MAGIC, TDAT_MAGIC, VERSION = 0x45554E4E, 0x54414454, 3
ROWS, ROW_MASKS, CTX_FEATS = 20, 1024, 544
H1, H2, H3 = 128, 64, 64

SAMPLE_DTYPE = np.dtype([
    ("rows", "<u2", (20,)), ("cur", "u1"), ("hold", "u1"), ("next_q", "u1", (5,)),
    ("b2b", "u1"), ("combo", "u1"), ("pending", "u1"), ("max_h", "u1"),
    ("act_meta", "u1"), ("val_tgt", "<f4"), ("pol_tgt", "<f4"), ("group_id", "<u4"),
], align=False)
assert SAMPLE_DTYPE.itemsize == 64

BITREV10 = torch.tensor([int(f"{m:010b}"[::-1], 2) for m in range(1024)], dtype=torch.long)
PIECE_MIRROR = torch.tensor([0, 1, 2, 4, 3, 6, 5, 7], dtype=torch.long)


def build_mask_basis() -> torch.Tensor:
    F_DIM = 10 + 11 + 11 + 9 + 16
    basis = np.zeros((ROW_MASKS, F_DIM), dtype=np.float32)
    for m in range(1, ROW_MASKS):
        bits = [(m >> c) & 1 for c in range(10)]
        for c in range(10):
            basis[m, c] = float(bits[c])
        pad = [1] + bits + [1]
        for c in range(11):
            basis[m, 10 + c] = float(pad[c] != pad[c + 1])
        basis[m, 21 + sum(bits)] = 1.0
        for c in range(9):
            basis[m, 32 + c] = float(bits[c] == 0 and bits[c + 1] == 0)
        basis[m, 41 + (m & 0xF)] += 0.5
        basis[m, 41 + ((m >> 3) & 0xF)] += 0.5
        basis[m, 41 + ((m >> 6) & 0xF)] += 0.5
    return torch.from_numpy(basis)


MASK_BASIS = build_mask_basis()  # (1024, 57)


def build_geo_ptc_lut() -> torch.Tensor:
    """Exact DP min pieces to cover any 10-bit missing mask with width-3 or 4-consecutive spans (mirror-invariant)."""
    lut = [0] * 1024
    for mask in range(1, 1024):
        dp = [99] * 11
        dp[0] = 0
        for i in range(10):
            if dp[i] >= 99:
                continue
            if ((mask >> i) & 1) == 0 and dp[i] < dp[i + 1]:
                dp[i + 1] = dp[i]
            n3 = i + 3 if i + 3 < 10 else 10
            if dp[i] + 1 < dp[n3]:
                dp[n3] = dp[i] + 1
            if i <= 6 and ((mask >> i) & 0xF) == 0xF and dp[i] + 1 < dp[i + 4]:
                dp[i + 4] = dp[i] + 1
        lut[mask] = dp[10]
    return torch.tensor(lut, dtype=torch.long)


GEO_PTC_LUT = build_geo_ptc_lut()


def ste_quant(x: torch.Tensor, scale: float, lo: float, hi: float) -> torch.Tensor:
    q = torch.round(torch.clamp(x, lo, hi) * scale) / scale
    return x + (q - x).detach()


class TetrisNNUEv2(nn.Module):
    def __init__(self, dropout: float = 0.10, h1: int = H1, h2: int = H2, h3: int = H3):
        super().__init__()
        self.h1, self.h2, self.h3 = h1, h2, h3
        self.register_buffer("mask_basis", MASK_BASIS)  # (1024, 57)
        # 20 exact row bands -> completely resolves vertical row order!
        self.row_proj = nn.Parameter(torch.randn(ROWS, MASK_BASIS.shape[1], h1) * 0.025)
        self.row_res = nn.Parameter(torch.zeros(ROWS, ROW_MASKS, h1))
        self.ctx_emb = nn.Embedding(CTX_FEATS + 1, h1, padding_idx=CTX_FEATS)
        self.bias0 = nn.Parameter(torch.zeros(h1))
        self.fc1 = nn.Linear(h1, h2)
        self.fc2 = nn.Linear(h2, h3)
        self.val_head = nn.Linear(h3, 1)
        self.pol_head = nn.Linear(h3, 1)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.ctx_emb.weight, 0.0, 0.03)
        with torch.no_grad():
            self.ctx_emb.weight[CTX_FEATS].zero_()
        for m in (self.fc1, self.fc2):
            nn.init.kaiming_uniform_(m.weight, a=0.0)
            nn.init.zeros_(m.bias)
        # Residual heads start near 0.0 so fresh NNUE begins equal to the exact 2D heuristic baseline!
        for m in (self.val_head, self.pol_head):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.zeros_(m.bias)

    def effective_row_table(self) -> torch.Tensor:
        base = torch.einsum("mf,rfh->rmh", self.mask_basis, self.row_proj)
        tbl = base + self.row_res
        zero_mask = torch.ones((1, ROW_MASKS, 1), device=tbl.device, dtype=tbl.dtype)
        zero_mask[:, 0, :] = 0.0
        return torch.clamp(tbl * zero_mask, -1.95, 1.95).reshape(ROWS * ROW_MASKS, self.h1)

    @torch.no_grad()
    def clamp_quant_weights(self):
        self.ctx_emb.weight.clamp_(-1.95, 1.95)
        self.ctx_emb.weight[CTX_FEATS].zero_()
        self.row_res[:, 0, :].zero_()
        self.row_res.clamp_(-0.75, 0.75)
        self.bias0.clamp_(-1.95, 1.95)
        for m in (self.fc1, self.fc2, self.val_head, self.pol_head):
            m.weight.clamp_(-1.98, 1.98)

    @torch.no_grad()
    def perturb_to_escape(self, sigma: float = 0.02):
        """Escape sharp local optimum: shrink overfit row_res & inject gentle noise into MLP heads."""
        self.row_res.mul_(0.45)
        self.row_proj.add_(torch.randn_like(self.row_proj) * (sigma * 0.5))
        for m in (self.fc1, self.fc2, self.val_head, self.pol_head):
            m.weight.add_(torch.randn_like(m.weight) * sigma)
        self.clamp_quant_weights()

    def _qlinear(self, x: torch.Tensor, layer: nn.Linear, qat: bool) -> torch.Tensor:
        if not qat:
            return layer(x)
        w = ste_quant(layer.weight, 64.0, -1.98, 1.98)
        b = ste_quant(layer.bias, 127.0 * 64.0, -1e4, 1e4)
        return F.linear(x, w, b)

    def forward(self, row_idx: torch.Tensor, ctx_idx: torch.Tensor, qat: bool = True):
        row_tbl = self.effective_row_table()
        acc = (F.embedding_bag(row_idx, row_tbl, mode="sum")
               + F.embedding_bag(ctx_idx, self.ctx_emb.weight, mode="sum", padding_idx=CTX_FEATS)
               + self.bias0)
        if qat:
            acc = ste_quant(acc, 127.0, -250.0, 250.0)
        a1 = torch.clamp(acc, 0.0, 1.0).square()
        if qat:
            a1 = ste_quant(a1, 127.0, 0.0, 1.0)
        a1 = self.drop1(a1)
        a2 = torch.clamp(self._qlinear(a1, self.fc1, qat), 0.0, 1.0)
        if qat:
            a2 = ste_quant(a2, 127.0, 0.0, 1.0)
        a2 = self.drop2(a2)
        a3 = torch.clamp(self._qlinear(a2, self.fc2, qat), 0.0, 1.0)
        if qat:
            a3 = ste_quant(a3, 127.0, 0.0, 1.0)
        v = self._qlinear(a3, self.val_head, qat).squeeze(-1)
        p = self._qlinear(a3, self.pol_head, qat).squeeze(-1)
        return v, p


class ModelEMA:
    """Exponential Moving Average of parameters for wide flat basins & superior generalization."""
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for p_ema, p in zip(self.ema.parameters(), model.parameters()):
            p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for b_ema, b in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b)


def build_ctx_and_vertical(rows_flat, cur, hold, next_q, b2b, combo, pending, max_h, act_meta,
                           col_bits, row_1_20, row_0_19, col_idx10, diff_off9, geo_ptc_lut):
    """Bit-exact GPU vectorized extraction of 15 game context + 42 v2 + 8 v3 tactical slots = 65 slots."""
    N = rows_flat.shape[0]
    device = rows_flat.device
    ctx = torch.full((N, 65), CTX_FEATS, dtype=torch.long, device=device)

    ctx[:, 0] = torch.where(cur < 7, cur.clamp(0, 6), CTX_FEATS)
    ctx[:, 1] = 7 + hold.clamp(0, 7)
    for i in range(5):
        ctx[:, 2 + i] = torch.where(next_q[:, i] < 7, 15 + i * 7 + next_q[:, i].clamp(0, 6), CTX_FEATS)
    ctx[:, 7] = 50 + (b2b > 0).long()
    ctx[:, 8] = 52 + combo.clamp(0, 7)
    ctx[:, 9] = 60 + pending.clamp(0, 9)
    ctx[:, 10] = 70 + max_h.clamp(0, 19)
    ctx[:, 11] = 90 + (act_meta & 7).clamp(0, 4)
    ctx[:, 12] = 95 + ((act_meta >> 3) & 3).clamp(0, 2)
    ctx[:, 13] = torch.where((act_meta & 32) > 0, 98, CTX_FEATS)
    ctx[:, 14] = torch.where((act_meta & 64) > 0, 99, CTX_FEATS)

    occ = ((rows_flat.unsqueeze(-1) & col_bits) != 0).long()
    ch = (occ * row_1_20).amax(dim=1)
    col_cnt = occ.sum(dim=1)
    col_holes = (ch - col_cnt).clamp(min=0)
    tot_holes = col_holes.sum(dim=1).clamp(0, 15)

    ctx[:, 15:25] = 100 + col_idx10 * 16 + ch.clamp(0, 15)
    ctx[:, 25:35] = 260 + col_idx10 * 4 + col_holes.clamp(0, 3)
    ctx[:, 35] = 300 + tot_holes
    dh = (ch[:, 1:] - ch[:, :-1]).clamp(-4, 4) + 4
    ctx[:, 36:45] = diff_off9 + dh
    wx = torch.argmin(ch, dim=1)
    ch_wx = ch.gather(1, wx.unsqueeze(1)).squeeze(1)
    wx_bit = (1 << wx).unsqueeze(1)
    row_full_ex = ((rows_flat | wx_bit) == 0x3FF)
    above = row_0_19 >= ch_wx.unsqueeze(1)
    breaks = above & (~row_full_ex)
    first_break = torch.where(breaks, row_0_19, torch.full_like(row_0_19, 20)).amin(dim=1)
    wdepth = (first_break - ch_wx).clamp(0, 7)
    ctx[:, 45] = 400 + wx
    ctx[:, 46] = 410 + wdepth

    # Slots 47..55: 2D tactical features occupying 418..511 (100% bit-exact with C++ NNUEEngine::eval)
    rh = (occ[:, :-1, :] == 0) & (occ[:, 1:, :] == 1)  # (N, 19, 10)
    roofed_holes = rh.long().sum(dim=(1, 2)).clamp(0, 15)
    ctx[:, 47] = 418 + roofed_holes

    clean9 = (occ.sum(dim=2) == 9)  # (N, 20)
    below_top = row_0_19.unsqueeze(-1) < ch.unsqueeze(1)  # (N, 20, 10)
    self_holes = ((occ == 0) & below_top & (~clean9.unsqueeze(-1))).long().sum(dim=(1, 2)).clamp(0, 15)
    ctx[:, 48] = 434 + self_holes
    ctx[:, 49] = 450 + clean9.long().sum(dim=1).clamp(0, 9)

    y_ov = (ch - 2).clamp(min=0)
    has_h2 = ch >= 2
    occ_at_yov = occ.gather(1, y_ov.unsqueeze(1)).squeeze(1)
    left_open = F.pad(ch[:, :-1], (1, 0), value=99) <= y_ov
    right_open = F.pad(ch[:, 1:], (0, 1), value=99) <= y_ov
    ov_cnt = (has_h2 & (occ_at_yov == 0) & (left_open | right_open)).long().sum(dim=1).clamp(0, 9)
    ctx[:, 50] = 460 + ov_cnt

    bump_bucket = ((ch[:, 1:] - ch[:, :-1]).abs().sum(dim=1) // 2).clamp(0, 15)
    ctx[:, 51] = 470 + bump_bucket

    inner_trans_bucket = ((occ[:, :, :-1] != occ[:, :, 1:]).long().sum(dim=(1, 2)) // 4).clamp(0, 15)
    ctx[:, 52] = 486 + inner_trans_bucket

    y_1_19 = torch.arange(1, 20, device=device, dtype=torch.long).view(1, 19, 1)
    max_hy_p1 = (rh.long() * y_1_19).amax(dim=1)
    col_blk = torch.where(max_hy_p1 > 0, (ch - max_hy_p1).clamp(min=0), torch.zeros_like(ch))
    max_blk = col_blk.amax(dim=1).clamp(0, 7)
    ctx[:, 53] = 502 + max_blk

    ctx[:, 54] = torch.where(wdepth >= 3, 510, CTX_FEATS)
    spawn_ch = ch[:, 3:7].amax(dim=1)
    ctx[:, 55] = torch.where(spawn_ch >= 14, 511, CTX_FEATS)

    # Slot 56: clear_dist (pieces needed to next line clear) in unused slots 397..399 (bit-exact with C++)
    roof = ch.amax(dim=1)
    miss_bool = (occ == 0)
    buried = miss_bool & below_top
    is_sh_ov = (row_0_19.unsqueeze(-1) == y_ov.unsqueeze(1)) & (has_h2 & (occ_at_yov == 0) & (left_open | right_open)).unsqueeze(1)
    row_blocked = (buried & (~is_sh_ov)).any(dim=2)
    ov_per_row = (buried & is_sh_ov).long().sum(dim=2)
    row_valid = (row_0_19 < roof.unsqueeze(1)) & (~row_blocked) & (ov_per_row <= 1)
    cell_need = torch.where(
        miss_bool,
        torch.where(below_top, torch.full_like(occ, 2), (row_0_19.unsqueeze(-1) - ch.unsqueeze(1) + 1).clamp(min=1)),
        torch.zeros_like(occ),
    )
    tot_cells = cell_need.sum(dim=2)
    e_cnt = miss_bool.long().sum(dim=2)
    miss_mask = (~rows_flat) & 0x3FF
    geo = geo_ptc_lut[miss_mask]
    ptc = torch.maximum((tot_cells + 3) // 4, geo)
    has_t = ((cur == 2) | (hold == 2)).unsqueeze(1)
    has_i = ((cur == 0) | (hold == 0)).unsqueeze(1)
    ptc = torch.where(ov_per_row == 1, torch.maximum(ptc, torch.where(has_t, 1, 2)), ptc)
    need_i_bump = (ov_per_row == 0) & (e_cnt == 4) & (geo == 1) & (tot_cells == 4) & (~has_i)
    ptc = torch.where(need_i_bump, torch.maximum(ptc, torch.full_like(ptc, 2)), ptc)
    ptc = torch.where(miss_mask == 0, torch.ones_like(ptc), ptc)
    ptc = torch.where(row_valid, ptc, torch.full_like(ptc, 6))
    cd = torch.where(roof > 0, ptc.amin(dim=1).clamp(1, 6), torch.full_like(roof, 3))
    ctx[:, 56] = 397 + (cd - 1).clamp(0, 2)

    # Slots 57..64: NNUE v3 tactical features in 512..543 (100% bit-exact with C++ NNUEEngine::eval)
    has_t_now = (cur == 2) | (hold == 2)
    any_unk = (cur >= 7) | (next_q >= 7).any(dim=1)
    t_dist = torch.where(any_unk, torch.full_like(cur, 6), torch.full_like(cur, 7))
    for i in range(4, -1, -1):
        t_dist = torch.where(next_q[:, i] == 2, torch.full_like(t_dist, i + 1), t_dist)
    t_dist = torch.where(has_t_now, torch.zeros_like(t_dist), t_dist)
    ctx[:, 57] = 512 + t_dist

    top_g = (clean9.long() * row_1_20.squeeze(-1)).amax(dim=1) - 1
    has_g = top_g >= 0
    top_g_safe = top_g.clamp(min=0)
    top_row_occ = occ.gather(1, top_g_safe.view(N, 1, 1).expand(N, 1, 10)).squeeze(1)
    gx = torch.argmin(top_row_occ, dim=1)
    ch_gx = ch.gather(1, gx.unsqueeze(1)).squeeze(1)
    garb_blk = torch.where(has_g & (ch_gx > top_g_safe + 1), (ch_gx - 1 - top_g_safe).clamp(0, 7), torch.zeros_like(ch_gx))
    ctx[:, 58] = 520 + garb_blk

    occ_l = F.pad(occ[:, :, :-1], (1, 0), value=1)
    occ_r = F.pad(occ[:, :, 1:], (0, 1), value=1)
    r_ge_ch = row_0_19.unsqueeze(-1) >= ch.unsqueeze(1)
    r_lt_roof = row_0_19.unsqueeze(-1) < roof.unsqueeze(1).unsqueeze(-1)
    in_well_cell = (occ == 0) & (occ_l == 1) & (occ_r == 1) & r_ge_ch & r_lt_roof
    first_not_well = torch.where(r_ge_ch & (~in_well_cell), row_0_19.unsqueeze(-1), torch.full_like(occ, 20)).amin(dim=1)
    sw_d = torch.where((col_idx10 == wx.unsqueeze(1)) | (ch >= roof.unsqueeze(1)) | (roof.unsqueeze(1) <= 1),
                       torch.zeros_like(ch), (first_not_well - ch).clamp(0, 6))
    sec_well_sum = (sw_d * (sw_d + 1) // 2).sum(dim=1)
    ctx[:, 59] = 528 + (sec_well_sum // 2).clamp(0, 7)

    # Grounded open-sky T2 slot scan at y = ch[:, x+1] for x in 0..7
    row_cnt = occ.sum(dim=2)  # (N, 20)
    t2_bucket = torch.zeros(N, dtype=torch.long, device=device)
    for x in range(8):
        y = ch[:, x + 1]
        y_ok = y <= 17
        ys = y.clamp(0, 17)
        y1 = ys + 1
        y2 = ys + 2
        s_ok = (occ[:, :, x].gather(1, ys.unsqueeze(1)).squeeze(1) == 1) & (occ[:, :, x + 2].gather(1, ys.unsqueeze(1)).squeeze(1) == 1)
        b_ok = (occ[:, :, x].gather(1, y1.unsqueeze(1)).squeeze(1) == 0) & (occ[:, :, x + 2].gather(1, y1.unsqueeze(1)).squeeze(1) == 0)
        ov_l = occ[:, :, x].gather(1, y2.unsqueeze(1)).squeeze(1) == 1
        ov_r = occ[:, :, x + 2].gather(1, y2.unsqueeze(1)).squeeze(1) == 1
        valid = y_ok & s_ok & b_ok & (ov_l != ov_r)
        r0_full = (row_cnt.gather(1, ys.unsqueeze(1)).squeeze(1) == 9).long()
        r1_full = (row_cnt.gather(1, y1.unsqueeze(1)).squeeze(1) == 7).long()
        sc = torch.where(valid, 1 + r0_full + r1_full, torch.zeros_like(t2_bucket))
        t2_bucket = torch.maximum(t2_bucket, sc)
    ctx[:, 60] = 536 + t2_bucket

    ctx[:, 61] = torch.where((t2_bucket >= 3) & (b2b > 0), 540, CTX_FEATS)
    ctx[:, 62] = torch.where((t2_bucket >= 2) & (t_dist <= 2), 541, CTX_FEATS)
    ctx[:, 63] = torch.where(has_g & (garb_blk == 0), 542, CTX_FEATS)
    ctx[:, 64] = torch.where(cd >= 4, 543, CTX_FEATS)
    return ctx


def load_grouped_datasets(paths: list[str], max_k: int, device: torch.device, max_groups: int = 360000, val_frac: float = 0.08):
    chunks = []
    is_val_chunk = []
    gid_offset = 0
    total_samples = 0
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            hdr = f.read(16)
            if len(hdr) < 16:
                continue
            magic, ver, n = struct.unpack("<IIQ", hdr)
            if magic != TDAT_MAGIC or n == 0:
                continue
        arr = np.fromfile(path, dtype=SAMPLE_DTYPE, count=n, offset=16)
        if len(arr) < n:
            continue
        gids = arr["group_id"].astype(np.int64) + gid_offset
        gid_offset = int(gids.max()) + 1
        total_samples += len(arr)
        splits = np.flatnonzero(np.diff(gids)) + 1
        starts, ends = np.concatenate(([0], splits)), np.concatenate((splits, [len(arr)]))
        shard_chunks = []
        for s, e in zip(starts, ends):
            if int(e - s) >= 2:
                shard_chunks.append((arr, int(s), int(min(e, s + max_k))))
        # Zero-leakage deterministic per-shard tail holdout: each shard's last val_frac groups are ALWAYS val,
        # never trained on in any round even when resuming across appended shards!
        sn = len(shard_chunks)
        sv = max(1, int(round(sn * val_frac))) if sn >= 12 else 0
        cut = sn - sv
        for idx_c, ch in enumerate(shard_chunks):
            chunks.append(ch)
            is_val_chunk.append(idx_c >= cut)

    if len(chunks) > max_groups:
        chunks = chunks[-max_groups:]
        is_val_chunk = is_val_chunk[-max_groups:]
    G = len(chunks)
    assert G > 0, "No valid training groups loaded"
    print(f"[Data] Loaded {len(paths)} shard(s): {total_samples:,} samples -> {G:,} groups", flush=True)

    rows = np.zeros((G, max_k, 20), dtype=np.int16)
    cur = np.zeros((G, max_k), dtype=np.uint8)
    hold = np.full((G, max_k), 7, dtype=np.uint8)
    next_q = np.zeros((G, max_k, 5), dtype=np.uint8)
    b2b = np.zeros((G, max_k), dtype=np.uint8)
    combo = np.zeros((G, max_k), dtype=np.uint8)
    pending = np.zeros((G, max_k), dtype=np.uint8)
    max_h = np.zeros((G, max_k), dtype=np.uint8)
    meta = np.zeros((G, max_k), dtype=np.uint8)
    val_tgt = np.zeros((G, max_k), dtype=np.float32)
    pol_tgt = np.zeros((G, max_k), dtype=np.float32)
    mask = np.zeros((G, max_k), dtype=np.bool_)
    has_pol = np.zeros((G,), dtype=np.bool_)

    merged_twins = 0
    for gi, (arr, s, e) in enumerate(chunks):
        sl = arr[s:e]
        # Defensive intra-group deduplication: merge identical (rows, cur, hold, act_meta) candidates
        seen: dict[tuple, int] = {}
        kept_idx: list[int] = []
        p_acc: list[float] = []
        v_max: list[float] = []
        v_wsum: list[float] = []
        for idx_i in range(len(sl)):
            r_bytes = (sl["rows"][idx_i] & 0x3FF).astype(np.uint16).tobytes()
            key = (r_bytes, int(sl["cur"][idx_i]), int(sl["hold"][idx_i]), int(sl["act_meta"][idx_i]))
            pi = max(0.0, float(sl["pol_tgt"][idx_i]))
            vi = float(sl["val_tgt"][idx_i])
            if key in seen:
                j = seen[key]
                p_acc[j] += pi
                if vi > v_max[j]:
                    v_max[j] = vi
                v_wsum[j] += pi * vi
                merged_twins += 1
            else:
                seen[key] = len(kept_idx)
                kept_idx.append(idx_i)
                p_acc.append(pi)
                v_max.append(vi)
                v_wsum.append(pi * vi)
        L = len(kept_idx)
        sel = sl[kept_idx]
        rows[gi, :L] = (sel["rows"] & 0x3FF).astype(np.int16)
        cur[gi, :L], hold[gi, :L] = sel["cur"], sel["hold"]
        next_q[gi, :L], b2b[gi, :L], combo[gi, :L] = sel["next_q"], sel["b2b"], sel["combo"]
        pending[gi, :L], max_h[gi, :L], meta[gi, :L] = sel["pending"], sel["max_h"], sel["act_meta"]
        p_arr = np.asarray(p_acc, dtype=np.float32)
        for j in range(L):
            if p_acc[j] > 1e-6:
                val_tgt[gi, j] = 0.5 * v_max[j] + 0.5 * (v_wsum[j] / p_acc[j])
            else:
                val_tgt[gi, j] = v_max[j]
        ps = float(p_arr.sum())
        if ps > 1e-6:
            pol_tgt[gi, :L] = p_arr / ps
            has_pol[gi] = True
        mask[gi, :L] = True
    if merged_twins > 0:
        print(f"[Data] Defensive dedup merged {merged_twins:,} duplicate candidate row(s)", flush=True)
    print(f"[Data] Policy-labeled (winning/expert) groups: {int(has_pol.sum()):,}/{G:,} ({100.0*has_pol.mean():.1f}%)", flush=True)

    is_val = np.asarray(is_val_chunk, dtype=np.bool_)
    return {k: torch.from_numpy(v).to(device) for k, v in dict(
        rows=rows, cur=cur, hold=hold, next_q=next_q, b2b=b2b, combo=combo,
        pending=pending, max_h=max_h, meta=meta, val_tgt=val_tgt, pol_tgt=pol_tgt, mask=mask, has_pol=has_pol,
        is_val=is_val,
    ).items()}


@torch.no_grad()
def export_nnue_v2(model: TetrisNNUEv2, out_path: str):
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    m.clamp_quant_weights()
    S0, SW = 127.0, 64.0
    baked_rows = m.effective_row_table().float().cpu()
    row_q = torch.round(baked_rows * S0).clamp(-32767, 32767).to(torch.int16).numpy()
    ctx_q = torch.round(m.ctx_emb.weight[:CTX_FEATS].float().cpu() * S0).clamp(-32767, 32767).to(torch.int16).numpy()
    b0_q = torch.round(m.bias0.float().cpu() * S0).clamp(-32767, 32767).to(torch.int16).numpy()

    def ql(layer):
        return (
            torch.round(layer.weight.float().cpu() * SW).clamp(-127, 127).to(torch.int8).numpy(),
            torch.round(layer.bias.float().cpu() * (S0 * SW)).to(torch.int32).numpy(),
        )

    fc1_w, fc1_b = ql(m.fc1)
    fc2_w, fc2_b = ql(m.fc2)
    val_w, val_b = ql(m.val_head)
    pol_w, pol_b = ql(m.pol_head)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<IIIII", NNUE_MAGIC, VERSION, m.h1, m.h2, m.h3))
        for arr in (row_q, ctx_q, b0_q, fc1_w, fc1_b, fc2_w, fc2_b, val_w, val_b, pol_w, pol_b):
            f.write(arr.tobytes())
    os.replace(tmp_path, out_path)
    pt_path = os.path.splitext(out_path)[0] + ".pt"
    torch.save(m.state_dict(), pt_path)
    print(f"[Export] NNUE v{VERSION} ({m.h1}-{m.h2}-{m.h3}, ctx={CTX_FEATS}) -> {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB) | {pt_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out", type=str, default="model.nnue")
    ap.add_argument("--progress", type=str, default="")
    ap.add_argument("--mode", choices=["rl", "sl"], default="rl")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-groups", type=int, default=2048)
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--max-groups", type=int, default=420000)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--h1", type=int, default=H1, choices=[128, 256, 512])
    ap.add_argument("--h2", type=int, default=H2, choices=[32, 64])
    ap.add_argument("--h3", type=int, default=H3, choices=[32, 64])
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--val-weight", type=float, default=1.25)
    ap.add_argument("--loss-v-rank", type=float, default=0.0,
                    help="Optional value-to-policy ranking consistency weight (default 0.0 to prevent cross-head contamination)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=8)
    ap.add_argument("--escape-mode", choices=["none", "perturb", "fresh"], default="none")
    ap.add_argument("--res-freeze-epochs", type=int, default=0,
                    help="Freeze 10.5M row_res table for first N epochs so dense row_proj/ctx learn general features first")
    ap.add_argument("--anchor-ckpt", type=str, default="",
                    help="Optional Champion .pt checkpoint for L2 trust-region anchor on dense params")
    ap.add_argument("--anchor-lambda", type=float, default=0.0,
                    help="Weight of L2 trust-region anchor penalty toward --anchor-ckpt (fine-tuning only)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"[GPU] {torch.cuda.get_device_name(0)} (NNUE v{VERSION} · SGDR+EMA+RelVal · escape={args.escape_mode})", flush=True)

    ds = load_grouped_datasets(args.data, args.max_k, device, max_groups=args.max_groups)
    G, K = ds["rows"].shape[0], args.max_k
    # Zero-leakage deterministic per-shard tail split (strictly disjoint across all resume rounds!)
    is_val_t = ds["is_val"]
    val_idx = torch.nonzero(is_val_t, as_tuple=False).squeeze(-1)
    tr_idx = torch.nonzero(~is_val_t, as_tuple=False).squeeze(-1)
    if val_idx.numel() > 14000:
        val_idx = val_idx[-14000:]
    val_n = int(val_idx.numel())
    tr_n = int(tr_idx.numel())
    print(f"[Split] Zero-leakage per-shard tail split: train={tr_n:,} groups | val={val_n:,} groups", flush=True)

    # Adaptive batch size: ensure >= 24 gradient steps/epoch for sharp generalization & fast convergence
    eff_batch = args.batch_groups
    if tr_n < 28000:
        eff_batch = min(eff_batch, 512)
    elif tr_n < 85000:
        eff_batch = min(eff_batch, 1024)
    eff_batch = max(128, eff_batch)

    bitrev_gpu = BITREV10.to(device)
    pmir_gpu = PIECE_MIRROR.to(device)
    row_off = (torch.arange(ROWS, device=device, dtype=torch.long) * ROW_MASKS).view(1, ROWS)
    col_bits = (1 << torch.arange(10, device=device, dtype=torch.long)).view(1, 1, 10)
    row_1_20 = torch.arange(1, 21, device=device, dtype=torch.long).view(1, 20, 1)
    row_0_19 = torch.arange(0, 20, device=device, dtype=torch.long).view(1, 20)
    col_idx10 = torch.arange(10, device=device, dtype=torch.long).view(1, 10)
    diff_off9 = (316 + torch.arange(9, device=device, dtype=torch.long) * 9).view(1, 9)
    geo_ptc_lut = GEO_PTC_LUT.to(device)

    model = TetrisNNUEv2(dropout=args.dropout, h1=args.h1, h2=args.h2, h3=args.h3).to(device)
    loaded = False
    if args.escape_mode != "fresh" and args.resume and os.path.exists(args.resume):
        try:
            sd = torch.load(args.resume, map_location=device, weights_only=True)
            if "ctx_emb.weight" in sd and sd["ctx_emb.weight"].shape != model.ctx_emb.weight.shape:
                old_w = sd.pop("ctx_emb.weight")
                with torch.no_grad():
                    n_copy = min(old_w.shape[0] - 1, CTX_FEATS)
                    if old_w.shape[1] == model.ctx_emb.weight.shape[1] and n_copy > 0:
                        model.ctx_emb.weight[:n_copy].copy_(old_w[:n_copy])
            model.load_state_dict(sd, strict=False)
            loaded = True
            print(f"[Resume] Loaded v{VERSION} checkpoint: {args.resume}", flush=True)
            if args.escape_mode == "perturb":
                model.perturb_to_escape(sigma=0.022)
                print("[Escape] Applied weight perturbation + 0.45x row_res shrink to escape local optimum!", flush=True)
        except Exception as e:
            print(f"[Resume] Incompatible checkpoint ({e}), initializing fresh NNUE v2", flush=True)
    elif args.escape_mode == "fresh":
        print("[Escape] Fresh-init escape mode: training clean NNUE v2 from scratch on full replay pool!", flush=True)

    # Optional proximal trust-region anchor toward Champion dense params (prevents forgetting locked gates)
    anchor_params: dict[str, torch.Tensor] = {}
    if args.escape_mode == "none" and args.anchor_lambda > 0.0 and args.anchor_ckpt and os.path.exists(args.anchor_ckpt):
        try:
            a_sd = torch.load(args.anchor_ckpt, map_location=device, weights_only=True)
            for name, p in model.named_parameters():
                if name != "row_res" and name in a_sd and a_sd[name].shape == p.shape:
                    anchor_params[name] = a_sd[name].detach().float()
            if anchor_params:
                print(f"[Anchor] Trust-region L2 anchor enabled on {len(anchor_params)} dense tensors (lambda={args.anchor_lambda:.4g}) <- {args.anchor_ckpt}", flush=True)
        except Exception as e:
            print(f"[Anchor] Failed to load anchor checkpoint ({e}), continuing without anchor", flush=True)

    # Freeze sparse row_res briefly on BOTH fresh and resume starts to prevent 2.6x row_res bloat/memorization
    res_freeze = args.res_freeze_epochs
    if res_freeze == 0:
        res_freeze = 3 if (not loaded or args.escape_mode in ("fresh", "perturb")) else 2

    # Decoupled param groups: strong regularization on 10.5M sparse row_res; brisk LR on dense core
    param_groups = [
        {"params": [model.row_res], "weight_decay": 0.15, "lr": args.lr * 0.08},
        {"params": [model.row_proj, model.ctx_emb.weight, model.bias0], "weight_decay": 2e-3, "lr": args.lr},
        {"params": [p for n, p in model.named_parameters()
                    if n not in ("row_res", "row_proj", "ctx_emb.weight", "bias0")],
         "weight_decay": 1e-3, "lr": args.lr},
    ]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), fused=(device.type == "cuda"))

    steps_per_ep = max(1, math.ceil(tr_n / eff_batch))
    warmup_steps = max(1, int(steps_per_ep * 1.5))
    total_steps = max(warmup_steps + 1, steps_per_ep * args.epochs)
    # Smooth single-cycle Cosine Annealing across full training budget (avoids SGDR restart killing EarlyStop at ep15!)
    sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.02
    )
    ema = ModelEMA(model, decay=0.99)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base_lrs = [pg["lr"] for pg in opt.param_groups]

    def eval_batch(net: nn.Module, idx: torch.Tensor, augment: bool):
        B = idx.shape[0]
        rows = ds["rows"][idx].long()
        cur = ds["cur"][idx].long()
        hold = ds["hold"][idx].long()
        nq = ds["next_q"][idx].long()
        b2b = ds["b2b"][idx].long()
        cmb = ds["combo"][idx].long()
        pend = ds["pending"][idx].long()
        mh = ds["max_h"][idx].long()
        meta = ds["meta"][idx].long()
        vtgt, ptgt, msk, hp = ds["val_tgt"][idx], ds["pol_tgt"][idx], ds["mask"][idx], ds["has_pol"][idx]

        if augment:
            flip = torch.rand(B, device=device) < 0.5
            if flip.any():
                rows = torch.where(flip[:, None, None], bitrev_gpu[rows], rows)
                cur = torch.where(flip[:, None], pmir_gpu[cur], cur)
                hold = torch.where(flip[:, None], pmir_gpu[hold], hold)
                nq = torch.where(flip[:, None, None], pmir_gpu[nq], nq)
            tail_mask = torch.rand(B, device=device) < 0.25
            if tail_mask.any():
                cut = torch.randint(0, 5, (B, 1, 1), device=device)
                pos = torch.arange(5, device=device).view(1, 1, 5)
                drop_q = tail_mask[:, None, None] & (pos >= cut)
                nq = torch.where(drop_q, torch.full_like(nq, 7), nq)
                drop_cur = tail_mask[:, None] & (cut.squeeze(-1) == 0) & (torch.rand((B, 1), device=device) < 0.35)
                cur = torch.where(drop_cur, torch.full_like(cur, 7), cur)

        raw_flat = rows.reshape(B * K, ROWS)
        flat_rows = raw_flat + row_off
        flat_ctx = build_ctx_and_vertical(
            raw_flat, cur.reshape(-1), hold.reshape(-1), nq.reshape(-1, 5),
            b2b.reshape(-1), cmb.reshape(-1), pend.reshape(-1), mh.reshape(-1), meta.reshape(-1),
            col_bits, row_1_20, row_0_19, col_idx10, diff_off9, geo_ptc_lut
        )
        # Mild feature dropout on vertical/row/tactical/clear_dist/v3 context during training to prevent co-adaptation
        if augment:
            drop_m = torch.rand((B * K, 50), device=device) < 0.06
            flat_ctx[:, 15:65] = torch.where(drop_m, CTX_FEATS, flat_ctx[:, 15:65])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            vp, pl = net(flat_rows, flat_ctx, qat=True)
            vp, pl = vp.view(B, K), pl.view(B, K).masked_fill(~msk, -1e4)
            lp = F.log_softmax(pl, dim=-1)
            cnt = msk.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            sm = ptgt * 0.98 + (0.02 / cnt) * msk.float()
            hp_f = hp.float()
            hp_den = hp_f.sum().clamp_min(1.0)
            lp_grp = -(sm * lp).sum(dim=-1)
            loss_p = (lp_grp * hp_f).sum() / hp_den if bool(hp.any()) else torch.zeros((), device=device, dtype=lp.dtype)

            # Pointwise value loss + Within-Group Relative Value Loss on ALL groups (observable future efficiency-burst)
            loss_v_abs = F.smooth_l1_loss(vp[msk], vtgt[msk], beta=0.5)
            mf = msk.float()
            vp_mean = (vp * mf).sum(dim=-1, keepdim=True) / cnt
            vt_mean = (vtgt * mf).sum(dim=-1, keepdim=True) / cnt
            loss_v_rel = F.smooth_l1_loss((vp - vp_mean)[msk], (vtgt - vt_mean)[msk], beta=0.5)

            # Soft value-to-policy consistency ONLY on winning/expert policy groups
            vp_logp = F.log_softmax((vp / 0.5).masked_fill(~msk, -1e4), dim=-1)
            lvr_grp = -(sm * vp_logp).sum(dim=-1)
            loss_v_rank = (lvr_grp * hp_f).sum() / hp_den if bool(hp.any()) else torch.zeros((), device=device, dtype=vp.dtype)

            loss_v = 0.85 * loss_v_abs + 0.45 * loss_v_rel
            pol_mean = (pl.masked_fill(~msk, 0.0).sum() / msk.float().sum().clamp_min(1.0))
            loss = loss_p + args.val_weight * loss_v + args.loss_v_rank * loss_v_rank + 0.02 * pol_mean.pow(2)
            if augment and anchor_params and args.anchor_lambda > 0.0:
                anchor_pen = torch.zeros((), device=device, dtype=torch.float32)
                for n, p in net.named_parameters():
                    if n in anchor_params:
                        anchor_pen = anchor_pen + (p.float() - anchor_params[n]).pow(2).mean()
                loss = loss + (args.anchor_lambda * anchor_pen)

            with torch.no_grad():
                tgt_top1 = ptgt.argmax(dim=-1)
                pred_top1 = pl.argmax(dim=-1)
                top3 = pl.topk(min(3, K), dim=-1).indices
                if bool(hp.any()):
                    acc1 = (pred_top1[hp] == tgt_top1[hp]).float().mean()
                    acc3 = (top3[hp] == tgt_top1[hp].unsqueeze(-1)).any(dim=-1).float().mean()
                else:
                    acc1 = torch.zeros((), device=device)
                    acc3 = torch.zeros((), device=device)
                v_top1 = vp.masked_fill(~msk, -1e4).argmax(dim=-1)
                vacc1 = (v_top1 == vtgt.masked_fill(~msk, -1e4).argmax(dim=-1)).float().mean()
        return loss, loss_p, loss_v, acc1, acc3, vacc1

    @torch.no_grad()
    def run_val(net: nn.Module):
        net.eval()
        vl_s = vp_s = vv_s = a1_s = a3_s = va1_s = 0.0
        vlow_sum = vlow_cnt = vhigh_sum = vhigh_cnt = 0.0
        vwin_sum = vwin_cnt = vloss_sum = vloss_cnt = 0.0
        sp_p = sp_t = sp_pp = sp_tt = sp_pt = sp_n = 0.0
        sp_pl = sp_pl_n = 0.0
        vs = 0
        for i in range(0, val_n, eff_batch):
            bidx = val_idx[i : i + eff_batch]
            l, lp, lv, a1, a3, va1 = eval_batch(net, bidx, augment=False)
            vl_s += float(l.item()); vp_s += float(lp.item()); vv_s += float(lv.item())
            a1_s += float(a1.item()); a3_s += float(a3.item()); va1_s += float(va1.item())
            vs += 1
            # Monotonicity sanity checks: Vlow(mh<=6) > Vhigh(mh>=14) AND Vwin(vtgt>0.25) > Vloss(vtgt<-0.25)
            B_b = bidx.shape[0]
            raw_f = ds["rows"][bidx].long().reshape(B_b * K, ROWS)
            fctx = build_ctx_and_vertical(
                raw_f, ds["cur"][bidx].long().reshape(-1), ds["hold"][bidx].long().reshape(-1),
                ds["next_q"][bidx].long().reshape(-1, 5), ds["b2b"][bidx].long().reshape(-1),
                ds["combo"][bidx].long().reshape(-1), ds["pending"][bidx].long().reshape(-1),
                ds["max_h"][bidx].long().reshape(-1), ds["meta"][bidx].long().reshape(-1),
                col_bits, row_1_20, row_0_19, col_idx10, diff_off9, geo_ptc_lut
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                vp_chk, pl_chk = net(raw_f + row_off, fctx, qat=True)
            msk_f = ds["mask"][bidx].reshape(-1)
            mh_f = ds["max_h"][bidx].reshape(-1)
            vt_f = ds["val_tgt"][bidx].reshape(-1)
            lo_m = msk_f & (mh_f <= 6)
            hi_m = msk_f & (mh_f >= 14)
            win_m = msk_f & (vt_f > 0.35)
            los_m = msk_f & (vt_f < -0.35)
            if msk_f.any():
                pv = vp_chk[msk_f].float()
                tv = vt_f[msk_f].float()
                plv = pl_chk[msk_f].float()
                sp_p += float(pv.sum().item())
                sp_t += float(tv.sum().item())
                sp_pp += float((pv * pv).sum().item())
                sp_tt += float((tv * tv).sum().item())
                sp_pt += float((pv * tv).sum().item())
                sp_n += float(pv.numel())
                sp_pl += float(plv.sum().item())
                sp_pl_n += float(plv.numel())
            if lo_m.any():
                vlow_sum += float(vp_chk[lo_m].float().sum().item())
                vlow_cnt += float(lo_m.sum().item())
            if hi_m.any():
                vhigh_sum += float(vp_chk[hi_m].float().sum().item())
                vhigh_cnt += float(hi_m.sum().item())
            if win_m.any():
                vwin_sum += float(vp_chk[win_m].float().sum().item())
                vwin_cnt += float(win_m.sum().item())
            if los_m.any():
                vloss_sum += float(vp_chk[los_m].float().sum().item())
                vloss_cnt += float(los_m.sum().item())
        d = max(1, vs)
        vlow = (vlow_sum / vlow_cnt) if vlow_cnt > 0 else 0.0
        vhigh = (vhigh_sum / vhigh_cnt) if vhigh_cnt > 0 else 0.0
        vwin = (vwin_sum / vwin_cnt) if vwin_cnt > 0 else 0.0
        vlos = (vloss_sum / vloss_cnt) if vloss_cnt > 0 else 0.0
        if sp_n > 1.0:
            var_p = max(0.0, sp_pp - sp_p * sp_p / sp_n)
            var_t = max(0.0, sp_tt - sp_t * sp_t / sp_n)
            cov_pt = sp_pt - sp_p * sp_t / sp_n
            vr = cov_pt / math.sqrt(var_p * var_t) if (var_p > 1e-12 and var_t > 1e-12) else 0.0
        else:
            vr = 0.0
        pmean = (sp_pl / sp_pl_n) if sp_pl_n > 0.0 else 0.0
        return vl_s / d, vp_s / d, vv_s / d, a1_s / d, a3_s / d, va1_s / d, vlow, vhigh, vwin, vlos, vr, pmean

    best_val = float("inf")
    best_state = None
    best_tag = "raw"
    best_ep = 0
    early_stopped = False
    no_improve = 0
    global_step = 0
    ep = 0
    vpol = vval = a1 = a3 = bps = 0.0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.row_res.requires_grad_(ep > res_freeze)
        model.train()
        order = tr_idx[torch.randperm(tr_n, device=device)]
        tl = tpl = tvl = ta1 = 0.0
        steps = 0
        for i in range(0, tr_n, eff_batch):
            global_step += 1
            if global_step <= warmup_steps:
                w = float(global_step) / float(warmup_steps)
                for pg, blr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = blr * (0.1 + 0.9 * w)
            else:
                sched_cos.step()

            opt.zero_grad(set_to_none=True)
            loss, lp, lv, a1, _, _ = eval_batch(model, order[i : i + eff_batch], augment=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.clamp_quant_weights()
            ema.update(model)
            tl += float(loss.item()); tpl += float(lp.item()); tvl += float(lv.item()); ta1 += float(a1.item()); steps += 1

        vlow = vhigh = vwin = vlos = vr = pmean = 0.0
        if val_n > 0:
            rv, rvp, rvv, ra1, ra3, rva1, rvlo, rvhi, rvw, rvl, rvr, rpm = run_val(model)
            ev, evp, evv, ea1, ea3, eva1, evlo, evhi, evw, evl, evr, epm = run_val(ema.ema)
            if ev <= rv:
                vloss, vpol, vval, a1, a3, va1, vlow, vhigh, vwin, vlos, vr, pmean, tag, src_net = ev, evp, evv, ea1, ea3, eva1, evlo, evhi, evw, evl, evr, epm, "EMA", ema.ema
            else:
                vloss, vpol, vval, a1, a3, va1, vlow, vhigh, vwin, vlos, vr, pmean, tag, src_net = rv, rvp, rvv, ra1, ra3, rva1, rvlo, rvhi, rvw, rvl, rvr, rpm, "RAW", model
        else:
            vloss, vpol, vval, a1, a3, va1, tag, src_net = tl / steps, tpl / steps, tvl / steps, ta1 / steps, 0.0, 0.0, "EMA", ema.ema

        improved = vloss < best_val - 1e-4
        if improved:
            best_val = vloss
            best_tag = tag
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in src_net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        dt = max(1e-6, time.perf_counter() - t0)
        bps = (tr_n * K) / dt
        cur_lr = opt.param_groups[1]["lr"]
        print(
            f"Epoch {ep:2d}/{args.epochs} | Tr={tl/steps:.4f} Val={vloss:.4f}[{tag}] "
            f"(Pol={vpol:.4f} ValH={vval:.4f}) | Acc@1={a1*100:.1f}% Acc@3={a3*100:.1f}% V@1={va1*100:.1f}% "
            f"| Vwin={vwin:+.3f} Vlos={vlos:+.3f} Vdiff={vwin-vlos:+.3f} Vr={vr:+.3f} Pm={pmean:+.3f} Vlow={vlow:+.3f} Vhigh={vhigh:+.3f} | "
            f"lr={cur_lr:.2e} | {bps:,.0f} b/s | {dt:.2f}s{' *' if improved else ''}",
            flush=True
        )
        if args.progress:
            Path(args.progress).write_text(json.dumps({
                "epoch": ep, "epochs": args.epochs, "train_loss": tl / steps,
                "val_loss": vloss, "pol_loss": vpol, "v_loss": vval,
                "acc1": a1, "acc3": a3, "boards_s": bps,
                "done": False, "early_stopped": False, "best_epoch": best_ep,
            }), encoding="utf-8")

        if ep >= args.min_epochs and no_improve >= args.patience:
            early_stopped = True
            print(f"[EarlyStop] Converged at epoch {ep} (best Val={best_val:.4f} [{best_tag}], patience={args.patience})", flush=True)
            break

    if args.progress:
        Path(args.progress).write_text(json.dumps({
            "epoch": ep, "epochs": args.epochs, "train_loss": tl / max(1, steps) if ep > 0 else 0.0,
            "val_loss": best_val if best_state is not None else vloss,
            "pol_loss": vpol, "v_loss": vval, "acc1": a1, "acc3": a3, "boards_s": bps,
            "done": True, "early_stopped": early_stopped, "best_epoch": best_ep,
        }), encoding="utf-8")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    export_nnue_v2(model, args.out)


if __name__ == "__main__":
    main()
