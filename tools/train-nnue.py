#!/usr/bin/env python3
"""
RTX 4060 满血 Tetris NNUE 炼丹脚本 (QAT + BF16 AMP + GPU 实时镜像增广 + 多轮续炼)
依赖: pip install torch numpy
"""
import argparse, os, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NNUE_MAGIC, TDAT_MAGIC, VERSION = 0x45554E4E, 0x54414454, 1
ROW_BANDS, ROW_MASKS, CTX_FEATS = 4, 1024, 128
H1, H2, H3 = 256, 32, 32

SAMPLE_DTYPE = np.dtype([
    ("rows", "<u2", (20,)), ("cur", "u1"), ("hold", "u1"), ("next_q", "u1", (5,)),
    ("b2b", "u1"), ("combo", "u1"), ("pending", "u1"), ("max_h", "u1"),
    ("act_meta", "u1"), ("val_tgt", "<f4"), ("pol_tgt", "<f4"), ("group_id", "<u4"),
], align=False)
assert SAMPLE_DTYPE.itemsize == 64

BITREV10     = torch.tensor([int(f"{m:010b}"[::-1], 2) for m in range(1024)], dtype=torch.long)
PIECE_MIRROR = torch.tensor([0, 1, 2, 4, 3, 6, 5, 7], dtype=torch.long)
ROW_BAND_IDS = torch.tensor([min(ROW_BANDS - 1, r >> 2) for r in range(20)], dtype=torch.long)


class TetrisNNUE(nn.Module):
    def __init__(self):
        super().__init__()
        self.row_emb  = nn.Embedding(ROW_BANDS * ROW_MASKS, H1)
        self.ctx_emb  = nn.Embedding(CTX_FEATS + 1, H1, padding_idx=CTX_FEATS)
        self.bias0    = nn.Parameter(torch.zeros(H1))
        self.fc1      = nn.Linear(H1, H2)
        self.fc2      = nn.Linear(H2, H3)
        self.val_head = nn.Linear(H3, 1)
        self.pol_head = nn.Linear(H3, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.row_emb.weight, 0.0, 0.04)
        nn.init.normal_(self.ctx_emb.weight, 0.0, 0.04)
        with torch.no_grad():
            for b in range(ROW_BANDS):
                self.row_emb.weight[b * ROW_MASKS].zero_()
            self.ctx_emb.weight[CTX_FEATS].zero_()
        for m in (self.fc1, self.fc2, self.val_head, self.pol_head):
            nn.init.kaiming_uniform_(m.weight, a=0.0)
            nn.init.zeros_(m.bias)

    @torch.no_grad()
    def clamp_quant_weights(self):
        self.row_emb.weight.clamp_(-1.95, 1.95)
        self.ctx_emb.weight.clamp_(-1.95, 1.95)
        for b in range(ROW_BANDS):
            self.row_emb.weight[b * ROW_MASKS].zero_()
        self.ctx_emb.weight[CTX_FEATS].zero_()
        self.bias0.clamp_(-1.95, 1.95)
        for m in (self.fc1, self.fc2, self.val_head, self.pol_head):
            m.weight.clamp_(-1.98, 1.98)

    def forward(self, row_idx: torch.Tensor, ctx_idx: torch.Tensor):
        acc = self.row_emb(row_idx).sum(dim=1) + self.ctx_emb(ctx_idx).sum(dim=1) + self.bias0
        a1 = torch.clamp(acc, 0.0, 1.0).square()
        a2 = torch.clamp(self.fc1(a1), 0.0, 1.0)
        a3 = torch.clamp(self.fc2(a2), 0.0, 1.0)
        return self.val_head(a3).squeeze(-1), self.pol_head(a3).squeeze(-1)


def build_ctx_tensor(cur, hold, next_q, b2b, combo, pending, max_h, act_meta, device):
    ctx = torch.full((cur.shape[0], 15), CTX_FEATS, dtype=torch.long, device=device)
    ctx[:, 0] = cur % 7
    ctx[:, 1] = 7 + hold.clamp(0, 7)
    for i in range(5):
        ctx[:, 2 + i] = 15 + i * 7 + (next_q[:, i] % 7)
    ctx[:, 7]  = 50 + (b2b > 0).long()
    ctx[:, 8]  = 52 + combo.clamp(0, 7)
    ctx[:, 9]  = 60 + pending.clamp(0, 9)
    ctx[:, 10] = 70 + max_h.clamp(0, 19)
    ctx[:, 11] = 90 + (act_meta & 7).clamp(0, 4)
    ctx[:, 12] = 95 + ((act_meta >> 3) & 3).clamp(0, 2)
    ctx[:, 13] = torch.where((act_meta & 32) > 0, 98, CTX_FEATS)
    ctx[:, 14] = torch.where((act_meta & 64) > 0, 99, CTX_FEATS)
    return ctx


def load_grouped_dataset(path: str, max_k: int, mode: str, misdrop_drop: float, device: torch.device):
    with open(path, "rb") as f:
        magic, ver, n = struct.unpack("<IIQ", f.read(16))
        assert magic == TDAT_MAGIC and ver == VERSION, f"Bad TDAT header: {hex(magic)} v{ver}"
    raw = np.memmap(path, dtype=SAMPLE_DTYPE, mode="r", offset=16, shape=(n,))
    gids = raw["group_id"]
    splits = np.flatnonzero(np.diff(gids)) + 1
    starts, ends = np.concatenate(([0], splits)), np.concatenate((splits, [n]))

    valid, misdrops = [], 0
    for s, e in zip(starts, ends):
        if int(e - s) < 2:
            continue
        if mode == "sl":
            vals, pols = raw["val_tgt"][s:e], raw["pol_tgt"][s:e]
            if (vals[int(np.argmax(pols))] - float(np.max(vals))) < misdrop_drop:
                misdrops += 1
                continue
        valid.append((int(s), int(min(e, s + max_k))))

    G = len(valid)
    print(f"[Data] {n:,} samples -> {G:,} valid groups (Misdrops filtered: {misdrops:,})")
    rows    = np.zeros((G, max_k, 20), dtype=np.int64)
    cur     = np.zeros((G, max_k), dtype=np.int64)
    hold    = np.full((G, max_k), 7, dtype=np.int64)
    next_q  = np.zeros((G, max_k, 5), dtype=np.int64)
    b2b     = np.zeros((G, max_k), dtype=np.int64)
    combo   = np.zeros((G, max_k), dtype=np.int64)
    pending = np.zeros((G, max_k), dtype=np.int64)
    max_h   = np.zeros((G, max_k), dtype=np.int64)
    meta    = np.zeros((G, max_k), dtype=np.int64)
    val_tgt = np.zeros((G, max_k), dtype=np.float32)
    pol_tgt = np.zeros((G, max_k), dtype=np.float32)
    mask    = np.zeros((G, max_k), dtype=np.bool_)

    for gi, (s, e) in enumerate(valid):
        L, sl = e - s, raw[s:e]
        rows[gi, :L], cur[gi, :L], hold[gi, :L] = sl["rows"] & 0x3FF, sl["cur"], sl["hold"]
        next_q[gi, :L], b2b[gi, :L], combo[gi, :L] = sl["next_q"], sl["b2b"], sl["combo"]
        pending[gi, :L], max_h[gi, :L], meta[gi, :L] = sl["pending"], sl["max_h"], sl["act_meta"]
        val_tgt[gi, :L] = sl["val_tgt"]
        p = sl["pol_tgt"].astype(np.float32); ps = float(p.sum())
        pol_tgt[gi, :L] = (p / ps) if ps > 1e-9 else (1.0 / L)
        mask[gi, :L] = True

    return {k: torch.from_numpy(v).to(device) for k, v in dict(
        rows=rows, cur=cur, hold=hold, next_q=next_q, b2b=b2b, combo=combo,
        pending=pending, max_h=max_h, meta=meta, val_tgt=val_tgt, pol_tgt=pol_tgt, mask=mask
    ).items()}


def make_synthetic_dataset(G: int, K: int, device: torch.device):
    rows = torch.randint(0, 1024, (G, K, 20), device=device); rows[:, :, 10:] = 0
    return dict(
        rows=rows, cur=torch.randint(0, 7, (G, K), device=device), hold=torch.randint(0, 8, (G, K), device=device),
        next_q=torch.randint(0, 7, (G, K, 5), device=device), b2b=torch.randint(0, 2, (G, K), device=device),
        combo=torch.randint(0, 8, (G, K), device=device), pending=torch.randint(0, 10, (G, K), device=device),
        max_h=torch.randint(1, 15, (G, K), device=device), meta=torch.randint(0, 64, (G, K), device=device),
        val_tgt=torch.randn(G, K, device=device), pol_tgt=F.softmax(torch.randn(G, K, device=device), dim=-1),
        mask=torch.ones(G, K, dtype=torch.bool, device=device),
    )


@torch.no_grad()
def export_nnue(model: TetrisNNUE, out_path: str):
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    m.clamp_quant_weights()
    S0, SW = 127.0, 64.0
    row_q = torch.round(m.row_emb.weight.float().cpu() * S0).clamp(-32767, 32767).to(torch.int16).numpy()
    ctx_q = torch.round(m.ctx_emb.weight[:CTX_FEATS].float().cpu() * S0).clamp(-32767, 32767).to(torch.int16).numpy()
    b0_q  = torch.round(m.bias0.float().cpu() * S0).clamp(-32767, 32767).to(torch.int16).numpy()
    def ql(layer):
        return (torch.round(layer.weight.float().cpu() * SW).clamp(-127, 127).to(torch.int8).numpy(),
                torch.round(layer.bias.float().cpu() * (S0 * SW)).to(torch.int32).numpy())
    fc1_w, fc1_b = ql(m.fc1); fc2_w, fc2_b = ql(m.fc2)
    val_w, val_b = ql(m.val_head); pol_w, pol_b = ql(m.pol_head)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<IIIII", NNUE_MAGIC, VERSION, H1, H2, H3))
        for arr in (row_q, ctx_q, b0_q, fc1_w, fc1_b, fc2_w, fc2_b, val_w, val_b, pol_w, pol_b):
            f.write(arr.tobytes())
    pt_path = os.path.splitext(out_path)[0] + ".pt"
    torch.save(m.state_dict(), pt_path)
    print(f"[Export] NNUE -> {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB) | Checkpoint -> {pt_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out", type=str, default="model.nnue")
    ap.add_argument("--mode", choices=["rl", "sl"], default="rl")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-groups", type=int, default=1024)
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--misdrop-drop", type=float, default=-2.5)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"[GPU] {torch.cuda.get_device_name(0)} (BF16 Tensor Cores Ready!)")

    ds = make_synthetic_dataset(args.synthetic, args.max_k, device) if args.synthetic > 0 \
         else load_grouped_dataset(args.data, args.max_k, args.mode, args.misdrop_drop, device)

    bitrev_gpu, pmir_gpu = BITREV10.to(device), PIECE_MIRROR.to(device)
    band_off = (ROW_BAND_IDS * ROW_MASKS).to(device).view(1, 20)

    raw_model = TetrisNNUE().to(device)
    if args.resume and os.path.exists(args.resume):
        raw_model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
        print(f"[Resume] Loaded checkpoint: {args.resume}")
    model = torch.compile(raw_model) if (args.compile and hasattr(torch, "compile")) else raw_model

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    G, K  = ds["rows"].shape[0], args.max_k
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for ep in range(1, args.epochs + 1):
        t0, perm = time.perf_counter(), torch.randperm(G, device=device)
        tl = tpl = tvl = 0.0; steps = 0
        for i in range(0, G, args.batch_groups):
            idx = perm[i : i + args.batch_groups]; B = idx.shape[0]
            rows, cur, hold, nq = ds["rows"][idx], ds["cur"][idx], ds["hold"][idx], ds["next_q"][idx]
            b2b, cmb, pend, mh, meta = ds["b2b"][idx], ds["combo"][idx], ds["pending"][idx], ds["max_h"][idx], ds["meta"][idx]
            vtgt, ptgt, msk = ds["val_tgt"][idx], ds["pol_tgt"][idx], ds["mask"][idx]

            flip = torch.rand(B, device=device) < 0.5
            if flip.any():
                rows = torch.where(flip[:, None, None], bitrev_gpu[rows], rows)
                cur  = torch.where(flip[:, None], pmir_gpu[cur], cur)
                hold = torch.where(flip[:, None], pmir_gpu[hold], hold)
                nq   = torch.where(flip[:, None, None], pmir_gpu[nq], nq)

            flat_rows = rows.reshape(B * K, 20) + band_off
            flat_ctx  = build_ctx_tensor(cur.reshape(-1), hold.reshape(-1), nq.reshape(-1, 5),
                                         b2b.reshape(-1), cmb.reshape(-1), pend.reshape(-1),
                                         mh.reshape(-1), meta.reshape(-1), device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                vp, pl = model(flat_rows, flat_ctx)
                vp, pl = vp.view(B, K), pl.view(B, K).masked_fill(~msk, -1e4)
                lp = F.log_softmax(pl, dim=-1)
                if args.mode == "sl":
                    sm = ptgt * 0.97 + (0.03 / msk.float().sum(dim=-1, keepdim=True).clamp_min(1.0)) * msk.float()
                    loss_p = -(sm * lp).sum(dim=-1).mean()
                else:
                    loss_p = -(ptgt * lp).sum(dim=-1).mean()
                loss_v = F.smooth_l1_loss(vp[msk], vtgt[msk])
                loss = loss_p + 0.5 * loss_v

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            raw_model.clamp_quant_weights()
            tl += float(loss.item()); tpl += float(loss_p.item()); tvl += float(loss_v.item()); steps += 1

        sched.step()
        dt = time.perf_counter() - t0
        print(f"Epoch {ep:3d}/{args.epochs} | Loss={tl/steps:.4f} (Pol={tpl/steps:.4f}, Val={tvl/steps:.4f}) | {G*K/dt:,.0f} boards/s | {dt:.2f}s")

    export_nnue(model, args.out)


if __name__ == "__main__":
    main()