#!/usr/bin/env python3
"""
HallOfFameRoster —— Stage 3 PFSP (Prioritized Fictitious Self-Play) 名人堂联赛花名册管理器
严格对齐工程规格书：
  - 原子读写 runs/hall_of_fame/roster.json (tmp -> os.replace)
  - 锚点 zzz_l8 永远锁定基准分 1500.0 Elo
  - 自动扫描热插拔踢馆怪 runs/hall_of_fame/bosses/*.nnue
  - PFSP 权重公式: p_i ∝ (1 - w_i)^2 + 0.05
  - Logistic Elo 更新: K_cand=32, K_opp=16 (锚点不动)
  - hof 活跃上限 24（超限按最早 2 + 最近 8 + Elo 最高 6 + 时间均匀抽稀，仅标 active=False 不删文件）
"""
from __future__ import annotations

import json
import random
import threading
from pathlib import Path
from typing import Any


ANCHOR_ID = "zzz_l8"
ANCHOR_ELO = 1500.0


class HallOfFameRoster:
    def __init__(self, hof_dir: Path | str, initial_champ_elo: float = ANCHOR_ELO):
        self.hof_dir = Path(hof_dir)
        self.bosses_dir = self.hof_dir / "bosses"
        self.roster_path = self.hof_dir / "roster.json"
        self.hof_dir.mkdir(parents=True, exist_ok=True)
        self.bosses_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.champ_elo: float = float(initial_champ_elo)
        self.zzz_crush_streak: int = 0
        self.opponents: list[dict[str, Any]] = []
        self.last_pfsp_dist: list[dict[str, Any]] = []
        self.load()

    def _ensure_anchor_unlocked(self):
        anchor = self._find_unlocked(ANCHOR_ID)
        if anchor is None:
            self.opponents.insert(0, {
                "id": ANCHOR_ID,
                "type": "anchor",
                "path": ANCHOR_ID,
                "elo": ANCHOR_ELO,
                "wr_vs_champ": 0.50,
                "games": 0,
                "round": 0,
                "active": True,
            })
        else:
            anchor["type"] = "anchor"
            anchor["path"] = ANCHOR_ID
            anchor["elo"] = ANCHOR_ELO
            anchor["active"] = True

    def _find_unlocked(self, opp_id: str) -> dict[str, Any] | None:
        for o in self.opponents:
            if o.get("id") == opp_id:
                return o
        return None

    def load(self):
        with self._lock:
            if self.roster_path.exists():
                try:
                    data = json.loads(self.roster_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        self.champ_elo = float(data.get("champ_elo", self.champ_elo))
                        self.zzz_crush_streak = int(data.get("zzz_crush_streak", 0))
                        ops = data.get("opponents", [])
                        if isinstance(ops, list):
                            self.opponents = ops
                        dist = data.get("last_pfsp_dist", [])
                        if isinstance(dist, list):
                            self.last_pfsp_dist = dist
                except Exception:
                    pass
            self._ensure_anchor_unlocked()

    def _save_unlocked(self):
        self._ensure_anchor_unlocked()
        payload = {
            "champ_elo": round(self.champ_elo, 2),
            "zzz_crush_streak": int(self.zzz_crush_streak),
            "opponents": self.opponents,
            "last_pfsp_dist": self.last_pfsp_dist,
        }
        tmp = self.roster_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.roster_path)

    def save(self):
        with self._lock:
            self._save_unlocked()

    def _resolve_path(self, p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        # 支持相对于仓库根目录或相对于 hof_dir
        if p.exists():
            return p
        cand = self.hof_dir / p.name
        if cand.exists():
            return cand
        cand2 = self.bosses_dir / p.name
        if cand2.exists():
            return cand2
        return p

    def scan_bosses(self) -> list[str]:
        """自动发现 runs/hall_of_fame/bosses/*.nnue 并热插拔注册为 type='boss'。"""
        added: list[str] = []
        with self._lock:
            present_ids: set[str] = set()
            for p in sorted(self.bosses_dir.glob("*.nnue")):
                oid = f"boss_{p.stem}"
                present_ids.add(oid)
                existing = self._find_unlocked(oid)
                if existing is None:
                    self.opponents.append({
                        "id": oid,
                        "type": "boss",
                        "path": str(p.as_posix()),
                        "elo": round(self.champ_elo, 2),
                        "wr_vs_champ": 0.50,
                        "games": 0,
                        "round": 0,
                        "active": True,
                    })
                    added.append(oid)
                else:
                    existing["path"] = str(p.as_posix())
                    existing["active"] = True
            changed = bool(added)
            for o in self.opponents:
                if o.get("type") == "boss" and o.get("id") not in present_ids:
                    if o.get("active", True):
                        o["active"] = False
                        changed = True
            if changed:
                self._save_unlocked()
        return added

    def _enforce_hof_cap_unlocked(self, max_active: int = 24):
        hofs = [o for o in self.opponents if o.get("type") == "hof" and o.get("active", True)]
        if len(hofs) <= max_active:
            return
        # 按时间顺序（round 升序，若相同保留录入顺序）排列
        indexed = list(enumerate(hofs))
        indexed.sort(key=lambda pair: (int(pair[1].get("round", 0)), pair[0]))
        ordered = [pair[1] for pair in indexed]

        keep_ids: set[str] = set()
        # 1) 最早 2 个
        for o in ordered[:2]:
            keep_ids.add(o["id"])
        # 2) 最近 8 个
        for o in ordered[-8:]:
            keep_ids.add(o["id"])
        # 3) Elo 最高 6 个
        for o in sorted(ordered, key=lambda x: float(x.get("elo", 0.0)), reverse=True)[:6]:
            keep_ids.add(o["id"])
        # 4) 剩余名额按时间跨度均匀抽稀（不删除 .nnue 文件，仅标 active=False）
        remaining = [o for o in ordered if o["id"] not in keep_ids]
        need = max(0, max_active - len(keep_ids))
        if need > 0 and remaining:
            if len(remaining) <= need:
                for o in remaining:
                    keep_ids.add(o["id"])
            else:
                for k in range(need):
                    idx = round(k * (len(remaining) - 1) / max(1, need - 1)) if need > 1 else len(remaining) // 2
                    keep_ids.add(remaining[idx]["id"])
        for o in hofs:
            o["active"] = (o["id"] in keep_ids)

    def add_champion(self, gen_id: int, nnue_path: Path | str, elo: float, round_no: int,
                     max_active: int = 24) -> dict[str, Any]:
        oid = f"champ_v{gen_id}"
        p_str = Path(nnue_path).as_posix()
        with self._lock:
            existing = self._find_unlocked(oid)
            if existing is None:
                entry = {
                    "id": oid,
                    "type": "hof",
                    "path": p_str,
                    "elo": round(float(elo), 2),
                    "wr_vs_champ": 0.50,
                    "games": 0,
                    "round": int(round_no),
                    "active": True,
                }
                self.opponents.append(entry)
            else:
                existing["path"] = p_str
                existing["elo"] = round(float(elo), 2)
                existing["round"] = int(round_no)
                existing["active"] = True
                entry = existing
            self.champ_elo = float(elo)
            self._enforce_hof_cap_unlocked(max_active=max_active)
            self._save_unlocked()
            return dict(entry)

    def set_champ_elo(self, elo: float):
        with self._lock:
            self.champ_elo = float(elo)
            self._save_unlocked()

    def update_zzz_crush(self, wr_zzz: float) -> int:
        with self._lock:
            if wr_zzz >= 0.90:
                self.zzz_crush_streak += 1
            else:
                self.zzz_crush_streak = 0
            self._save_unlocked()
            return self.zzz_crush_streak

    def sampling_quotas(self) -> tuple[float, float, float]:
        """返回 (champ, pfsp_hof_boss, zzz_anchor) 采样配额。"""
        with self._lock:
            if self.zzz_crush_streak >= 3:
                return (0.65, 0.30, 0.05)
            return (0.55, 0.25, 0.20)

    def _pfsp_distribution_unlocked(self, check_exists: bool = True) -> list[dict[str, Any]]:
        cands = []
        for o in self.opponents:
            if not o.get("active", True):
                continue
            if o.get("type") not in ("hof", "boss"):
                continue
            if check_exists and not self._resolve_path(o.get("path", "")).exists():
                continue
            w = max(0.0, min(1.0, float(o.get("wr_vs_champ", 0.50))))
            wt = (1.0 - w) ** 2 + 0.05
            cands.append((o, w, wt))
        total_wt = sum(x[2] for x in cands)
        if total_wt <= 0.0:
            return []
        out = []
        for o, w, wt in cands:
            out.append({
                "id": o["id"],
                "type": o["type"],
                "path": str(self._resolve_path(o.get("path", "")).as_posix()),
                "elo": round(float(o.get("elo", self.champ_elo)), 2),
                "wr_vs_champ": round(w, 4),
                "games": int(o.get("games", 0)),
                "weight": round(wt, 6),
                "prob": round(wt / total_wt, 6),
            })
        out.sort(key=lambda x: x["prob"], reverse=True)
        return out

    def pfsp_distribution(self, check_exists: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            return self._pfsp_distribution_unlocked(check_exists=check_exists)

    def sample_opponents(self, k: int = 1, rng: random.Random | None = None,
                         unique: bool = True, check_exists: bool = True) -> list[dict[str, Any]]:
        """按 PFSP 权重 p_i ∝ (1 - w_i)^2 + 0.05 抽签对手并记录最新抽签分布。"""
        gen = rng if rng is not None else random
        with self._lock:
            dist = self._pfsp_distribution_unlocked(check_exists=check_exists)
            self.last_pfsp_dist = [
                {kk: d[kk] for kk in ("id", "type", "elo", "wr_vs_champ", "weight", "prob")}
                for d in dist
            ]
            if not dist or k <= 0:
                self._save_unlocked()
                return []
            pool = list(dist)
            picked: list[dict[str, Any]] = []
            for _ in range(min(k, len(pool)) if unique else k):
                tot = sum(x["weight"] for x in pool)
                u = gen.random() * tot
                acc = 0.0
                chosen_i = len(pool) - 1
                for idx, item in enumerate(pool):
                    acc += item["weight"]
                    if u <= acc:
                        chosen_i = idx
                        break
                picked.append(pool.pop(chosen_i) if unique else dict(pool[chosen_i]))
            self._save_unlocked()
            return picked

    def record_match(self, opp_id: str, cand_wr: float, n_games: int,
                     cand_elo: float | None = None, k_cand: float = 32.0,
                     k_opp: float = 16.0, commit_opp: bool = True,
                     commit_champ: bool = False) -> tuple[float, float, float]:
        """
        标准 Logistic Elo 更新：
          - expected = 1 / (1 + 10^((opp_elo - cand_elo) / 400))
          - delta_cand = K_cand * (cand_wr - expected)
          - delta_opp  = -K_opp * (cand_wr - expected)  (zzz_l8 锚点永远锁定 1500.0，delta_opp = 0)
        返回 (new_cand_elo, delta_cand, delta_opp)
        """
        w = max(0.0, min(1.0, float(cand_wr)))
        with self._lock:
            self._ensure_anchor_unlocked()
            opp = self._find_unlocked(opp_id)
            if opp is None:
                raise KeyError(f"Unknown opponent id: {opp_id}")
            cur_cand = self.champ_elo if cand_elo is None else float(cand_elo)
            opp_elo = ANCHOR_ELO if opp["type"] == "anchor" else float(opp.get("elo", self.champ_elo))
            expected = 1.0 / (1.0 + 10.0 ** ((opp_elo - cur_cand) / 400.0))
            delta_cand = k_cand * (w - expected)
            new_cand = cur_cand + delta_cand
            if opp["type"] == "anchor":
                delta_opp = 0.0
                opp["elo"] = ANCHOR_ELO
            else:
                delta_opp = -k_opp * (w - expected)
                if commit_opp:
                    opp["elo"] = round(opp_elo + delta_opp, 2)
            if commit_opp:
                prev_g = int(opp.get("games", 0))
                prev_w = float(opp.get("wr_vs_champ", 0.50))
                tot_g = prev_g + max(1, int(n_games))
                # 指数平滑兼顾历史与近期交手表现（小样本时按实际局数平均，大样本时保留近期适应性）
                alpha = max(float(n_games) / float(tot_g), 0.30) if prev_g > 0 else 1.0
                opp["wr_vs_champ"] = round(max(0.0, min(1.0, (1.0 - alpha) * prev_w + alpha * w)), 4)
                opp["games"] = prev_g + int(n_games)
            if commit_champ:
                self.champ_elo = round(new_cand, 2)
            if commit_opp or commit_champ:
                self._save_unlocked()
            return round(new_cand, 2), round(delta_cand, 2), round(delta_opp, 2)

    def dashboard_snapshot(self, limit: int = 8) -> dict[str, Any]:
        with self._lock:
            self._ensure_anchor_unlocked()
            top = sorted(
                self.opponents,
                key=lambda x: (float(x.get("elo", 0.0)), 1 if x.get("active", True) else 0),
                reverse=True,
            )[:limit]
            return {
                "champ_elo": round(self.champ_elo, 1),
                "zzz_crush_streak": int(self.zzz_crush_streak),
                "active_hof": sum(1 for o in self.opponents if o.get("type") == "hof" and o.get("active", True)),
                "active_boss": sum(1 for o in self.opponents if o.get("type") == "boss" and o.get("active", True)),
                "top": [
                    {
                        "id": o["id"],
                        "type": o["type"],
                        "elo": round(float(o.get("elo", ANCHOR_ELO)), 1),
                        "wr_vs_champ": round(float(o.get("wr_vs_champ", 0.50)), 4),
                        "games": int(o.get("games", 0)),
                        "active": bool(o.get("active", True)),
                    }
                    for o in top
                ],
                "pfsp": self.last_pfsp_dist[:8],
            }
