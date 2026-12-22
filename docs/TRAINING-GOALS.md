# TetrisBot 训练目标（量化门控）

## 1. 总目标

训练一个可替代纯启发式评估的 NNUE：

> 高攻击效率、高爆发、长 B2B、稳定 T2/T3、强 downstack 挖掘、高 combo、生存拉满。

所有指标来自 `bot_experiment --eval-games` 的 `EVAL_SUMMARY`，并与
`tools/train-targets.json` 逐项门控；只有全部通过才晋升 `runs/best.nnue`。

## 2. 硬目标（必须全过才晋升）

| 指标 | 符号 | 目标 | 含义 |
|---|---|---:|---|
| 攻击效率 | `app` | **≥ 0.80** | 总攻击 / 块数 |
| B2B 维持 | `b2b_pct` | **≥ 60.0%** | B2B 攻击占比 |
| T2 密度 | `t2_100` | **≥ 8.0** | 每 100 块 T-Spin Double 次数 |
| T3 密度 | `t3_100` | **≥ 1.0** | 每 100 块 T-Spin Triple 次数 |
| Combo | `combo` | **≥ 8** | 单局最大连击 |
| Perfect Clear | `pc` | **≥ 2** | 单局 PC 次数 |
| 爆发 | `burst` | **≥ 10** | 单回合最大攻击 |
| Downstack | `cancel` | **≥ 0.25** | 抵消垃圾 / 总攻击 |
| 生存 | `survival` | **≥ 0.95** | 未暴毙局占比 |
| 空洞上限 | `holes` | **≤ 3** | 终局/评估平均洞数 |

当前配置见 `tools/train-targets.json`。

## 3. 分阶段目标

| 阶段 | APP | B2B% | T2/100 | T3/100 | Combo | Cancel | Survival | 说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v0 基线 | 0.55 | 10 | 6 | 0 | 6 | 0.15 | 0.50 | 当前自攻评估 |
| v1 可用 | 0.65 | 25 | 7 | 0.5 | 7 | 0.20 | 0.75 | 先稳定不暴毙 |
| v2 达标 | **0.80** | **60** | **8** | **1.0** | **8** | **0.25** | **0.95** | 正式晋升 |
| v3 超模 | 0.95 | 70 | 9 | 1.5 | 10 | 0.35 | 0.98 | 冲高爆发 |

## 4. 评估协议

正式门控至少：

```powershell
.\bin\Release\bot_experiment.exe `
  --eval-games 20 --eval-budget 400 --nnue runs\cand.nnue --seed 9000
```

- 默认**自攻垃圾行**（打出的攻击回灌自身），才能量化 `cancel/downstack/survival`；
- 空盘冲刺用 `--eval-sprint` 仅作辅助，不作为晋升依据；
- 固定 seed 集合，减少随机波动；
- 3 局×400 budget 只用于冒烟，不作为最终门控（噪声过大）。

## 5. 训练数据课程

`tools/train-loop.py` 和 `bot_experiment --gen-data` 当前按局轮换：

1. **Sprint**（1/3）：空盘高攻，学习 T2/T3、B2B、PC 布局；
2. **1v1 镜像**（1/3）：双方轨迹都采集，真实 KO `+8/-10`，学习对抗/垃圾交换；
3. **Cheese**（1/3）：100% 乱洞自攻，学习 downstack、乱洞 T-Spin、生存。

每条轨迹用真实回报反向折现：

```text
G_t = sent_t + 0.85*cancel_t + 0.35*B2B_t + 0.92*G_{t+1}
```

候选动作标签混合真实回报与 MCTS 相对优势：

```text
vt = 0.5*(real_v + mcts_k - mcts_chosen) + 0.5*mcts_k
```

## 6. 晋升规则

1. 产数据 → 训练 `cand.nnue`；
2. `--eval-games 20 --eval-budget 400` 跑量化；
3. 表中 10 项全部满足；
4. 才复制为 `runs/best.nnue` / `best.pt`；
5. 任一不满足，保留旧 best，不晋升。

## 7. 当前差距与优先项

当前自攻评估（cand5）：

```text
APP 0.638 / B2B 8.95 / T2 3.64 / T3 0 / Combo 5 / Cancel 0.156 / Holes 17 / Survival 0.50
```

优先级：

1. **Survival / Holes**：先学会不被打死，再谈攻击；
2. **T3=0**：需要 TST 槽位课程与更多 1v1/Cheese 样本；
3. **B2B**：把 B2B 维持作为 reward 的显式项（当前仅 0.35 小权重）；
4. **Combo**：Cheese 局提高 combo reward 权重；
5. **样本量**：每轮 20 局×140 块只是起步，正式训练建议 ≥100 局/轮、budget ≥800。

## 8. 成功标准（验收）

- `ctest` 1/1；
- `EVAL_SUMMARY` 十项全过；
- 与纯 MCTS 对照：同 seed/预算下 APP、B2B、Survival 三项不退化；
- `runs/best.nnue` 能被 `bot_experiment --nnue` 正常加载，无 illegal action / fallback 激增。
