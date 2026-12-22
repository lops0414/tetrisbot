# TetrisBot / PW-HBTS 交接文档

## 1. 当前状态

- 分支：`feat/pw-hbts-mcts`（以实际 `git status` 为准）
- 参考实现：`ref/pw-hbts-mcts.hpp`（用户粘贴版为准，standalone `hb_mcts`）
- 项目实现：`src/tetris/tetrisBase.h` / `tetrisCore.h` / `tetrisGame.h`
- 最新提交：
  - `7fb9cec` dashboard 真实 SRS 方块/移动端
  - `ccf330a` 自攻垃圾行评估
  - `214681a` 参考/项目同步 True G_t 回填
  - `608d428` Stage 6 走参考 TU

跑通验证：

```powershell
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

当前 `ctest` 1/1 通过。

## 2. 关键模块

| 文件 | 作用 |
|---|---|
| `src/tetris/tetrisBase.h` | 竖板 `TetrisMap`、SRS、`Search`、落点枚举 |
| `src/tetris/tetrisCore.h` | PW-HBTS 树、Env、NNUE 接入、Delegator、训练样本导出 |
| `src/tetris/tetrisNNUE.h` | NNUE Pimpl：模型加载、行增量、前向、TDAT writer |
| `src/tetris/tetrisGame.h` | 游戏状态机/攻击表/渲染 |
| `tools/train-nnue.py` | PyTorch QAT 训练与 `.nnue` 导出 |
| `tools/train-loop.py` | 产数据 → 训练 → 量化评估 → 门控晋升 |
| `tools/live-dashboard.py` / `dashboard.html` | HTTP/SSE 实时面板 |
| `tools/compare-stage6.py` | 参考 oracle 与项目 Stage 6 对比 |
| `test/exp/ref_bench.cpp` | 直接编译参考 hpp 的 oracle |
| `test/exp/ref_stage6_api.cpp` | 参考 Stage 6A/6B/6C 单阶段入口 |

## 3. 搜索与 T-Spin

- `Search::search<1>` 负责 T 块：逐格 BFS、`lastRotate` 分 normal/rotated visited、屋顶支配；
- `Search::search<0>`：T → `search<1>`，I/Z/S → `search<2>`，其余快速；
- 已移除单独的 `Search::search_complete` 和 `complete_placements/complete_depth`；
- T 块完整枚举约 15 µs（旧 `search_complete` 同量级），快速版约 5 µs；
- `nodeCounts` 已改为**实际展开节点数**，`last_sims` 是模拟数；
- `--expand-depth N` 可穷举 1/2/3 个 next 的全部落点，`--no-hold` 关闭 Hold。

## 4. NNUE 与训练链路

### 模型

- `Tetris:NNUE` 格式与 `train_nnue.py` 完全一致：
  - 模型头 `<IIIII>`：`0x45554E4E, 1, 256, 32, 32`
  - RowEmb int16(4×1024×256)、CtxEmb int16(128×256)、FC1/FC2 int8、双头
- Env 的 `NNUEEngine*` 为可选；未加载时纯启发式零开销。
- `evaluate_p0()` 使用 NNUE value；`pick_best_heuristic()` 使用 policy + 2*value 排序。

### 样本

- 64B TDAT，头 `<IIQ>`；
- 每 3 局轮换：Sprint / 1v1 镜像 / Cheese；
- 整局轨迹反向折现：
  `G_t = sent + 0.85*cancel + 0.35*B2B + 0.92*G_{t+1}`
- 终局锚定：暴毙 -10、KO +8、净输出胜 +2、负 -2；
- 候选动作标签：
  `vt = 0.5*(real_v + mcts_k - mcts_chosen) + 0.5*mcts_k`。

### 评估

`bot_experiment --eval-games N --eval-budget B --nnue model.nnue`
默认**自攻垃圾行**（Stage 6C 口径），输出：

```text
EVAL_SUMMARY games=... app=... b2b=... t2_100=... t3_100=...
combo=... pc=... burst=... cancel=... holes=... mh=... survival=...
```

`--eval-sprint` 可退回空盘冲刺。

## 5. 实时面板

```powershell
py -3.12 tools/live-dashboard.py --port 8765 --run-dir runs --live runs/live.jsonl
```

打开 `http://127.0.0.1:8765/`。

- SSE `/events` + `/api/state` 兜底；
- 训练阶段由 `runs/status.json` 提供：`gen / train / eval / done / stopped`；
- C++ `--live-out` 每步写 20 行盘面、cur/hold/next、指标；
- 面板已做 Mobile-First、真实 SRS 方块预览、门控进度条；
- GPU 训练时 `nvidia-smi` 应看到 1–2 GB 显存与 50–90% 利用率；产数据/评估阶段 GPU 0% 正常。

## 6. 训练迭代

```powershell
py -3.12 tools/train-loop.py `
  --rounds 5 --gen-games 20 --gen-pieces 140 --gen-budget 600 `
  --epochs 30 --eval-games 3 --eval-budget 400 --run-dir runs
```

产物：

- `runs/genN.bin`：训练样本
- `runs/candN.nnue` / `.pt`：候选
- `runs/best.nnue` / `best.pt`：过门才晋升
- `runs/roundN.json` / `.log`
- `runs/status.json`、`runs/live.jsonl`

### 已观察结果

5 轮小样本训练全部 FAIL；APP 0.561 → 0.581，B2B≈9–10%，T2≈5–6/100，T3=0，Combo 5–6，Cancel=0（旧空盘评估口径）。修复自攻评估后：

```text
APP 0.638 / B2B 8.95 / T2 3.64 / T3 0 / Cancel 0.156 / Holes 17 / Survival 0.5
```

说明真实 downstack 与生存仍是主要短板。

## 7. 参考同步状态（重要）

**不是整文件 1:1 同构**。参考是 standalone `hb_mcts::MCTSEngine + TetrisVersusEnv`；项目是集成到 `pw::TreeContext + TetrisEnv` 的移植。

已同步：

- NNUE Pimpl / 行增量 / 模型与 TDAT 格式
- `SampleSnap`、3 模式产数据、True G_t 回填
- Eval-TT 命中率统计
- Stage 6A/6B/6C：`ref_stage6_api.cpp` 直接编译参考代码，`compare-stage6.py` 已 10/10 对齐

未完全同构：

- 参考 `TetrisVersusEnv::fill_legal_actions` 会按 qeval 只保留 top-11 + 4 个 spin 候选；项目 Env 当前返回全部动作（MCTS 内部再筛选）。若要求逐行同构，需要把参考的 `gather/qeval` 剪枝逻辑搬进项目 Env。
- 参考的 hold 队列语义/动作结构（`piece/rot/x/y/spin`）与项目 `TetrisNode` 不同，Stage 6 已绕过项目 Env，直接走参考 TU。
- 参考的 `TetrisVersusEnv` 乱洞/垃圾时序与本项目 `TetrisEnv` 有差异；训练数据生成是“同格式、同目标”，不是同环境逐位一致。

**结论**：训练链路、NNUE、数据格式、Stage 6 基准已同步；生产 Env/搜索是适配移植，不应宣称与参考逐行等价。

## 8. 下一步建议

1. 若要严格 1:1：把参考 `TetrisVersusEnv` 的 `gather/qeval/fill_legal_actions` 全部搬进项目，并补齐 hold 语义测试。
2. 训练侧：先解决 T3=0、B2B 低、Survival 0.5；建议加大 1v1/Cheese 比例与 budget，并对 T3/PC 做课程采样。
3. 评估侧：固定 3 局×400 budget 噪声太大，至少 20 局或 1000 budget 再门控。
4. 性能侧：`fill_legal_actions` 每层重复枚举是 MCTS 节点吞吐主要瓶颈；缓存需带随机状态 key，不能简单按树节点缓存。

## 8.1 `ref/` 只读约束

`ref/` 下的文件是用户提供/重新粘贴的参考实现，**Agent 不得自行修改、格式化、
重命名或删除**。如果确实需要改 `ref/`，必须先向用户说明原因并获得明确授权；
未授权时只允许读取、对比，把改动落在项目侧。

用户重新粘贴 `ref/pw-hbts-mcts.hpp` 后，以粘贴版本为准；项目侧同步应通过
`src/`、`tools/`、`test/` 的适配完成，而不是回改参考文件。

## 9. 常用命令

```powershell
# 搜索基准
.\bin\Release\placement_bench.exe 20 24

# 参考 oracle
.\bin\Release\ref_bench.exe --vs

# Stage 6 对比
python tools/compare-stage6.py

# 产数据
.\bin\Release\bot_experiment.exe --gen-data runs\gen.bin --games 20 --pieces 140 --budget 600

# 训练
py -3.12 tools/train-nnue.py --data runs\gen.bin --out runs\cand.nnue --mode rl --epochs 30

# 量化评估
.\bin\Release\bot_experiment.exe --eval-games 3 --eval-budget 400 --nnue runs\cand.nnue

# 纯 MCTS 对照
.\bin\Release\bot_experiment.exe --eval-games 3 --eval-budget 400 --eval-sprint
```
