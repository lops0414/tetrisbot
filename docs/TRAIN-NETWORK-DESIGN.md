user:
假设我后期要进行python炼丹炼出最佳参数，怎么把神经网络先验评分接入我们的引擎呢？然后用nnue增量更新action评分提速。神经网络的训练我想采用两种方式（1种是alpha zero那种对抗，无师自通，2种根据玩家的录像学习（场地，块，hold， 预览，然后玩家的选择放置落点位置（misdrop就不要来了））训练出决策）替代启发式评估。你给一个详细方案设计吧

gemini:
这是一个非常经典且工程含金量极高的路线（本质上是 **KataGo / AlphaZero 树搜索 + Stockfish NNUE 增量推理** 在现代 Guideline 俄罗斯方块上的合体）。

首先明确一下与现有 **C1–C12 约束** 的边界：建议将神经网络作为**编译期可选后端（如 `PolicyValueModel` Concept / `#ifdef USE_NNUE`）**接入——默认保留零依赖纯 MCTS 模式（遵守 C1），开启 `USE_NNUE` 后进入神经网络增强模式，同时**完全保持 C2–C12 的分层贝叶斯汤普森采样、无锁并行与渐近完备性不变**。

下面给出从 **C++ 引擎接入 → NNUE 增量推理架构 → 两种 Python 炼丹管线 → 量化导出与热更新** 的完整工程方案。

---

## 一、如何把神经网络（Policy + Value）无损接入 `PW-HBTS-MCTS`

标准 AlphaZero 用的是确定性 PUCT（$Q + c P \frac{\sqrt{N}}{1+n}$），而我们的引擎是**分层贝叶斯汤普森采样（HBTS）**，结合起来反而比 PUCT 更优雅：

### 1. Value 头 $V_\theta(s)$ 接入（替代启发式叶评估）
- 原先在叶子节点调用 `eval_board_tt(...)`，改为调用 NNUE 的价值输出 $V_\theta(s)$（仍保留我们已有的 85%+ 命中率 `Eval-TT` 缓存，直接把 NNUE 推理次数再砍 6~10 倍）。
- **多头输出（KataGo 风格，极大加速俄罗斯方块收敛）**：
  - 主头 $V_{\text{net}}(s)$：未来 $H$ 步折现净输出（$\text{Sent} + \alpha \cdot \text{Cancel}$）与胜率综合值；
  - 辅助头（训练期提供强梯度，推理期可按需融合）：胜率 $p_{\text{win}}$、未来 5 步预期攻击 $\hat{A}_5$、安全存活概率 $p_{\text{surv}}$。

### 2. Policy 先验 $P_\theta(a \mid s)$ 接入（三大挂载点）
1. **替代 `pick_best_heuristic` 的展开排序（最关键）**：  
   在 `fill_legal_actions` 和 `pick_untried` 中，用 $P_\theta(a \mid s)$ 从高到低排序动作，让 Progressive Widening 永远优先展开神经网络最看好的落点（含跨步 TSD/TST 屋檐、PC 布局）。
2. **先验信念锚定（融入 C4/C5 分层贝叶斯）**：  
   子节点创建时不再全部盲锚定到父均值 $\mu_{\text{parent}}$，而是带入 Policy 对数优势偏移：
   $$\mu_{0,a} = \mu_{\text{parent}} + \beta_p \cdot \ln\frac{P_\theta(a \mid s)}{\bar{P}_{\text{legal}}}$$
   同时保持 `n0` 在节点创建时固化（严守 C9），让真实搜索回报随着访问次数 $n_a$ 增长自然覆盖先验偏置。
3. **虚拟未展开单臂（Virtual Meta-Arm）加权**：  
   未展开动作剩余概率质量 $P_{\text{rem}} = 1 - \sum_{a \in \text{exp}} P_\theta(a \mid s)$ 越小，Meta-Arm 采样强度越大（收敛更快）；同时保留 C10 的 Anytime 探索底线 $\epsilon(n) = c/\sqrt{n+1}$，保证极罕见神之一手永不被先验彻底饿死。

---

## 二、Tetris 专用 NNUE 增量更新架构（微秒级 Action 评分提速）

### 1. 千万别踩的坑：为什么不能照搬国际象棋的 Raw-Cell NNUE？
国际象棋走一步只动 2~3 个格子；俄罗斯方块虽然落子只加 4 格，但**一旦消行或顶垃圾，整张棋盘会上下平移（导致几十个 `(x, y)` 比特同时翻转）**。如果直接按 200 个独立格子做输入，消行时增量更新就失效了。

### 2. 专为俄罗斯方块设计的 **Row-Decomposed NNUE（行分解增量累加器）**
利用俄罗斯方块一行只有 10 格（`row_mask ∈ [0, 1023]`，总共仅 1024 种行形态！）：

```
[输入特征分解]
  ├── (A) 棋盘行特征 (Row Features, 20 行):
  │       每行 r ∈ [0..19] 的 10-bit 掩码 row_mask ∈ [0..1023]
  │       查表: RowWeight[r][row_mask]  (或共享 PatternEmb[1024] + RowPosEmb[r])
  │       -> 压缩后每行就是一个 256 维 int16 向量！
  │
  └── (B) 局势上下文特征 (Context Features, 稀疏 ~12 个激活位):
          cur_piece(7) + hold_piece(8) + next_q[0..4](5×7=35)
          + b2b(2) + combo_bucket(8) + pending_garbage_bucket(10)
          + col_heights_diff(9×9) / cavity_count_bucket(8)

[累加器 Acc (256 × int16_t，仅 512 Bytes，常驻 L1 Cache / 寄存器)]
  Acc = Σ_{r=0..max_h} RowEmb[r][row_r]  +  Σ_{f ∈ active_ctx} CtxEmb[f]  +  Bias0
```

#### 为什么这玩意在 MCTS 节点里快到飞起？
- **无消行落子（占 ~70% 动作）**：方块只改动了 $1 \sim 4$ 行！增量更新只需：
  $$\text{Acc}_{\text{child}} = \text{Acc}_{\text{parent}} + \sum_{r \in \text{touched}} \big(\text{RowEmb}[r][\text{new}_r] - \text{RowEmb}[r][\text{old}_r]\big) + \Delta\text{Ctx}$$
  只需 **2~4 次 256×int16 的 SIMD 加减（ARM NEON `vaddq_s16` / x86 AVX2 `_mm256_add_epi16`）**，耗时 **~15 纳秒**！
- **消行落子（占 ~30% 动作）**：只需要刷新被消行 `y_min` 到 `max_h` 之间的少数几行（通常 3~8 行），耗时 **~35 纳秒**！

### 3. 极速后半段量化网络（Stockfish SFNNv5 风格）与 Action 评分头
```
Acc [256, int16]
   │
   ├── SCReLU (Squared Clipped ReLU: clamp(x, 0, 127)^2 >> 7)  -> [256, uint8]
   │
   ├── FC1 (256 -> 32, int8 权重, SIMD 点积) + CReLU           -> [32, uint8]
   │
   ├── FC2 (32 -> 32, int8 权重) + CReLU                       -> [32, uint8]
   │
   └── 双输出头 (int32 -> float):
         ├── Value Head  (32 -> 1): V(s')   局面综合价值
         └── Action Head (32 + ActionMeta(16) -> 1):  动作 Logit z(s, a)
```

- **Action 评分统一加速技巧（Post-State Scoring）**：  
  在俄罗斯方块里，每个合法落点 $a$ 都唯一对应一个落子后棋盘 $s'$（因为我们已经做了 `Canonical Footprint` 去重，且一个节点的合法动作只有 ~20–35 个）。  
  直接对父节点 `Acc_parent` 做 4 行增量得到 `Acc(s')`，顺手把动作元数据（`clear_lines, spin_type, b2b_hit, combo, use_hold`）拼进最后一层，**一次微秒级前向即可同时吐出该动作的 Policy Logit $z(s, a)$ 与落子后局面价值 $V(s')$**！
  - 在 8 核 ARM64（Termux NEON）上，评估完一个节点全部 25 个动作仅需 **~3–6 微秒**，零 Python 开销、零 GPU 通信延迟，完爆 LibTorch / ONNX Runtime！

---

## 三、两种 Python 炼丹训练管线（PyTorch）

强烈推荐采用 **“路线 B 录像监督冷启动 → 路线 A AlphaZero 自博弈突破人类上限”** 的两阶段组合拳（这也是 AlphaGo / KataGo 最省算力、最稳的范式；当然两者也可以完全独立跑）。

### 路线 B：玩家/顶尖机器人录像监督学习（Imitation Learning）

#### 1. 样本数据结构（由 C++ 解析器预处理为内存映射 `.npy` / `.bin`）
每条样本记录：
- **输入状态**：`rows[20]`（或 `cols[10]`）、`cur`, `hold`, `next[0..4]`, `b2b`, `combo`, `pending_garbage`；
- **合法动作集合**：用我们的 `TetrisVersusEnv` 重新跑一遍 SRS BFS + `Canonical Footprint` 去重，得到该状态下所有合法落点 $\{a_1, \dots, a_K\}$ 及每个落点对应的后继盘面特征 $\Delta(a_k)$；
- **标签**：
  - 策略标签 $a^*$：玩家实际落点匹配到的 Canonical 动作下标；
  - 价值标签 $G_t$：从录像往后看 $H=15$ 步的真实折现净输出：
    $$G_t = \sum_{k=0}^{15} 0.92^k \cdot (\text{sent}_{t+k} + 0.8 \cdot \text{cancel}_{t+k}) + \lambda_w \cdot \text{MatchResult}$$

#### 2. 关键数据清洗：自动剔除 Misdrop（“misdrop 就不要来了”）
人类高玩录像里也有 3%–8% 的手滑误操作，不洗干净会把网络带偏。建议建一套**三级自动 Misdrop 过滤器**（直接用我们现有的 C++ `PW-HBTS-MCTS` 当质检裁判）：
1. **死洞突增过滤**：若某步产生了 $\ge 1$ 个新封闭死洞（`cavities` 增加），但同局面存在 0 死洞落点，且玩家在**接下来 4 手内没有在此位置打出 T-Spin / Donation / PC** → 判定为误触，剔除该步（但保留后续“救火下挖”的精彩步骤！）；
2. **裁判价值断崖过滤**：用现有 C++ 引擎（Budget=400）给录像当前步打分，若 $V_{\text{mcts}}(a_{\text{player}}) - \max_a V_{\text{mcts}}(a) < -\Delta_{\text{misdrop}}$（例如直跌超过 2.5 个 TSD 的估值），且后续 5 手内无高额反杀 → 判定为 Misdrop 剔除；
3. **误切 Hold / 堆死自爆过滤**：开局前 20 手高度突刺或终局前 5 手慌乱乱堆的样本一律降权或丢弃。

#### 3. 损失函数与训练技巧
- **Masked Listwise Cross-Entropy（仅在合法动作上算 Softmax）**：
  $$\mathcal{L}_{\text{policy}} = -\log \frac{\exp(z_\theta(s, a^*))}{\sum_{k=1}^{K} \exp(z_\theta(s, a_k))}$$
  配合 `label_smoothing = 0.03` 防止先验过尖导致 MCTS 失去探索弹性；
- **价值损失**：Smooth L1 (Huber) Loss 拟合归一化后的 $G_t$；
- **左右镜像数据增强（免费翻倍数据！）**：  
  俄罗斯方块棋盘水平翻转（`col -> 9 - col`）同时做对称块互换（`L ↔ J`、`S ↔ Z`、`T/I/O` 水平镜像），直接把高质量录像样本量翻倍且消除左右偏置！

---

### 路线 A：AlphaZero 风格自博弈强化学习（无师自通 / 超越人类）

俄罗斯方块不像围棋只有终局 0/1 胜负，直接套纯胜负信号会因为 7-Bag 随机性方差过大而学极慢。必须用 **C++ 生成数据 + Python 训练 + 多目标 Dense Reward** 的闭环：

```
  ┌──────────────────────────┐        二进制样本池 (.bin)        ┌──────────────────────────┐
  │  C++ PW-HBTS-MCTS 集群    │ ──────────────────────────────> │  Python PyTorch 炼丹机    │
  │  (8线程无锁自博弈 + 6C炼狱) │ <────────────────────────────── │  (QAT量化感知训练 + EMA)   │
  └──────────────────────────┘      最新权重 model_vN.nnue       └──────────────────────────┘
```

#### 1. 自博弈数据生成设计（直接复用我们的 Stage 6B + 6C！）
- **50% 对局跑 Stage 6B 镜像 1v1**（学对抗节奏、抢先手、B2B 压制与 Cancel）；
- **30% 对局跑 Stage 6C 乱洞自攻炼狱**（强迫学极限乱洞 Combo + Downstack + 乱洞 T-Spin，杜绝过拟合顺风局！）；
- **20% 对局跑空盘高攻循环**（学多步 PC 与 TST 塔）。
- **根节点探索策略**：前 15 手对 MCTS 访问分布使用较高温度 $\tau = 1.0$ 采样落子，15 手后 $\tau = 0.25$；并保留我们 C10 的 Anytime 探索底线。

#### 2. 训练目标（解决稀疏胜负方差）
- **Policy 目标 $\pi_{\text{target}}$**：MCTS 根节点的访问概率分布 $\pi_a = \frac{N(s, a)}{\sum_b N(s, b)}$（用 KL 散度 / 交叉熵拟合）；
- **Value 目标（KataGo 风格混合 TD-λ + 终局胜负）**：
  $$z_t = (1 - \alpha) \cdot \text{WinLoss}(T) \cdot \gamma^{T-t} + \alpha \cdot \tanh\!\left(\frac{G_t^{\text{NetAtk}}}{C}\right)$$
  这样哪怕在 300 回合长拉锯战里，每一手 T2 / T3 / PC / Cancel 都能给 Value 头提供**清晰、低方差的实时梯度**，而终局胜负项确保 AI 不会贪小失大。

#### 3. 防止退化与 4-Wide 过拟合的“三关门控验收（Gating）”
每炼出新权重 `candidate.nnue`，自动在 C++ 端与当前冠军 `best.nnue` 跑门控赛，**三项全过才晋升替换**：
1. 1v1 镜像对决 100 局（同 7-Bag 种子交换先后手），胜率 $\ge 55\%$；
2. 150 块空盘 Sprint：`APP` 不退步且 `B2B_Share >= 70%`；
3. 乱洞自攻炼狱（Stage 6C）：存活率与乱洞 T-Spin 占比达标。

---

## 四、Quantization-Aware Training (QAT) 与极简 `.nnue` C++ 接入接口

为了让 PyTorch 炼出来的模型**零损失直接跑在 C++ int16/int8 引擎上**：

1. **Python 端量化感知训练（只需 10 行代码）**：
   - 第一层后强制使用 `x = torch.clamp(x, 0.0, 1.0); x = x * x`（对应 C++ `SCReLU`）；
   - 隐藏层权重每步训练后做 `w.clamp_(-1.98, 1.98)`（对应 `int8` 缩放因子 `64`）；
   - 导出脚本把 `RowEmb` 乘 `127` 四舍五入为 `int16_t`，`FC1/FC2` 乘 `64` 转为 `int8_t`，直接 `struct.pack` 写成单个几百 KB 的 `model.nnue` 二进制文件。
2. **C++ 端核心接口规划（无缝挂进现有 `TetrisVersusEnv`）**：
   ```cpp
   struct NNUEAccumulator {
       alignas(32) std::array<std::int16_t, 256> v{};
       // 仅针对改动行做增量更新 (无消行仅 2~4 次向量加减!)
       void apply_row_delta(int row, std::uint16_t old_mask, std::uint16_t new_mask, const NNUEWeights& w) noexcept;
       void apply_ctx_delta(int old_feat, int new_feat, const NNUEWeights& w) noexcept;
   };

   struct EvalResult {
       double value;      // 替代 eval_board_tt 的局面估值
       float  policy_logit; // 替代 quick_eval_action 的先验排序分
   };
   ```
   - 在 `TetrisVersusEnv` 中每个节点持有一个 `NNUEAccumulator acc_`（512 字节）；
   - 在 `MCTSEngine::expand` 时直接由父节点的 `acc_` 做增量更新得到子节点的 `acc_`，完全无需全盘重算；
   - 手机 ARM64（Termux）编译加上 `-O3 -march=native`，GCC/Clang 会把 `alignas(32)` 的 256 维 `int16` 累加与 `int8` 点积自动向量化成 **ARM NEON / SVE（或桌面 AVX2）指令**。

---

