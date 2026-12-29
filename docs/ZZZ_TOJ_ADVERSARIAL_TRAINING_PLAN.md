# TetrisBot 纯 PW-HBTS 对抗训练与 AlphaZero 自我螺旋飞升计划

> **第一铁律（已写入 `RULES.md` RULE-12）**：
> 必须永远保持**纯 `PW-HBTS`（Progressive Widening Hierarchical Bayesian Thompson Sampling）+ AVX2 稀疏 NNUE v2** 架构，绝不引入 Beam Search 等非 HBTS 搜索。这是根基，不可动摇。

---

## 1. 总体目标与核心哲学

打造一套**通宵无人值守、低方差平滑收敛、可自动跨阶段跃迁**的对抗强化学习与自我博弈系统：

1. **阶段 1（Survival Endurance · 抗压生存爬坡）**：
   - 将 `misamino_fix/zzz_toj_v08.dll` 直接接入回合制（`turnbase=1`）无头并行对抗训练框架。
   - **早期不盲追稀疏二值胜率（0% 胜率下无梯度且噪声极大）**，而以**平均坚持块数（`surv_pcs`）与下四分位坚持块数（`p25_pcs`）**为核心引导信号——每一次干净下挖、有效抵消与高效率反打都会稳定推高生存块数，彻底消除噪声波动。
   - 同步利用**双重信号**加速破冰：
     - **己方纯 `PW-HBTS` 对抗轨迹**（价值头 + 策略头 RL 回填）；
     - **对手公开棋步示范（Opponent Trajectory Imitation）**：仅观察对战棋盘上 `zzz_toj_v08.dll` 实际落子（严禁任何内存读写或逆向篡改，完全公平），在其高胜率/高效率回合采集合法落点对比组，快速向 NNUE 注入顶级 TOJ 布局、B2B 保链、高 APL 与抗压下挖先验。
2. **阶段 2（Boss Convergence · 稳定击败并超越 `zzz_toj_v08.dll`）**：
   - 在与 `misamino.ini` 完全对齐的回合制 1v1 TOJ 规则下（`turnbase=1`, `GarbageStyle=0`, `GarbageCancel=1`, `GarbageBuffer=1`, `GarbageBlocking=1`, `combo_table_style=1`, 单线程公平算力），实现**连续多轮稳定击败并超越 `zzz_toj_v08.dll`（20 局对称种子胜率 >= 60%，且 APP/APL 全面反超）**。
   - 并在真实 `misamino_V1.4.5.exe` 宿主的只读遥测对战中交叉验证，确保无头竞技场与真机实战 100% 对齐。
3. **阶段 3（AlphaZero Spiral Ascension · 自我螺旋飞升探索极限）**：
   - 一旦 `champ.nnue` 连续 2 轮稳定通关 Boss 门禁（`WR vs ZZZ >= 60%`），训练总控**自动无缝切换进入 AlphaZero 自我博弈螺旋阶段**：
     - **80% 当前冠军 `champ_v{K}` 纯 `PW-HBTS` 左右互搏 1v1**（根探索多样性 + 纯胜负/净攻势/生存回报）+ **20% `zzz_toj_v08.dll` 锚点局**（严防灾难性遗忘）；
     - 每轮新训 `cand.nnue` 与 `champ_v{K}.nnue` 进行 **20 局对称先/后手互换擂台赛** + **10 局 `zzz_toj_v08.dll` 锚点回归验证**；
     - 满足 `WR vs champ >= 55%` 且 `WR vs ZZZ >= 60%` 即晋升为 `champ_v{K+1}`，历史冠军归档至 `runs/hall_of_fame/`，以 **`zzz_toj_v08.dll L8 = 2000 Elo`** 为锚点持续追踪相对 Elo 攀升曲线，探索纯 `PW-HBTS + NNUE` 的真正棋力天花板！

---

## 2. 系统架构设计

```mermaid
flowchart LR
    subgraph Host64["x64 C++23 引擎与训练框架 (bot_experiment.exe)"]
        HBTS["纯 PW-HBTS + AVX2 NNUE v2\n(TreeContext / Bellman-Thompson / PV-Plunge)"]
        ARENA["Headless Turn-Based TOJ Arena\n(严格对齐 misamino.ini 规则)"]
        TDAT["线程安全 TDAT Writer\n(己方 RL 轨迹 + ZZZ 示范轨迹)"]
    end

    subgraph Worker32["32-bit 轻量无头宿主池 (zzz_worker_x86.exe × N)"]
        DLL["misamino_fix/zzz_toj_v08.dll\n(标准 MisaMino v2 TetrisAI 接口)"]
    end

    subgraph GPU["RTX 4060 训练与闭环总控 (train-loop.py)"]
        TR["train-nnue.py\n(EMA + SGDR + Decoupled LR + 局部最优逃逸)"]
        GATE["三阶段自动晋级状态机\nStage 1 Survival -> Stage 2 Boss -> Stage 3 AlphaZero"]
        UI["Shadcn Live Console\n(实时 1v1 战场 + Surv/WR/Elo 曲线)"]
    end

    HBTS <--> ARENA
    ARENA <== "匿名二进制管道 (<30 us)" ==> Worker32
    Worker32 <--> DLL
    ARENA --> TDAT
    TDAT --> TR
    TR --> GATE
    GATE -->|"更新 champ.nnue"| HBTS
    GATE --> UI
```

### 2.1 为什么采用 32-bit `zzz_worker_x86.exe` 无头进程池？

| 对比维度 | Allegro GUI (`misamino_V1.4.5.exe`) | 32-bit 无头 Worker 池 (`zzz_worker_x86.exe × N`) |
|---|---|---|
| 吞吐量 | ~4 局/分钟（60fps 渲染 + 单局串行） | **25~80 局/分钟**（多进程并行，零渲染延迟，通宵 10,000+ 局） |
| 规则一致性 | 基准宿主 | 100% 复现 `turnbase=1 / GarbageStyle=0 / Cancel / Buffer / Blocking / TOJ Combo` |
| 公平性与合法性 | 原生加载 `zzz_toj_v08.dll` | 原生 `LoadLibraryA` 加载同一 `zzz_toj_v08.dll`，零篡改/零读内存 |
| 进程安全 | 依赖窗口消息 | 匿名管道 EOF 自动退出，无孤儿进程泄漏 |
| CPU 控制 | 不可控 | `BELOW_NORMAL` 优先级 + `--cpu-pct 50` 严格限核，宿主机流畅可用 |

### 2.2 `zzz_worker_x86.exe` 二进制协议与物理路径还原

- 复用已验证的 `MisaRpcReq` (200 B) / `MisaRpcResp` (264 B) 匿名二进制管道协议：
  - 启动参数：`zzz_worker_x86.exe --dll <path_to_zzz_toj_v08.dll>`
  - 命令：`cmd=0` 查询 `AIName(level)`；`cmd=1` 调用 `TetrisAI(...)` 并返回动作串；`cmd=2` 优雅退出。
  - `comboTable` 传入标准 TOJ 表：`{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, -1 }`。
- 在 x64 `HeadlessArena` 中对 `zzz_toj_v08.dll` 返回的 MisaMino 动作串（`v` Hold、`l/L` 左移/DAS左、`r/R` 右移/DAS右、`d/D` 软降/落底、`z` 逆时针、`c` 顺时针、**`x` 180° 旋转**、`V` 硬降锁块并立即截断尾部脏字符）执行**严格 SRS + 完整 4 朝向 MisaMino/TOJ 180° 踢墙表 `k180[4][6][2]` 物理仿真**，任何未识别字符或非法落点一律 `zzz_err++` 并拒绝注入示范池（实测 4,600+ 步 `zzz_err = 0`）。

### 2.3 规则 100% 对齐清单（对标 `misamino_fix/misamino.ini`）

- 棋盘：`10 × 40`（底部 20 行可视，`dySpawn = -18`，出生底行 `y = 20`，动态危急线 `H16 = spawn_y - 4`）。
- 7-Bag 序列：对称双局评估时，每组种子 `s` 连打 2 局（局 A：P1=我方先手, P2=对手；局 B：先/后手互换），每局双方共享相同或独立合法 7-Bag，彻底消除随机队列运气波动。
- 回合制 (`turnbase=1`)：每回合双方各落 1 块，先手方完成攻击后挂起至对手待涨缓冲（`GarbageBuffer=1`）。
- 垃圾机制：
  - `GarbageCancel=1`：攻击优先抵消己方 `upAtt`，剩余部分发给对手；
  - `GarbageBlocking=1`：只要本手消行（`clear > 0`），阻止本回合剩余待涨垃圾顶起；本手未消行（`clear == 0`）则触发待涨垃圾顶起（单次最多 8 行）；
  - `GarbageStyle=0`：同一波垃圾共享同一洁净单井，波与波之间以 70% 概率切换井列；
  - TOJ 攻击表：1L=0, 2L=1, 3L=2, 4L=4, T0/Mini=0(2L=1), T1=2, T2=4, T3=6, B2B=+1, PC=+10, Combo=`{0,0,1,1,2,2,3,3,4,4,4,5}`。

---

## 3. 纯 PW-HBTS + NNUE 深度协同与尺度统一

1. **紧凑极速 AVX2 NNUE v2 (`128-32-32`) + PV-Plunge Solver `PW-HBTS`**：
   - 将网络尺寸精简至 **`H1=128, H2=32, H3=32`**（保留完整 20 逐行 + 32 纵向结构 + 15 对局上下文）：
     - 模型体积 **`5.13 MB`**（`row_emb` 常驻 L3、`ctx_emb` 131 KB 常驻 L2、`w1_p+w2_p` 5 KB 常驻 L1d）；
     - `H1=128` 全部装入 **8 个 AVX2 YMM 寄存器**单趟流式累加 SCReLU + 预计算 `(no_hold / hold)` 7 维队列上下文累加器（消除 60×7=420 次重复嵌入加法）；
     - 实测 100ms 单线程纯 `PW-HBTS` 基准（`--mode bench100`）：单次 `eval()` 仅 **`177.1 ns`（`5.65 M evals/s`）**，100ms 完成 **`4,862 sims`**（`48,431 NPS` + `4,246` 继承节点，**反超纯 C++ 启发式 `4,682 sims`**，相对 `512-64-64` 的 `1,616 sims` 提速 **3.01×**！）。
   - **严格 1:1 绝对价值尺度对齐**：
     - `TDAT` 中 `val_tgt = clamp(val_abs / 10.0, -5.0, 5.0)`；
     - `TetrisEnv` 中 `nn_v = full_nnue->eval(...).value * 10.0`，直接与 `/100` 尺度的动作分 `acc` 同量纲融合，彻底消灭旧版 `2.5` 截断饱和与相对零点错位问题。
2. **对抗回放数据配方（TDAT 64B 零格式改动，完全兼容 RTX 4060 训练管线）**：
   - **己方纯 `PW-HBTS` 决策组**：
     - 策略标签：`visits^1.35` 锐化分布 + OOD 负样本（`pol = 0.0`）；
     - 价值标签（低方差生存优先 + 胜负塑形）：
       $$G_t = r_t + \gamma G_{t+1}, \quad \gamma = 0.94$$
       - 即时步奖励 $r_t$：
         - 生存奖励 `+0.25`（鼓励每一步干净存活、严控高空造洞）；
         - 攻防效率：`+1.0 * sent + 1.15 * canceled + 1.2 * b2b_hit + 2.5 * t2 + 6.5 * t3 + 1.4 * tetris + 6.0 * pc`；
         - 节奏纪律：低中盘面干净态断 B2B `-1.2`、新造洞 `-0.45 * Δholes`、填洞 `+0.35 * (-Δholes)`、浪费 T `-0.7`；
       - 终局回报 $G_T$（分阶段防“贪分不补刀”机制）：
         - **Stage 1 & Stage 2（vs `ZZZ L8`，`kill_focus = false`）**：
           - **胜（对手顶死）**：**`+18.0`**（严格高于单发 T3 `+13.7`）；
           - **平/达上限存活**：`+4.0 + 0.4 * (net_self - net_opp)`（截断于 `[-4, +12]`）；
           - **负（己方顶死）**：`-14.0 + 5.0 * tanh((pcs - 80) / 90)`（保留平滑生存块数上升梯度）。
         - **Stage 3（AlphaZero 左右互搏，`kill_focus = true`）**：
           - 中间过程奖励统一衰减至 **`0.25×`**（单发 T3 约 `+3.6`，保留优雅决胜的 tie-break，绝不诱发“贪大招浪输”）；
           - **胜（击杀对手）**：**`+32.0`**（超过单发 T3 收益 **9 倍**！）；
           - **负（被击杀）**：**`-32.0 + 3.0 * tanh((pcs - 100) / 100)`**。
   - **对手 `zzz_toj_v08.dll` 示范组（Stage 1 & Stage 2 注入）**：
     - 仅在 `zzz_toj_v08.dll` 获胜的回合、且其实际落点属于合法枚举集时，将该步所有合法候选构造成一个 `group`：
       - ZZZ 实际落点：`pol = 0.85`，`val_tgt` 绑定该局 ZZZ 的真实折扣胜局回报 $G_t^{\text{opp}}$；
       - 同盘面其余 Top-11 候选：`pol = 0.15 / 11`，`val_tgt` 按相对启发式差距锚定。
     - 效果：在完全不依赖任何外部权重的前提下，让 NNUE 仅用数轮通宵训练就能吸收 `zzz_toj_v08.dll` 的高 APL、B2B 节奏、T2/T3 构筑与抗压下挖直觉，再经纯 `PW-HBTS` 的 7 层前瞻与 AlphaZero 自博弈完成全面反超！

---

## 4. 三阶段自动演进状态机与晋级门禁

### 4.1 状态流转

```mermaid
stateDiagram-v2
    [*] --> STAGE1_SURVIVAL: 启动 / 冷启动 (vs ZZZ L8)
    STAGE1_SURVIVAL --> STAGE2_BEAT_ZZZ: (surv_pcs >= 185 且 p25_pcs >= 115) 或 wr_zzz >= 30%
    STAGE2_BEAT_ZZZ --> STAGE3_ALPHAZERO: 连续 2 轮 wr_zzz >= 60% 且 apl >= 1.35
    STAGE3_ALPHAZERO --> STAGE3_ALPHAZERO: 新代 vs champ >= 55% 且 vs ZZZ >= 60% -> Elo++ 归档 Hall of Fame
    STAGE3_ALPHAZERO --> STAGE2_BEAT_ZZZ: 若锚点回归 wr_zzz < 50% 自动回防加训
```

### 4.2 各阶段采样配方、晋级指标与防退化机制

| 阶段 | 采样配方（Track 2 CPU Producer） | 评估擂台（Track 3 Async Evaluator） | Champion 晋升判据（低方差） |
|---|---|---|---|
| **Stage 1: Survival** | 75% `PW-HBTS` vs `ZZZ`（含 ZZZ 胜局示范组）+ 25% 纯净 T2/T3/PC 专项局 | 16~20 局对称 1v1 vs `ZZZ L8`（记录 `surv_pcs`, `p25_pcs`, `wr`, `app`, `apl`, `cancel`） | **生存优先综合分**：`0.65 * surv_pcs + 0.35 * p25_pcs + 260 * wr + 40 * app + 25 * apl`（显著压低单局偶然波动！） |
| **Stage 2: Beat ZZZ** | 70% `champ.nnue` `PW-HBTS` vs `ZZZ L8` + 15% ZZZ 示范 + 15% 自博弈 | 20 局对称 1v1 vs `ZZZ L8`（同 `misamino.ini` 参数，单线程 `budget/ms` 公平对抗） | 优先 `wr_zzz` 突破 **60%** + `surv_pcs` 稳健 + `apl >= 1.30`；连续 2 轮达标晋级 Stage 3 |
| **Stage 3: AlphaZero Spiral** | 80% `champ_v{K}` 纯 `PW-HBTS` 左右互搏 1v1 + 20% `ZZZ L8` 防遗忘锚点 | **20 局对称 1v1 `cand` vs `champ_v{K}`** + **10 局 `cand` vs `ZZZ L8` 锚点回归** | **`wr_champ >= 55%` 且 `wr_zzz >= 60%`** -> 晋升 `champ_v{K+1}`、归档 `runs/hall_of_fame/`、更新 **Elo** |

### 4.3 停滞逃逸与防崩溃保障

- **自动跳出局部最优**：连续 2 轮未刷新最优分触发 `perturb`（`row_res *= 0.45` + 温和噪声 + SGDR 重启）；连续 4 轮停滞触发 `fresh` 全窗口重铸。
- **动态预算加速**：训练采样期使用 `budget = 400~600`（配合 PV-Plunge 满 7 层求解，高吞吐产生海量深层战术样本）；正式评估擂台采用 `ms = 100`（严格对齐 `ZZZ L8` 100 ms/步）或等效高预算，确保评估与真机 `misamino_V1.4.5.exe` 一致。
- **资源限流**：严格保持 `--cpu-pct 50` 与 `BELOW_NORMAL` 进程优先级；GPU 训练独享 RTX 4060（约 85–95% 利用率，单轮训练仅 ~15–25 秒）。

---

## 5. 工程落地清单

1. **`RULES.md`**：新增 `RULE-12` 锁定纯 `PW-HBTS` 根基。
2. **`src/bridge/zzz_worker_x86.cpp` + `CMakeLists.txt`**：构建 32-bit `bin-x86/Release/zzz_worker_x86.exe`，通过标准 `TetrisAI` 接口无头托管 `zzz_toj_v08.dll`。
3. **`src/tetris/tetrisCore.h`**：
   - 将 Full-NNUE 模式同样接入确定性视界 7 层 + PV-Plunge + 1:1 尺度对齐（`nn_v = value * 10.0`），确保纯 `PW-HBTS + NNUE` 发挥极致单线程算力。
4. **`test/exp/bot_experiment.cpp`**：
   - 新增通用 32-bit DLL Worker 客户端 `ZzzDllClient` 与精确 MisaMino 动作串 SRS 执行器；
   - 新增 `--mode zzz-gen`（并行对抗 `zzz_toj_v08.dll` 采样，支持 `--imitate-zzz` 采集 ZZZ 胜局示范组 + 己方纯 `PW-HBTS` 轨迹）；
   - 新增 `--mode zzz-eval`（对称种子并行 1v1 评测 vs `zzz_toj_v08.dll`，输出 `ZZZ_EVAL_SUMMARY` 包含 `wr`, `surv_pcs`, `p25_pcs`, `app`, `opp_app`, `apl`, `opp_apl`, `t2_100`, `t3_100`, `b2b`, `cancel`, `elo_est`，并实时推送 `live.jsonl` 供前端观看）；
   - 新增 `--mode sp-gen`（AlphaZero 纯 `PW-HBTS` 左右互搏 1v1 采样）与 `--mode sp-arena`（`--nnue cand.nnue --opp-nnue champ.nnue` 20 局对称 1v1 擂台赛，输出 `ARENA_SUMMARY`）。
5. **`tools/train-loop.py` + `tools/live-dashboard.py` + `tools/dashboard.html`**：
   - 支持 `--arena-mode zzz` 启动三阶段自动演进总控（Stage 1 Survival → Stage 2 Beat ZZZ → Stage 3 AlphaZero Spiral + `runs/hall_of_fame/` + Elo 追踪）；
   - 前端 Shadcn 看板升级：新增阶段徽章、`Surv Pcs / Win% vs ZZZ / Win% vs Champ / Elo` 专属曲线标签与门禁卡片，保持 3 列等高极简美学与移动端边缘渐隐遮罩。
6. **端到端验证与通宵启航**：
   - 校验 `ALL_BOM_OK` + `unit_tests` 100% 通过；
   - 实测 `zzz_worker_x86.exe` + `bot_experiment --mode zzz-eval` 验证规则与统计和 `misamino_V1.4.5.exe` 一致；
   - 停掉旧版单人训练任务，以 `--cpu-pct 50 --arena-mode zzz` 正式拉起通宵对抗炼丹与升级版前端看板，并同步汇报首轮实测基线！
