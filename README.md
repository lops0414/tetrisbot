# TetrisBot

C++23 **全模块化**（`import std;` + 5 个模块分区）的俄罗斯方块 AI，**严格锁定 100% 纯 PW-HBTS 搜索架构**（渐进加宽 / 分层贝叶斯 / 汤普森采样，RULE-12 禁用 Beam Search 与 Alpha-Beta），配备：

- **128-32-32 AVX2 SIMD Residual NNUE**（`Tetris:NNUE`）与零重复两阶段快速重排
- **双轨 Bellman 跨深度公平评估**（累计动作分 `acc` 与叶节点地形分 `terrain` 严格解耦）
- **精确迭代复合 T-Slot 检测**（DT / BT / C-Spin / STSD / Imperial Cross）与收敛性软门控
- **反浮空架桥 / 反深洞 / 洁净 TOJ 垃圾井保护**、非 T-Spin 软降惩罚（不硬剪枝）、动态危急高度（`spawn_y - 4`）
- **三阶段对抗进化管线**：`STAGE1_SURVIVAL`（抗压生存 + DAgger + ZZZ 宗师镜像）→ `STAGE2_BEAT_ZZZ`（击败 `zzz_toj_v08.dll` L8）→ `STAGE3_ALPHAZERO`（PFSP 名人堂联赛自博弈飞升）
- **单调不退化门禁棘轮**（`tools/gate_ratchet.py`）+ 近端信任域 L2 锚点正则（`--anchor-ckpt`）：已达标变绿的门禁永久锁定，退化候选直接硬拒
- **零依赖极简实时看板**（Vanilla JS + Shadcn UI 风格，支持移动端与深/浅主题切换，局域网可访问）

### 相关文档

- 工程规则：[RULES.md](RULES.md)（**改代码前必读**）
- Agent 入口：[AGENTS.md](AGENTS.md)
- ZZZ 对抗训练计划：[docs/ZZZ_TOJ_ADVERSARIAL_TRAINING_PLAN.md](docs/ZZZ_TOJ_ADVERSARIAL_TRAINING_PLAN.md)
- 网络设计：[docs/TRAIN-NETWORK-DESIGN.md](docs/TRAIN-NETWORK-DESIGN.md)
- 落点枚举基准：[docs/PLACEMENT-BENCH.md](docs/PLACEMENT-BENCH.md)
- 搜索诊断报告：[DIAGNOSIS.md](DIAGNOSIS.md)
- 交接文档：[docs/HANDOFF.md](docs/HANDOFF.md)

---

## 项目组织

```text
tetrisbot/
├─ CMakeLists.txt                       构建入口（x64 主目标 + Win32 MisaMino/ZZZ 桥接）
├─ cmake/Rules.cmake                    add_module_units / source_group_by_dir / /utf-8
├─ RULES.md  AGENTS.md                  硬性工程约束 / Agent 入口
├─ docs/                                计划、网络设计、基准与交接文档
├─ ref/                                 只读参考实现（不参与构建）
├─ 3rdparty/
│  └─ traits.h                          模块 traits（编译期 / 模板元编程）
├─ deps/
│  ├─ cluster-utils/                    只读 C++23 模块工具库（aver/console/concurrency/property 等）
│  └─ fatal_trap.hpp                    Windows 崩溃/断言钩子
├─ src/
│  ├─ bot.cpp                           bot_demo 主程序
│  ├─ dllmain.cpp                       x64 桥接 DLL（tetris_ai.dll）
│  ├─ bridge/
│  │  ├─ misamino_server.cpp            x64 本地 IPC 服务（tetris_ai_server.exe）
│  │  ├─ misamino_bridge_x86.cpp        Win32 MisaMino 桥接 DLL（bin-x86/Release/tetris_ai.dll）
│  │  └─ zzz_worker_x86.cpp             Win32 无头 Worker（托管 zzz_toj_v08.dll）
│  └─ tetris/
│     ├─ tetris.h                       主模块 Tetris（重导出 5 个分区）
│     ├─ tetrisBase.h/.cpp              Tetris:Base  竖板列位棋盘 / 统一 SRS / 位并行落点枚举
│     ├─ tetrisNNUE.h                   Tetris:NNUE  AVX2 SIMD 128-32-32 推理与 TDAT 写入
│     ├─ tetrisEval.h                   Tetris:Eval  双轨启发式评估 / 地形特征 / T-Slot 扫描 / 评估 TT
│     ├─ tetrisCore.h                   Tetris:Core  PW-HBTS 搜索树 / Env / 调度器
│     └─ tetrisGame.h/.cpp              Tetris:Game  7-Bag / Hold / 录制 / 游戏状态机
├─ test/
│  ├─ unit/
│  │  ├─ test_tetris.cpp                C++ 单元测试（含 H16 下挖、反架桥、双轨公平、软降等）
│  │  ├─ test_gate_ratchet.py           单调门禁棘轮单测（6 项）
│  │  └─ test_hall_of_fame.py           Stage 3 PFSP 名人堂单测（5 项）
│  └─ exp/
│     ├─ bot_experiment.cpp             对抗采样（zzz-gen/sp-gen）与对称评测（zzz-eval/sp-arena）
│     ├─ placement_bench.cpp            落点枚举基准
│     └─ ref_bench.cpp                  参考实现 oracle 基准
├─ tools/
│  ├─ train-loop.py                     三轨零等待 GPU 饱和对抗进化主循环
│  ├─ train-nnue.py                     PyTorch NNUE v2 训练（SGDR + EMA + 信任域锚点正则）
│  ├─ gate_ratchet.py                   统一门禁判定与冠军单调棘轮锁定
│  ├─ hall_of_fame.py                   Stage 3 PFSP 名人堂名册、Elo 锚定与热插拔 Boss
│  ├─ live-dashboard.py                 零依赖 HTTP/SSE 实时看板后端（支持局域网与 GPU 遥测）
│  ├─ dashboard.html                    极简 Shadcn UI 前端（原生 DPI 方形棋盘 + 逐 Move SSE）
│  ├─ train-targets.json                门禁目标配置
│  └─ misamino-stats.py                 MisaMino 统计辅助脚本（只读）
├─ runs/                                训练产物、数据池、模型与状态（.gitignore 忽略）
└─ misamino_fix/                        本地 MisaMino 与 zzz_toj_v08.dll 目录（.gitignore 忽略）
```

模块依赖方向（单向，禁止回指）：

```text
utils.*  ←  traits  ←  Tetris:Base  ←  Tetris:NNUE  ←  Tetris:Eval  ←  Tetris:Core / Tetris:Game  ←  Tetris  ←  bot_demo / unit_tests / bot_experiment
```

---

## 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11 x64 |
| 编译器 | MSVC 19.52+ / VS 2026（支持 C++23 `import std;`） |
| 构建工具 | CMake ≥ 4.0，生成器 `Visual Studio 18 2026` |
| 训练环境 | Python 3.12（`torch`、`numpy`），推荐 NVIDIA GPU（CUDA） |

---

## 构建与测试

```powershell
# 1) 配置并编译 x64 Release 主目标（bot_demo / unit_tests / bot_experiment / tetris_ai_server / tetris_ai）
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target bot_demo bot_experiment unit_tests tetris_ai_server tetris_ai

# 若使用本地 misamino_fix/，同步 IPC 服务端
Copy-Item bin\Release\tetris_ai_server.exe misamino_fix\tetris_ai_server.exe -Force

# 2) 配置并编译 Win32 Release 桥接目标（zzz_worker_x86.exe 托管 zzz_toj_v08.dll）
cmake -S . -B build-x86 -G "Visual Studio 18 2026" -A Win32 -DTETRIS_RUNTIME_OUTPUT_DIR=bin-x86
cmake --build build-x86 --config Release

# 3) 运行全部单元测试（C++ + Python）
ctest --test-dir build -C Release --output-on-failure
py -3.12 test\unit\test_gate_ratchet.py
py -3.12 test\unit\test_hall_of_fame.py
```

---

## 训练运维指南（开启 / 暂停关机 / 次日恢复）

### 双击脚本一键操作（推荐）

仓库 [`scripts/`](scripts/) 目录提供了双击即用的 Windows 脚本：

| 脚本 | 作用 |
|---|---|
| [`scripts/start_train.bat`](scripts/start_train.bat) | **日常一键启动 / 次日续训**（默认 `--cpu-pct 50`，自带防重复启动检查，同时拉起看板与训练窗口） |
| [`scripts/start_train_overnight.bat`](scripts/start_train_overnight.bat) | **夜间无人挂机高算力启动 / 续训**（`--cpu-pct 85`） |
| [`scripts/pause_train.bat`](scripts/pause_train.bat) | **关机前一键安全暂停**（停止训练/看板/所有子 worker、清理 `.tmp_*` 残留临时分片、校验 `ORPHAN_ZZZ_WORKERS=0` 并打印当前已保存进度） |

> 如果想手动用命令行执行，参考下方步骤。

### 1. 开启训练与实时看板

打开**两个** PowerShell 终端（仓库根目录）：

**终端 1：启动实时看板**
```powershell
py -3.12 tools\live-dashboard.py --host 0.0.0.0 --port 8765 --run-dir runs --live runs\live.jsonl
```
- 本机访问：`http://127.0.0.1:8765/`
- 手机/局域网访问：`http://<本机局域网IP>:8765/`（启动日志会直接打印具体地址）

**终端 2：启动（或恢复）三阶段对抗训练**
```powershell
py -3.12 tools\train-loop.py --arena-mode zzz --cpu-pct 50 --replay-window 16 --rounds 240 --gen-games 24 --gen-pieces 320 --gen-budget 450 --eval-games 20 --eval-ms 100 --epochs 32 --batch-groups 2048 --run-dir runs
```
- `--cpu-pct 50`：默认限制最多占用 50% CPU 线程并设为 `BELOW_NORMAL` 优先级，边玩/边办公不卡顿；晚上无人使用电脑可调至 `--cpu-pct 85`。
- `--eval-games 20 --eval-ms 100`：与 `zzz_toj_v08.dll` L8 进行 20 局对称种子、每步 100ms 单线程公平对决。
- 当前数据池目录为 `runs/zzz_pool_v5/`。

### 2. 安全暂停训练（关电脑前）

- **方式 A（前台终端启动）**：直接在两个终端分别按 `Ctrl+C` 停止。
- **方式 B（一键安全清理，前台/后台守护进程均适用）**：关机前执行以下 PowerShell 命令，确保无残留子进程并清理未写完的临时分片：

```powershell
# 1) 优雅终止训练、看板与所有子 worker 进程
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'bot_experiment|zzz_worker_x86|tetris_ai_server' -or $_.CommandLine -match 'train-loop\.py|live-dashboard\.py' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

# 2) 删除中断时残留的临时分片（不影响已完成分片）
Remove-Item runs\zzz_pool_v5\.tmp_* -Force -ErrorAction SilentlyContinue

# 3) 确认无孤儿 worker（应输出 0）
"ORPHAN_ZZZ_WORKERS=$(@(Get-Process zzz_worker_x86 -ErrorAction SilentlyContinue).Count)"
```

> **提示**：关机不会丢失已完成进度。只要已经跑完的分片（`shard_*.bin`）和冠军检查点（`champ.nnue` / `champ.pt`）落盘，都可以无缝续训；仅在中断那一刻正在生成的那一个 `.tmp_shard_*.bin` 或正在训练的当轮 `cand*.nnue` 会被丢弃并在下次重跑。

### 3. 第二天开机继续训练（无缝续训）

直接**重新执行上面“1. 开启训练与实时看板”的两条命令**即可（**切勿加 `--clean`**）。

会自动从磁盘恢复以下状态：

| 文件 / 目录 | 自动恢复的内容 |
|---|---|
| `runs/zzz_pool_v5/shard_*.bin` | 全部已完成的对抗采样分片（直接开训，无需冷启动） |
| `runs/evolution_state.json` | 当前阶段（Stage 1/2/3）、`best_score`、**`locked_gates`（已锁定绿门禁）**、`champ_metrics`、`elo`、`generation` |
| `runs/champ.nnue` & `runs/champ.pt` | 当前最强冠军模型权重与信任域锚点 |
| `runs/round*.json` | 历轮评测曲线与拒收原因（看板历史图与表格自动接续） |
| `runs/hall_of_fame/roster.json` | Stage 3 名人堂花名册、Elo 榜单与 PFSP 抽签分布 |

> 只有在你明确想**清空历史、从零重练**时，才在 `train-loop.py` 命令末尾追加 `--clean`。

### 4. 单调门禁棘轮与看板状态说明

- **门禁面板**展示的是**当前在位冠军**的指标（而不是被拒绝的试错轮次），已达标并锁定的项显示绿色 **`LOCK`**。
- **子标题**会提示 `Champ R{轮次} · Locked {已锁}/{总数}`，以及最新试错轮次的晋升（`★`）或拒收原因（`✕ regressed:...` / `✕ score_below_best(...)`）。
- 任何弄红已锁定绿门禁的候选都会被硬拒绝，不会覆盖 `champ.nnue` / `champ.pt`。

---

## 常用命令行工具

### 搜索实验台（`bot_experiment.exe`）

```powershell
# 与 ZZZ TOJ v0.8 L8 对称种子评测（100ms 1T 公平对决，输出 self_holes / opp_holes / sd_rate）
.\bin\Release\bot_experiment.exe --mode zzz-eval --zzz-dll misamino_fix\zzz_toj_v08.dll --zzz-worker bin-x86\Release\zzz_worker_x86.exe --zzz-level 8 --eval-games 20 --eval-ms 100 --pieces 400 --seed 9000 --threads 4 --nnue runs\champ.nnue

# 对抗采样（含 DAgger 与 25% ZZZ 宗师镜像）
.\bin\Release\bot_experiment.exe --mode zzz-gen --gen-data runs\sample.bin --imitate-zzz --zzz-dll misamino_fix\zzz_toj_v08.dll --zzz-worker bin-x86\Release\zzz_worker_x86.exe --zzz-level 8 --games 24 --pieces 320 --budget 450 --seed 40997 --threads 6

# Stage 3 自博弈 / 异构名人堂采样
.\bin\Release\bot_experiment.exe --mode sp-gen --gen-data runs\sp.bin --nnue runs\champ.nnue --opp-nnue runs\hall_of_fame\champ_v1.nnue --games 20 --pieces 320 --budget 450 --seed 50001 --threads 6

# 单机演示 / 内部对战
.\bin\Release\bot_experiment.exe --mode single --ms 100 --pieces 300 --seed 12345
.\bin\Release\bot_experiment.exe --mode duel --ms 100 --a-threads 1 --b-threads 2 --matches 20 --pieces 200 --seed 3000
```

### 独立训练单次 NNUE（`train-nnue.py`）

```powershell
py -3.12 tools\train-nnue.py --data runs\zzz_pool_v5\shard_0001.bin --out runs\test.nnue --mode rl --epochs 32 --batch-groups 2048 --lr 3.0e-3 --escape-mode fresh

# 带冠军信任域 L2 锚点微调（防遗忘已锁定门禁）
py -3.12 tools\train-nnue.py --data runs\zzz_pool_v5\shard_0001.bin --out runs\test.nnue --mode rl --epochs 32 --batch-groups 2048 --lr 1.0e-3 --escape-mode none --resume runs\champ.pt --anchor-ckpt runs\champ.pt --anchor-lambda 0.015
```

### 落点枚举基准

```powershell
.\bin\Release\placement_bench.exe 50 24 spawn
```

---

## PW-HBTS 调度属性

`TetrisDelegator` 暴露以下 `common::Property` 属性：

| 属性 | 默认 | 说明 |
|---|---|---|
| `thread_num` | `1` | 并行 worker 数（写属性会重建线程池） |
| `search_budget` | `1600` | 每回合模拟次数上限 |
| `rollout_depth` | `0` | 叶节点 rollout 深度（0 = 直接进入满视界终层 1-ply 极值求解） |
| `search_seed` | `20250501` | 搜索随机种子 |
| `pw_coef` | `2.0` | Progressive Widening 系数 |
| `n0_max` | `4.0` | 子节点先验强度上限 |
| `nnue` | `nullptr` | 可选 Residual NNUE 推理引擎指针 |

---

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `LNK1104: 无法打开 bot_experiment.exe` | 后台训练或看板仍在运行并占用 exe；先执行“安全暂停训练”命令后再编译 |
| `error C2230: 无法找到模块 std` | 未启用 `import std;`：确认 `CMAKE_CXX_MODULE_STD=ON` 且使用 VS 2026 C++23 工具链 |
| VS 里中文注释乱码 | C++ 源码必须是 **UTF-8 带 BOM**；`.md` 文档必须是 **UTF-8 无 BOM**（见 [RULES.md](RULES.md) RULE-9） |
| 手机打不开局域网看板 | 确认电脑与手机在同一 Wi-Fi，并使用 `live-dashboard.py` 打印的局域网 IP（必要时放行 Windows 防火墙 TCP 8765） |
| `runs/` 下出现 `archive_*` | 历次排查旧数据池的归档目录，不影响当前 `runs/zzz_pool_v5/`，不需要时可自行删除 |

更多硬性约束（文件名、模块化、`import std;`、打印/断言、编码、纯 PW-HBTS）见 [RULES.md](RULES.md)。
