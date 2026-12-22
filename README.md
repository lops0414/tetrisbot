# TetrisBot

C++23 **全模块化**（`import std` + 模块分区）的俄罗斯方块 AI：PW-HBTS-MCTS 搜索树
（渐进加宽 / 分层贝叶斯 / 汤普森采样）+ 启发式评估，支持双 AI 对战与自动演示。
主程序 `bot_demo`，配套 `test/unit` 单元测试与 `test/exp` 实验台。

- 工程规则：[RULES.md](RULES.md)（**改代码前必读**）
- Agent 入口：[AGENTS.md](AGENTS.md)
- 搜索诊断报告：[DIAGNOSIS.md](DIAGNOSIS.md)（收敛性证据、修复与实测）
- 构建脚本：[CMakeLists.txt](CMakeLists.txt) + [cmake/Rules.cmake](cmake/Rules.cmake)

---

## 项目组织

```
tetrisBotWip/
├─ CMakeLists.txt              构建入口（bot_demo / unit_tests / bot_experiment）
├─ cmake/Rules.cmake           规则实现：add_module_units / source_group_by_dir / /utf-8
├─ RULES.md  AGENTS.md         工程约束 / Agent 入口
├─ docs/TODO-PW-HBTS.md        PW-HBTS 移植后未接入的场地/落点清单
├─ docs/PLACEMENT-BENCH.md     Search vs SRS BFS 落点枚举基准（速度/集合）
├─ ref/pw-hbts-mcts.hpp        PW-HBTS-MCTS 参考实现（不参与构建）
├─ 3rdparty/
│  ├─ traits.h                 模块 traits：只放编译期 / 模板元编程
│  ├─ tool/                    运行期组件，各自一个模块
│  │  ├─ bitwise.h             tool.bitwise     bitwise::min/max/abs
│  │  ├─ containers.h          tool.containers  trivail_vector / dynamic_bitset
│  │  ├─ sync.h                tool.sync        Spinlock / atomic_mutex / atomic_shared_mutex
│  │  ├─ stack.h               tool.stack       lock_free_stack
│  │  └─ coro.h                tool.coro        coro::async_manual_reset_event / task
│  └─ pdqsort.h                模块 pdqsort
├─ deps/
│  ├─ cluster-utils/           C++23 模块工具库（替代旧 deps/utils + thread_pool/timer）
│  │  └─ src/modules/
│  │     ├─ aver.hpp           模块 utils.aver        aver::verify
│  │     ├─ primitives.hpp     模块 utils.primitives  mpmc_queue / atomic16
│  │     ├─ property.hpp       模块 utils.property    common::Property
│  │     ├─ concurrency.hpp    模块 utils.concurrency async::thread_pool
│  │     ├─ console.hpp        模块 utils.console     utils::console（异步 + 格式化）
│  │     ├─ timer.hpp          模块 utils.timer       线程级定时器
│  │     └─ lazy.hpp           模块 utils.lazy        惰性并行求值
│  └─ fatal_trap.hpp           模块 utils.fatal_trap  崩溃/断言钩子（Windows）
├─ src/
│  ├─ bot.cpp                  bot_demo 主程序（import 使用方）
│  └─ tetris/
│     ├─ tetris.h              主模块 Tetris（重导出三个分区）
│     ├─ tetrisBase.h/.cpp     Tetris:Base   竖板列位棋盘 / 方块 / 旋转表 / SRS BFS
│     ├─ tetrisCore.h          Tetris:Core   PW-HBTS 树 / 评估 / Env / 调度器
│     └─ tetrisGame.h/.cpp     Tetris:Game   随机 / Hold / 录制 / 模式 / 状态机
├─ test/unit/test_tetris.cpp   单元测试（aver::verify + utils.fatal_trap）
├─ test/exp/bot_experiment.cpp 同种子 / 不同算力的对照实验台
└─ test/exp/placement_bench.cpp Search vs SRS BFS 落点枚举基准
```

模块依赖是单向的：

```
utils.*  ←  traits / tool.*  ←  Tetris:Base  ←  Tetris:Core / Tetris:Game  ←  Tetris  ←  bot_demo / unit_tests
```

`src/tetris/*.h` 是三个**模块分区**的接口单元，`.cpp` 是主模块 `Tetris` 的**实现单元**
（`module Tetris;`），因此文件名仍然是普通的 `.h` / `.cpp`。

---

## 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11 x64（`utils.fatal_trap` 依赖 DbgHelp，故测试目标目前仅 Windows） |
| 编译器 | MSVC 19.52+ / VS 2026，需支持 C++23 `import std` |
| 构建工具 | CMake ≥ 4.0 |
| 生成器 | "Visual Studio 18 2026"（推荐，能在 VS 里看到 `source_group_by_dir` 分组） |

> 关键前提：`CMAKE_CXX_MODULE_STD=ON` + `/std:c++latest`，否则 `import std;` 找不到 std 模块。

---

## 使用 CMake 编译

在仓库根目录执行（PowerShell / cmd 均可）：

```powershell
# 1) 配置（生成 build/，VS 解决方案为 build/TetrisBot.slnx）
cmake -S . -B build -G "Visual Studio 18 2026" -A x64

# 2) 编译（多配置生成器必须带 --config）
cmake --build build --config Release

# 3) 运行
.\bin\Release\bot_demo.exe

# 4) 单元测试
ctest --test-dir build -C Release --output-on-failure
```

Debug 构建把 `--config Release` 换成 `--config Debug` 即可。

### 从头重来

```powershell
Remove-Item build -Recurse -Force
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
```

### 构建选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `TETRIS_BUILD_TESTS` | `ON` | 是否构建 `unit_tests`（测试统一在 `test/unit/`） |
| `TETRIS_STRIP_ANSI_IN_FILE_LOGS` | `ON` | 输出到文件流时是否剥离 ANSI 转义码（对应编译期常量 `utils::strip_ansi_for_file_stream`） |

```powershell
# 例：不构建测试，并保留写进文件的 ANSI 转义码
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DTETRIS_BUILD_TESTS=OFF -DTETRIS_STRIP_ANSI_IN_FILE_LOGS=OFF
```

### 产物位置

可执行文件直接输出到**项目根的 `bin/`**（不再放进 `build/bin/`）；多配置生成器会自动
加一层配置名，所以 Release 就是 `bin/Release/`。静态库仍留在构建树里（中间产物）。

```
build/TetrisBot.slnx                      VS 解决方案（VS 2026 的 XML 解决方案格式）
bin/Release/bot_demo.exe                  主程序
bin/Release/unit_tests.exe                单元测试
bin/Release/bot_experiment.exe            搜索收敛性实验台（诊断用）
bin/Release/placement_bench.exe           落点枚举基准（Search vs SRS BFS）
build/Release/{utils,thirdparty,tetris}_modules.lib   模块化静态库
```

> 输出目录由 `CMakeLists.txt` 的 `TETRIS_RUNTIME_OUTPUT_DIR` 控制，默认 `bin/`；
> 想换位置就配置时传 `-DTETRIS_RUNTIME_OUTPUT_DIR=D:/somewhere`。

### 搜索实验台（可选）

`bot_experiment` 用于“同种子、只改算力”的对照实验，以及带垃圾行的 AI 对战：

```powershell
# 单机：同一种子，不同时间预算
.\bin\Release\bot_experiment.exe --mode single --ms 200 --pieces 300 --seed 12345 --out diag\run.jsonl

# 对战：1 线程 vs 2 线程（对面会真实发垃圾行）
.\bin\Release\bot_experiment.exe --mode duel --ms 100 --a-threads 1 --b-threads 2 --matches 20 --pieces 200 --seed 3000

# 对战：100ms vs 200ms / 不同模拟预算
.\bin\Release\bot_experiment.exe --mode duel --a-ms 100 --b-ms 200 --matches 10 --pieces 150 --seed 3000
.\bin\Release\bot_experiment.exe --mode duel --a-budget 1600 --b-budget 800 --matches 24 --pieces 120 --seed 500
```

落点枚举基准（诊断用）：

```powershell
# 速度 + 落点集合一致性（45 个盘面 × 7 方块）
.\bin\Release\placement_bench.exe 50 24
# 用出生位唯一 seed，排除参考实现的 seed 近似
.\bin\Release\placement_bench.exe 50 24 spawn
```

实测（Release，45 盘面 × 7 方块 × 50 次）：`Search` 平均约 **5–9 µs/次**，
SRS BFS 约 **20–33 µs/次**（慢约 4×）。踢墙表（64/64）和实际旋转映射（48/48）
两边完全一致；真实堆叠盘面上 SRS BFS 多出 528 个**可行**落点——`Search` 的
“直接落底 + fastMode”优化漏掉了中途高度旋转才能到达的落点。完整单步版 Search
集合与 SRS 一致，但约 70 µs/次。细节见
[docs/PLACEMENT-BENCH.md](docs/PLACEMENT-BENCH.md)。

`--budget` 是每回合模拟次数上限，实际次数还会被 `--ms` 时间预算截断；每步的
`info` 里会打印 `hbts sims=... root=... depth=... t=...ms`。旧树的
`TETRIS_TRACE_FILE` 诊断已随 `TreeContext` 重写删除，后续埋点计划见
[docs/TODO-PW-HBTS.md](docs/TODO-PW-HBTS.md)。

### 在 Visual Studio 里打开

打开 `build/TetrisBot.slnx`（VS 2026 直接双击即可），启动项目已设为 `bot_demo`；解决方案资源管理器会按真实目录
分组显示源码（`Sources\src\tetris`、`Sources\deps\cluster-utils`、`Sources\3rdparty\tool` 等），
这是 `source_group_by_dir` 的效果。

---

## 运行行为

- `bot_demo` 默认跑 `1000` 局 **1 线程 vs 2 线程** 的 AI 对战，终端实时刷新棋盘与状态
  （`nodes` 是每步的 MCTS 模拟次数，`+N comboX` 是攻击信息），`Ctrl+C` 退出。
- 想改成单人自动演示：把 [src/bot.cpp](src/bot.cpp) 里的 `run_method` 改成
  `Method::Demo` 后重新编译。
- 所有打印都走 `utils::console`（后台打印/落盘/回放三线程，异步不阻塞搜索）；
  输出重定向到文件时默认不写 ANSI 转义码。
- 断言一律 `aver::verify`，Release 下同样生效；测试进程被 CRT 断言 / SEH 打断时，
  `utils.fatal_trap` 会以退出码 `3`（断言）或 `4`（SEH）结束，并把调用栈写到
  exe 同目录的 `fatal_trap.txt`，不会弹模态框挂死。

---

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `error C2230: 无法找到模块 std` | 没启用 `import std`：确认 `CMAKE_CXX_MODULE_STD=ON`、使用 C++23 工具链 |
| `not scheduled for compilation` | 模块接口单元没走 `add_module_units()`（需要 `LANGUAGE CXX`），见 [cmake/Rules.cmake](cmake/Rules.cmake) |
| `error C7620: 不是接口单元` | 给模块分区写了独立实现单元；分区实体应由主模块实现单元（`module Tetris;`）定义 |
| VS 里中文注释乱码 | 源文件必须是 UTF-8 **带 BOM**；不要用 PowerShell / Python 文本级改写源码，见 RULES.md RULE-9（`.md` 文档则是 UTF-8 无 BOM，方便各类 Markdown 工具） |
| `fatal_trap.txt` 里中文显示成乱码 | 只是控制台编码问题（文件本身是 UTF-8），用 UTF-8 方式打开即可 |

## 棋盘表示

`TetrisMap` 现在是**竖板列位板**：`data[x]`（`std::uint64_t`）的 bit `y` 表示
`(x, y)` 被占用，消行是整列位图平移；`top[x]` 是列高，`roof/count` 增量维护。
行级接口（`map[y] = mask`、`map[{0,2}] = {...}`、`row(y)`、`set_row`）保留，
供旧的初始化、渲染与测试代码使用。

## PW-HBTS 搜索参数

`TetrisDelegator` 暴露以下属性（`common::Property`，可直接读写）：

| 属性 | 默认 | 说明 |
|---|---|---|
| `thread_num` | `1` | 并行 worker 数（写属性会重建线程池） |
| `search_budget` | `1600` | 每回合模拟次数上限 |
| `rollout_depth` | `0` | 叶节点 rollout 深度（0 = 直接评估，参考基准用法） |
| `search_seed` | `20250501` | 搜索随机种子 |
| `pw_coef` | `2.4` | Progressive Widening 系数 |
| `n0_max` | `8.0` | 子节点先验强度上限 |
| `nnue` | `nullptr` | 可选 NNUE 模型指针 |

`run(state, limitTime)` 同时受 `limitTime` 截止时间约束；预算跑不完时返回当前最优根动作。
旧的 `beam_width` / `mc_width` / `use_static` / `board_weights` 等接口已随旧树删除，
需要旧行为请从 `main` 分支取。

## NNUE 可选后端与训练

`Tetris:NNUE` 分区实现与 `tools/train-nnue.py` 一致的 64B TDAT 样本和 `.nnue` 模型格式。

```powershell
# 生成训练数据
.\bin\Release\bot_experiment.exe --gen-data gen0.bin --games 100 --budget 800

# 训练（需要 torch/numpy）
python tools/train-nnue.py --data gen0.bin --out v1.nnue --mode rl --epochs 60 --compile

# 带 NNUE 跑单机/对战
.\bin\Release\bot_experiment.exe --mode single --nnue v1.nnue --pieces 120
.\bin\Release\bot_experiment.exe --mode duel --nnue v1.nnue
```

### 参考基准 oracle

`ref_bench` 直接编译 `ref/pw-hbts-mcts.hpp`，作为参考实现的基准 oracle：

```powershell
.\bin\Release\ref_bench.exe --vs
python tools/compare-stage6.py
```

`compare-stage6.py` 会分别跑参考 `--vs` 和项目 `--stage6a/b/c`，把
Stage 6A/6B/6C 的关键指标并排打印；两边 Env/随机序列不同，数值只用于定位差异。

Stage 6A/6B/6C 已接入 `--stage6a` / `--stage6b` / `--stage6c`；Eval-TT 命中率会在
Stage 6 输出末尾打印。设计文档见 [docs/TRAIN-NETWORK-DESIGN.md](docs/TRAIN-NETWORK-DESIGN.md)。

更多硬性约束（文件名、模块化、`import std`、打印/断言、测试位置、编码）见
[RULES.md](RULES.md)。