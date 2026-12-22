# PW-HBTS-MCTS 移植 TODO

> 背景：`ref/pw-hbts-mcts.hpp` 是参考实现（渐进加宽分层贝叶斯汤普森采样 MCTS）。
> 本轮已把**搜索树**与**评估**完整搬进 `src/tetris/tetrisCore.h`
> （重写 `TreeContext` / `TreeNode`），但**场地 / 方块 / 落点枚举**仍沿用本项目
> 原有的 `TetrisMap`、`TetrisNode`、`Search`。下面列出参考实现里尚未移植的优点，
> 以及接入前需要先解决什么。

---

## 1. `TetrisMap` 竖排位板（已完成主体）

- **参考做法**：棋盘是 `std::uint64_t cols[10]`，每列一个 64 位掩码；消行是整列位图平移，
  `clear()` 一条 switch 就能清掉 1–4 行。
- **现状**：`TetrisMap` 已改为列位板存储（`data[x]` 的 bit y），`clear()` /
  `update()` / `push_row()` 都是列位图操作；行级接口（`operator[]`、`set_row`、`row`）
  保留给旧初始化/渲染代码。随机消行测试与旧行算法逐格一致。
- **剩余**：`pw::Board::from(map)` 现在只是逐列拷贝（不再转置），但评估仍在拷贝一份
  `Board`；`TetrisMap` 本身也仍可被 `TetrisMapEx` 按行访问。
- **接入前置**：让 `pw::evaluate_board` 直接吃 `TetrisMap`（去掉 `pw::Board` 副本），
  并把 `TetrisMapEx::colorDatas` 改成与列位板一致的增量维护。

## 2. 参考的 SRS / 踢墙表 + BFS 落点枚举（已移植并对比，未采用）

- **参考做法**：`kSRS` 四方向形状 + `jlstz_cw` / `i_cw` 五组踢墙 offset，
  `gather_piece_placements` 用 BFS 从出生位枚举旋转 / 左右 / 下落的全部可达落点，
  T-Spin 由 `detect_tspin`（kick index + 四角占用）判定。
- **现状**：已移植为 `srs::enumerate()`（`tetrisBase.h`）并新增
  `test/exp/placement_bench.cpp` 做逐盘面对比。基准结果：
  Search 平均约 **5–9 µs**，SRS BFS 约 **20–33 µs**（慢约 4×）；
  315 次 map×piece 里 Search 7671 个落点、SRS 8193 个，
  `only_Search=6`、`only_SRS=528`、T-Spin 标记差 5。详见
  [PLACEMENT-BENCH.md](PLACEMENT-BENCH.md)。
- **未采用原因**：参考 SRS 锚点与本项目 `TetrisNode` 各旋转的局部原点不一致
  （形状相同、平移不同），同一踢墙位移产生的实际格子位移不同；SRS BFS 多出的 528
  个落点在本游戏里**走不到**（`make_path` 播放会偏）。改用出生位唯一 seed 后
  `only_SRS` 仍是 528，排除 seed 近似因素。
- **接入前置**：若要统一，先把 `TetrisNode` 四套旋转表改成统一 SRS 锚点并重验踢墙表，
  再决定是否用 BFS 替换；否则保持 `Search` 为准。

## 3. 落点去重与动作剪枝

- **参考做法**：`canonical_footprint` 对同一落点去重；`fill_legal_actions` 在原始动作
  >14 个时按 `quick_eval_detailed` 取前 11，再补最多 4 个“T-Slot 屋檐 / 多步 PC 跑道”
  特殊动作，避免大分支把预算耗在明显垃圾落点上。
- **现状**：`Search::search` 返回的全部落点都直接交给 MCTS（没有剪枝，也没有去重兜底）。
- **暂缓原因**：剪枝属于“落点”侧策略，且会改变搜索看到的分支集合。
- **接入前置**：先在离线日志里统计“被剪掉的落点是否曾经成为最优”，确认不会误剪
  再默认开启；剪枝开关应可回退。

## 4. Hold / next 深队列与 bag mask

- **参考做法**：`cur + next_q[5] + 17 位 bag mask`，hold 只影响标志位。
- **现状**：前 6 个已知块严格来自 `GameState.bag`；之后按 7-bag 采样补齐
  （`kIsStochastic=true` 的近似建模）。
- **暂缓原因**：`Random` 的 `displayBag` 可能跨两个 bag，现有信息不足以精确还原
  第 7 块之后的袋序。
- **接入前置**：让 `Random` 暴露“当前 bag 剩余集合”或把 `displayBag` 扩到 7 深，
  再把 Env 的采样替换成精确袋序。

## 5. 完整垃圾行管线

- **参考做法**：`receive_garbage` / 随机洞漂移 / 100% messy cheese / 8 行上升上限 /
  消行抵消的完整时序，并且有自攻自受的乱洞炼狱用例。
- **现状**：Env 内按 `upAtt` 做抵消与上升（随机洞 30% 漂移），但没有 messy cheese、
  没有外部 `receive_garbage` 接口，也不模拟“按垃圾行逐行结算”的列表结构。
- **暂缓原因**：属于对战场地/垃圾行模型；当前 `GameState.upAtt` 只有总量。
- **接入前置**：给 `GameState` 增加垃圾行明细（`std::list<int>` 或 vector），
  再让 Env 与 `Modes::versus::handle` 共用同一套结算。

## 6. Eval-TT 全局命中率统计

- **参考做法**：`thread_local EvalTT` + 全局原子计数，跑完用 `flush_tls_tt_stats()` 汇总。
- **现状**：已移植 `thread_local EvalTT`（8192 项），但没有全局 lookups/hits 统计。
- **暂缓原因**：只是诊断指标，不影响决策。
- **接入前置**：给 `evaluate_board` 加可选的原子计数（注意热路径开销），
  或在实验台里用“每线程命中率”近似。

## 7. `StandardUCT` 基线对照与参考 bench 夹具

- **参考做法**：`StandardUCT`（经典 UCB1）与 MDP / Nim / 井字棋 / 2048 基准，
  用来校准引擎本身的收敛性。
- **现状**：只移植了 PW-HBTS 主树；旧 UCB / beam / MC 路径已随 `TreeContext` 重写删除。
- **暂缓原因**：不是产品搜索路径；本轮优先保证 PW-HBTS 可运行、可测试。
- **接入前置**：把玩具 Env 做成独立测试 TU 或诊断目标，再给调度器加算法选择开关。

## 8. 新树的 `TETRIS_TRACE_FILE` 诊断

- **参考做法**：参考实现没有 trace；旧树有 `TETRIS_TRACE_FILE` / `TETRIS_TRACE_RUNS`
  记录每轮 root 证据与每次扩展路径。
- **现状**：旧 trace 与旧树一起删除，新树的 `Result` 只提供 root 动作、访问数、
  CI、深度与模拟次数。
- **暂缓原因**：需要重新设计字段（Belief / CI / λ / PW 宽度），不是简单改个名字。
- **接入前置**：先确定要观测的决策量（root 动作访问分布、CI 宽度、PW 宽度、
  meta-arm 触发次数），再写 JSONL。

## 9. 参考调度参数重新标定

- **参考做法**：对战基准用 `budget=1600`、`n0_max=8`、`pw_coef=2.4`。
- **现状**：默认值照搬，但我们的落点枚举比参考 BFS 慢，实际 sims 常被 `--ms` 截断。
- **暂缓原因**：调参需要固定种子的大样本对照，属于下一轮实验。
- **接入前置**：先记录当前默认参数下的单机/对战基线，再按 `--budget` / `--ms` 扫网格。

## 10. 马拉松线性评估接入

- **参考做法**：`bench_tetris_marathon::eval_state` 的 7 项线性评估。
- **现状**：已移植为 `pw::evaluate_marathon(const TetrisMap&)`，但未接入搜索，
  当前唯一评估仍是 versus 版 `evaluate_board`。
- **暂缓原因**：需要“单机 marathon / 对战 versus”评估 profile 选择，属于产品接口设计。
- **接入前置**：在 `TetrisDelegator::Config` 增加 profile 枚举，并给两种评估各自
  留单元测试与基线。

## 11. 评估权重可配置化

- **参考做法**：权重是编译期常量。
- **现状**：已集中到 `pw::Weights`（`default_weights()` 返回参考常数），但未暴露
  为 `common::Property`；旧 `BoardWeights` / `PlacementWeights` 随旧评估删除。
- **暂缓原因**：先保证“移植版按参考常数跑通”，避免一边移植一边调参。
- **接入前置**：把 `Weights` 的字段按组拆成 Property（或一个 `EvalArgs` 结构），
  实验台能读写并落盘。

## 12. `CLASSIC` 无 hold 变体

- **参考做法**：参考实现没有该变体。
- **现状**：旧 `TreeContext` 里的 `#ifdef CLASSIC` 分支随重写删除，当前始终开放 hold。
- **暂缓原因**：`CLASSIC` 是旧搜索的对照实验宏，是否需要保留取决于后续实验设计。
- **接入前置**：若还要跑无 hold 对照，在 `TetrisEnv` 增加 `open_hold` 开关，
  由调度器 Config 传入，并补一条动作集合测试。

## 13. 统一 `TetrisNode` 旋转锚点与参考 SRS 踢墙

- **参考做法**：四种旋转共享官方 SRS 锚点，踢墙表是绝对锚点位移。
- **现状**：`TetrisNode::rotateDatas` 每个旋转使用不同的局部原点（例如 I rot1 的
  锚点相对参考平移 (0,-3)、rot2 为 (-3,0)），本项目踢墙表是按这套锚点调的；
  参考 SRS BFS 直接套自己的锚点，所以两边可达集合不同（见 PLACEMENT-BENCH）。
- **暂缓原因**：改旋转表会影响 `ops` 回放、录制、make_path 与所有历史录制数据，
  属于落点/操作层的大改。
- **接入前置**：保留旧表做兼容层或版本化录制格式；用 `placement_bench` 的
  footprint 集合与 kick 序列做回归，确认新表下 `Search`/BFS 的落点集合一致。

