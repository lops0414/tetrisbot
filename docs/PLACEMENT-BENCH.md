# 落点枚举基准：Search vs SRS BFS

> 目的：把 `ref/pw-hbts-mcts.hpp` 的 SRS BFS 落点枚举移植过来后，比较它和本项目
> `Search::search` 在**同一盘面、同一方块**下的（1）速度、（2）落点集合。
>
> **结论修正（2026-12）**：踢墙表与实际旋转映射两边**完全一致**；之前看到的
> 528 个差异不是旋转系统问题，而是 `Search::search` 为了速度做了“直接落底 +
> 多旋转 seed”的剪枝，**漏掉了中途高度旋转才能到达的可行落点**。完整单步版
> Search 与 SRS BFS 的落点集合一致，但单次约 70 µs，比现有 Search 慢一个数量级。

复现：

```powershell
# 45 个盘面（空盘 / 平地 / 随机堆叠 / 真实游戏快照）× 7 种方块 × 50 次
.\bin\Release\placement_bench.exe 50 24

# 用出生位唯一 seed，排除参考实现的 seed 近似
.\bin\Release\placement_bench.exe 50 24 spawn
```

基准程序启动时还会打印：

- `[kicks]`：两套踢墙表逐项比对；
- `[rot-map]`：同一组实际占用格下，`TetrisNode::rotate` 与参考 SRS 旋转的格子映射；
- `[search-vs-naive]`：用 `TetrisNode::shift/rotate` 做的朴素 BFS（完整枚举）与
  `Search::search` 的落点差集。

---

## 1. 实现与口径

- `Search::search(TetrisNode::spawn(piece), map)`：本项目原有枚举（竖板列位板之后行为不变）。
- `srs::enumerate(map, piece)`：移植自参考实现 `gather_piece_placements` 的 SRS BFS：
  4 个旋转 × 左右平移 × ±90° 踢墙 × 下落，T-Spin 由 kick index + 四角占用判定，
  最后用 `canonical_footprint` 按真实占用格去重。
- `naive_reachable`：直接用 `TetrisNode::shift` / `TetrisNode::rotate` 做逐格 BFS
  （每行下落一步），作为“本项目游戏动作空间”的完整基准。
- 对比口径：把结果都换算成“4 个占用格”的 canonical footprint；同一 footprint 只计一次。
- 盘面：空盘、4/10 行平地、24 个随机堆叠、12 个高堆乱洞、6 局真实游戏
  （连续硬降，每 10 块快照一次）。

---

## 2. 速度与集合（Reps=50，315 次 map×piece 调用）

| 指标 | `Search::search` | SRS BFS | 朴素 TetrisNode BFS |
|---|---|---|---|
| 平均单次 | **约 5–9 µs** | 约 20–33 µs | 逐格 BFS（仅用于校验，未计时） |
| 落点 footprint | 7671 | 8193 | 8199 |
| 与 Search 的差集 | — | +528 / −6 | +528 / 0 |
| 重复 footprint | 0 | 0 | 0 |

- 空盘 / 平地上，Search 与 SRS BFS **完全一致**。
- 真实堆叠盘面上，SRS BFS 比 Search 多 528 个 footprint；用出生位唯一 seed 后仍是 528。
- `[search-vs-naive]`：原版 Search `only_naive=528`；把 Search 改成“每行下落一步 +
  关闭 fastMode seed”后 `only_naive=0`，但单次变成 **约 70 µs**。

---

## 3. 踢墙表与旋转映射：其实是一致的

```
[kicks] checked=64 mismatched=0
[rot-map] checked=48 mismatched=0
```

- `[kicks]`：JLSTZ / I × 4 旋转 × CW/CCW × 4 个 kick，共 64 项，逐项与参考一致。
- `[rot-map]`：把同一个 `TetrisNode` 的实际占用格转换成参考 SRS 动作（优先同 rot 索引，
  避免 I/S 这类对称旋转被错误映射），再分别执行 CW/CCW，48 个组合的实际格子全部一致。

所以之前的“锚点平移导致落点不同”是**误判**：形状表虽然按各自包围盒归一化，但
`TetrisNode::rotate` + 踢墙表组合出来的实际格子与官方 SRS 一致。

---

## 4. 真正的差异：Search 为了速度跳过了中途高度

`Search::search` 的下落分支不是逐格走，而是：

```cpp
if (auto next = TetrisNode::shift(cur, map, 0, -cur.getDrop(map))) { // 直接落底
    next->step += cur.step + cur.y - next->y;
    updatePosition(*next, moves + 1, false);
}
```

并且当 `first.y - map.roof >= 4` 时走 `fastMode`，只在出生高度铺一遍水平 seed 再落底。
这两点合起来会**跳过“落到中间高度再旋转/平移”的状态**；如果某个落点必须在中途
旋转（比如从堆叠上方转入侧洞），Search 就到不了，而朴素逐格 BFS 和 SRS BFS 能到。

诊断验证：临时把下落改成单步、关闭 fastMode 后：

```
[search-vs-naive] only_search=0 only_naive=0
placements: Search=8199 SRS=8193 only_Search=6 only_SRS=0
avg per (map,piece): Search 70.0 us
```

集合与 SRS BFS 基本一致（6 个差异来自 T-Spin/seed 细节），但速度从约 7 µs 掉到约 70 µs。
该诊断改动没有提交，`Search` 仍是原来的快速版本。

---

## 5. 结论

1. **踢墙表 / 旋转映射没有问题**，不用改 `TetrisNode` 的旋转表。
2. `Search::search` 是**有损**枚举：真实盘面上约 6% 的可行落点（528/8199）到不了；
   是否接受取决于“快 4–10 倍”与“漏落点”的取舍。
3. SRS BFS 是完整枚举，速度约 20–33 µs/次；如果决定用完整性换速度，它是现成的替换候选。
4. 若想两者兼得，需要给 Search 做一个“只在有遮挡/需要旋转时展开中间高度”的混合剪枝，
   而不是简单恢复逐格下落。
