# 落点枚举基准：Search vs SRS BFS

> 目的：把 `ref/pw-hbts-mcts.hpp` 的 SRS BFS 落点枚举移植过来后，比较它和本项目
> `Search::search` 在**同一盘面、同一方块**下的（1）速度、（2）落点集合。
> 结论：**Search 更快，且落点集合更严格（等于游戏实际可执行的动作）；
> SRS BFS 不适合直接替换 Search。**

复现：

```powershell
# 45 个盘面（空盘 / 平地 / 随机堆叠 / 真实游戏快照）× 7 种方块 × 50 次
.\bin\Release\placement_bench.exe 50 24

# 用“出生位”作为唯一种子，排除参考实现的 seed 近似策略
.\bin\Release\placement_bench.exe 50 24 spawn
```

---

## 1. 实现与口径

- `Search::search(TetrisNode::spawn(piece), map)`：本项目原有枚举（竖板列位板之后行为不变）。
- `srs::enumerate(map, piece)`：移植自参考实现 `gather_piece_placements` 的 SRS BFS：
  4 个旋转 × 左右平移 × ±90° 踢墙 × 下落，T-Spin 由 kick index + 四角占用判定，
  最后用 `canonical_footprint` 按真实占用格去重。
- 对比口径：把两边结果都换算成“4 个占用格”的 canonical footprint；
  同一 footprint 只计一次；T-Spin 标记单独统计差异。
- 盘面：空盘、4/10 行平地、24 个随机堆叠、12 个高堆乱洞、以及 6 局真实游戏
  （连续硬降，每 10 块快照一次）。

---

## 2. 结果（Reps=50，315 次 map×piece 调用）

| 指标 | Search | SRS BFS |
|---|---|---|
| 平均单次枚举 | **约 5.3 µs** | 约 20.6 µs |
| 相对速度 | **1.0×** | 约 4× 慢 |
| 落点总数（去重后） | 7671 | 8193 |
| 只在 Search 出现 | 6 | — |
| 只在 SRS 出现 | — | 528 |
| T-Spin 标记差异 | — | 5 |
| Search 的重复 footprint | **0** | 0（自身已去重） |

补充：改用“出生位唯一 seed”（`spawn` 模式）排除参考实现的 seed 近似后，
`only_SRS` 仍为 528、`only_Search` 降为 0，SRS 变为 约 14× 慢。
说明差异主要不是 seed 策略，而是**两套旋转锚点/踢墙几何不一致**。

在空盘与平地上，两套落点集合完全一致（单元测试
`test_srs_matches_search_simple_boards` 覆盖）。

---

## 3. 为什么多出 528 个落点

参考实现的 SRS 形状按“官方 SRS 锚点”定义，而本项目的 `TetrisNode` 旋转表
在不同旋转下使用了**不同的局部原点**。两者形状集合相同（平移后一致，单元测试
`test_srs_shapes_match` 覆盖），但每个旋转的锚点平移不同：

| 方块 | rot0 (dx,dy) | rot1 | rot2 | rot3 |
|---|---|---|---|---|
| O | (0,-1) | (0,-1) | (0,-1) | (0,-1) |
| I | (0,0) | (0,-3) | (-3,0) | (0,0) |
| T | (0,0) | (0,-2) | (-1,-1) | (0,0) |
| L | (-2,-1) | (-1,0) | (0,0) | (1,-2) |
| J | (0,-1) | (-1,-2) | (0,0) | (0,0) |
| S | (-1,-1) | (0,-1) | (-1,0) | (1,-1) |
| Z | (1,-1) | (-1,-2) | (-1,0) | (0,0) |

SRS 的踢墙表是**绝对锚点位移**，锚点平移不一致时，同样的 `(dx,dy)` 产生的实际
格子位移也不同。因此参考 BFS 能到达的 528 个落点，本项目 `TetrisNode::rotate`
+ 踢墙表走不到——它们**不是本游戏里可执行的动作**，直接用 `make_path` 播放会
落点偏离或操作失败。

另外 5 个 T-Spin 标记差异来自判定方式：本项目用 `lastRotate/spin/mini` 标记，
参考实现用 kick index + 四角占用；只在少数边角状态上不同。

---

## 4. 结论与建议

1. **保留 `Search::search` 作为唯一落点枚举**：更快、无重复 footprint、与游戏
   实际旋转/踢墙一致。
2. SRS BFS 作为**参考实现/诊断工具**保留在 `srs` 命名空间和 `placement_bench`
   里，不接入 `TetrisEnv`。
3. 若将来要统一到官方 SRS，需要先把 `TetrisNode` 的四套旋转表改成统一锚点并
   重验踢墙表，再谈用 BFS 替换；这属于“场地/落点算法”的大改，见
   [TODO-PW-HBTS.md](TODO-PW-HBTS.md) 第 2、13 项。
