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

## 5. 瓶颈定位：不是 `filterLookUp`

微基准（同机 Release）：

| 结构 | 构造 | 单次 set+contain |
|---|---|---|
| `filterLookUp`（稠密 bitset + `trivail_vector`） | 约 0.13 µs | **6.8 ns** |
| 手写开放寻址 flat_map（固定数组，无堆分配） | 约 0 | 6.3 ns |
| `std::unordered_set<uint32_t>` | — | 12.0 ns |

把 `Search` 的 `filterLookUp` 换成手写 flat_map 后：

- 快路径 `Search`：约 **8.4 µs**（原版约 7 µs），没有变快；
- 集合/去重语义一致（修正 `is` 变体按 `rs & 1` 索引后）；
- flat_map 的探测与 cache 行为并不比 1600 个槽位的稠密 bitset 更好。

真正的差距在**状态数**。同一个高堆盘面上（随机样本）：

| 方块 | 快速 Search 展开状态 | 完整逐格 Search 展开状态 |
|---|---|---|
| O | 15 | 280 |
| T | 76 | 1007 |
| L | 84 | 998 |

即完整枚举要多展开约 **13×** 的状态；按总耗时算，完整版约 70 µs、快速版约 7 µs。
每个状态还要做 4 个方向的 `shift` + 2 个旋转，每次 `shift` 里是 4 次
`TetrisNode::check`（地图位测试）；SRS BFS 完成同样状态空间约 26 µs，
差距主要来自 Search 的 `TetrisNode` 拷贝 / `trivail_vector` 增长 / lambda 调用，
而不是访问表。

简单窗口剪枝也验证过（只展开落点上方 W 行）：

| W | 漏点 | 耗时 |
|---|---|---|
| 4 | 287 | 29 µs |
| 8 | 141 | 37 µs |
| 16 | 0 | 60 µs |

要恢复完整集合需要 W 接近板高，省不下状态数。按“棋盘是否有洞/悬垂”分场景
（自适应）平均约 40 µs，比 SRS BFS 还慢，已否决。

另外试过“根层完整 SRS BFS + 深层快速 Search”的按深度混合：80 ms / 120 块 /
seed 2026 下攻击 78（原版 86），没有收益，未采用。

**结论**：换 `filterLookUp` 为哈希表/ flat_map 不是有效优化；要接近完整集合，
只能减少“中途高度”的状态数（混合剪枝），或直接接受 SRS BFS 的 4× 成本。

### 5.1 紧凑状态 + 屋顶支配（已落地 `Search::search_complete`）

为验证“状态表示”能省多少，先做了完整枚举原型，再落成正式 API：

- 队列状态只有 `{int16 x, int16 y, uint8 rs, uint8 lr}`（8 字节），不构造
  `TetrisNode`、不用 `std::optional`、visited 用 `uint8` 位图；
- 非 T 方块把 `lr` 归一化为 false（只有 T 的最后一转影响 T-Spin）；
- **屋顶支配**：`y > map.roof` 的状态统一夹到 `map.roof`。屋顶以上水平/旋转
  都自由，这些状态互相等价，合并不会丢落点；
- 落点用 footprint 去重，重复 footprint 保留更高 T-Spin 标记。

结果（45 盘面 × 7 方块）：

```
[compact]  only_naive=0 only_compact=0 avg=13.5us states/call=180
[complete] only_naive=0 only_complete=0 avg=15.5us   ← Search::search_complete
avg per: fast Search 5.2us, SRS BFS 19.4us
```

- 屋顶支配把状态从 1014 降到约 180，完整枚举从 43 µs 降到约 14–15 µs；
- `Search::search_complete` 与 naive 落点集合完全一致（0 差异），比 SRS BFS 还快；
- 加“按每个方块的首次接触高度跳表面”曾降到 15 µs 但漏 430 个落点，说明必须
  用**全局 roof** 做支配，不能按单个方块的局部表面跳。

生产接入：`TetrisDelegator::Config::complete_placements`（默认 `false`），
`bot_experiment --complete` 可切换。单机 120 块 / 80 ms 的 A/B：

| seed | fast 攻击 | complete 攻击 |
|---|---|---|
| 2026 | 86 | 86 |
| 12345 | 93 | 84 |
| 777 | 82 | 91 |

没有稳定收益，所以默认仍用快速 `Search`；完整枚举作为可选项保留。

### 5.2 按深度混合（`complete_depth`）

完整枚举只在根/浅层开启，深层继续用快速 Search：

```powershell
bot_experiment --mode single --ms 60 --pieces 100 --seed 2000 --complete-depth 2
```

多 seed 单机对照（100 块 / 60 ms / budget 600）：

| 模式 | 8 seed 平均攻击 | 16 seed 平均攻击（fast vs d2） |
|---|---|---|
| fast | 68 | 67（min 58 / max 74） |
| depth=2 | **72** | **69**（min 60 / max 83） |
| depth=3 | 69 | — |
| 全部完整 | 66 | — |

`depth=2`（根层 + 第 1 层完整）略有优势但样本还不够大；默认仍是 0（关闭），
建议用 `--complete-depth 2` 继续做更大样本/对战验证后再考虑改默认。

## 5.3 T-Spin `lastRotate` 回归

单元测试 `test_tspin_lastrotate_regression` 现在只保留**无满行**的 T2/T3 槽，
外加 Hard Drop Wiki 的 DT/BT Cannon 标准槽位：

| 夹具 | 期望 |
|---|---|
| `T2-a/b/c` | T-Spin Double（clear=2，`lastRotate && spin`），放置前无满行 |
| `T3-a/b/c` | T-Spin Triple（clear=3，`lastRotate && spin`），放置前无满行 |
| `DT/BT Cannon` | Wiki 标准 DT 槽位及其镜像，至少存在一个 T2/T3 |

之前用随机搜索生成、含满行的 `mixed`、`BT-like` 夹具里
含有 `0b1111111111` 满行；这些行在 `attach` 前就已经满，`attach` 会先把它们
清掉，`clear` 计数因此虚高，是**假阳性**。这些夹具已全部移除，并在每个用例
放置前断言“不允许有满行”，避免再混进来。

关键发现：快速 `Search` 曾在 mixed 盘面的同一个 `(x,y,rs)` 上给出
`clear=3, spin=true, lastRotate=false`——位置到了，但最后一步不是旋转，
会被判定成 **非 T-Spin**。原因是快速路径的 visited key 只含 `(front cell, rs)`，
旋转路径和非旋转路径被合并，`lastRotate` 丢失。

修复：`Search::search` 对 **T 块**直接转 `search_complete`（约 15 µs，只影响 T），
lastRotate 不再丢；快速路径的总漏点从 528 降到 394（`[search-vs-naive]`）。
单元测试同时验证完整枚举必须正确、快速枚举如果出现该落点则标记必须正确。

### 5.4 扩展地形：Iso / C-Spin / STSD / Imperial / DT2 / FinT

`test_terrain_suite` 用 Hard Drop Wiki 的静态地形验证 T-Spin/lastRotate：

| 地形 | 行（top-down，`0b`） |
|---|---|
| Iso-TSD | `0b0000000000, 0b0000001111, 0b0000000001, 0b0000000011, 0b1111111001, 0b1111111011` |
| C-Spin | `0b0000000000, 0b0000000000, 0b0000000011, 0b0000000001, 0b1111111101, 0b1111111001, 0b1111111101, 0b1111111011` |
| STSD | `0b0000000000, 0b0000001100, 0b1111111000, 0b1111111011, 0b1111111001, 0b1111111011` |
| Imperial Cross | `0b0000000000, 0b0000001100, 0b1111111000, 0b1111111011, 0b1111110001, 0b1111111011` |
| DT2 | `0b0000000000, 0b1100000000, 0b1110000000, 0b1100000000, 0b1101111111, 0b1000111111, 0b1101111111, 0b1100111111, 0b1101111111` |
| FinT Cannon | `0b0000000000, 0b1100000111, 0b1100000011, 0b1111111011, 0b1111000011, 0b1111000011, 0b1111001111, 0b1111011111` |

每个地形要求完整枚举和快速枚举都至少有一个 `lastRotate && spin` 的 clear=2/3 落点。
T2/T3 槽位和地形 suite 的 rows 也全部改成 `0b` 行，便于阅读。

C-Spin / STSD 都使用 Wiki 中带 `P`（幽灵 T 格）的帧：`P` 视为空，**同一行里其它空格
要填成已占用**（否则行不完整、T 落下去也消不了）；之前直接拿稀疏槽位就是踩了这个坑。
Fin-TSD 的 P 帧目前仍未找到能稳定消行的填充方式，暂不纳入强断言，避免假绿。

## 6. 可吸纳的优化点（按收益排序）## 6. 可吸纳的优化点（按收益排序）## 6. 可吸纳的优化点（按收益排序）

1. **压缩队列状态（收益最大）**：完整枚举的状态数是快速版的 13×，而队列里存的是完整
   `TetrisNode`（type/x/y/rs/step/moves/3 个 bool）。可改成 `{int16 x, int16 y, uint8 rs, uint8 lr}`
   的紧凑状态，只在产出落点时构造成 `TetrisNode`。这能同时降低拷贝、内存占用和 cache 压力。
2. **去掉 `std::optional<TetrisNode>` 的返回与拷贝**：`shift/rotate` 每个状态最多 6 次，
   改成“填充调用方给的 `TetrisNode&` 并返回 bool”，可以省掉 optional 构造和一次节点拷贝。
3. **预分配 `queue` / `result`**：按 `map.width * map.height * 4` 上限或经验值 reserve，
   避免 `trivail_vector` 在完整搜索中反复扩容。
4. **碰撞检测列掩码化**：竖板下可以把一个旋转的 4 个点按列合并成 1~4 个
   `(dx, mask)`，`check` 变成 `data[x+dx] & (mask << y)`。微基准里
   `TetrisNode::check` 约 7–14 ns/call、直接列位测试 6.4–14 ns/call，**收益不稳定**，
   只能算小优化，不能指望它解决 13× 状态数。
5. **`filterLookUp` 保持不动**：6.8 ns/op，已经比 `unordered_set`（12 ns）和手写
   flat_map（6.3 ns 但 Search 反而慢）更适合这个 1600 槽位的稠密空间。
6. **`lastRotate` 不要从状态里删**：它决定 T-Spin 判定；当前 `filterLookUp` 的 key 不含
   它，靠 `updatePosition` 对队列中的 T 节点做 `lastRotate` 升级来补。若把 lr 加进 key，
   T 状态数会翻倍，且需要同步调整 `dynamic_bitset` 容量；本轮实验因容量/索引问题崩过，
   已回滚。更稳妥的方向是保留“升级”机制，或只在 T 的结果聚合阶段用 lr 区分。

这些优化能改善常数项，但**不会改变“完整枚举多 13× 状态”的事实**；真正的 10× 差距
仍需状态级支配剪枝或接受 SRS BFS。

## 6. 结论

1. **踢墙表 / 旋转映射没有问题**，不用改 `TetrisNode` 的旋转表。
2. `Search::search` 是**有损**枚举：真实盘面上约 6% 的可行落点（528/8199）到不了；
   是否接受取决于“快 4–10 倍”与“漏落点”的取舍。
3. SRS BFS 是完整枚举，速度约 20–33 µs/次；如果决定用完整性换速度，它是现成的替换候选。
4. 若想两者兼得，需要给 Search 做一个“只在有遮挡/需要旋转时展开中间高度”的混合剪枝，
   而不是简单恢复逐格下落。
