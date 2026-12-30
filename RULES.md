# TetrisBot 工程规则（RULES）

> 本文件是**硬性规则**，与 `cmake/Rules.cmake` 中的构建实现一一对应。
> 改代码或加文件前先读这一页。

---

## 0. 模块地图

```
utils.aver            deps/cluster-utils/src/modules/aver.hpp         aver::verify（编译期 + 运行期断言）
utils.primitives      deps/cluster-utils/src/modules/primitives.hpp   mpmc_queue / mpmc_pool_resource / atomic16
utils.property        deps/cluster-utils/src/modules/property.hpp     common::Property（统一属性管理；值形态与 Property<T&> 引用视图）
utils.concurrency     deps/cluster-utils/src/modules/concurrency.hpp  async::thread_pool（线程池，替代旧 dp.thread_pool）
utils.console         deps/cluster-utils/src/modules/console.hpp      utils::console（异步 + 格式化打印）
utils.timer           deps/cluster-utils/src/modules/timer.hpp        线程级定时器（替代旧 3rdparty/timer.hpp）
utils.lazy            deps/cluster-utils/src/modules/lazy.hpp         惰性并行求值
utils.fatal_trap      deps/fatal_trap.hpp                             崩溃/断言钩子（Windows，模块私有区自动安装）

traits               3rdparty/traits.h           编译期 / 模板元编程精简工具集

Tetris               src/tetris/tetris.h         主模块，重导出五个分区
├─ Tetris:Base       src/tetris/tetrisBase.h    零分配竖板棋盘 / 统一 SRS / 位并行落点枚举
├─ Tetris:NNUE       src/tetris/tetrisNNUE.h    AVX2 SIMD NNUE 推理引擎与线程安全 TDAT Writer
├─ Tetris:Eval       src/tetris/tetrisEval.h    双轨启发式评估 / 地形特征 / T-Slot 扫描 / 评估 TT
├─ Tetris:Core       src/tetris/tetrisCore.h    缓存加速 PW-HBTS 搜索树 / Env / 调度器
└─ Tetris:Game       src/tetris/tetrisGame.h    7-Bag / Hold / 录制 / 模式 / 游戏状态机
   实现单元：src/tetris/tetrisBase.cpp、src/tetris/tetrisGame.cpp（`module Tetris;`）

bridge               src/bridge/                MisaMino / ZZZ 桥接（misamino_server / misamino_bridge_x86 / zzz_worker_x86）
bot_demo             src/bot.cpp                可执行目标（对战演示）
unit_tests           test/unit/test_tetris.cpp  单元测试
```

依赖方向（单向，禁止回指）：

```
utils.*  ←  traits  ←  Tetris:Base  ←  Tetris:NNUE  ←  Tetris:Eval  ←  Tetris:Core / Tetris:Game  ←  Tetris  ←  bot_demo / unit_tests
```

---

## RULE-1 文件名保持 `.h` / `.hpp` / `.cpp`

* **禁止**引入 `.cppm` / `.ixx`。
* 模块接口单元就是原来的 `.h` / `.hpp` 文件：在 CMake 里用
  `FILE_SET CXX_MODULES` 声明，并由 `add_module_units()` 统一设置 `LANGUAGE CXX`
  （否则 CMake 会把 `.h` 当纯头文件，报 "not scheduled for compilation"）。
* 分区接口单元 = `tetrisBase.h` / `tetrisNNUE.h` / `tetrisEval.h` / `tetrisCore.h` / `tetrisGame.h`；
  主模块实现单元 = `tetrisBase.cpp` / `tetrisGame.cpp`（`module Tetris;`）。
* 注意：**模块分区不能有独立的实现单元**（`module Tetris:Base;` 写在 .cpp 里会被
  MSVC 判成“不是接口单元”，C7620）。分区里的实体统一由主模块实现单元定义。

## RULE-2 一切皆模块：需要用的 `export`，其它一律 `import`

* 每个头文件都是模块接口单元：`export module X;` + `export import std;` + `import ...`。
* 需要给外部用的实体加 `export`；实现细节不加。
* **私有模块片段** `module :private;` 只允许出现在主接口单元、且必须在文件末尾，
  用来放“完全不想让导入方看到”的实现对象。目前用于 `utils.fatal_trap` 的自动安装对象；
  其它模块的内部实现保持“在模块净区但不 export”即可（类成员无法跨 `module :private;` 拆分）。
* 禁止 `#include "xxx.h"` 引入本项目头文件；改为 `import X;`。

## RULE-3 一律 `import std;`，禁止散落的 std 头文件

* 模块净区里不允许 `#include <vector>` 之类。
* 需要宏 / 系统 API 的旧头，放进 `module;` **全局模块片段**（旧头文件原料区）：
  `windows.h`、`dbghelp.h`、`crtdbg.h`、`intrin.h`、`<version>`、`<stdint.h>` 等。
* `import std;` 不提供全局命名空间里的 C 名字（如 `size_t`、`stderr`），
  必须写 `std::size_t` / `std::cerr`。

## RULE-4 `traits.h` 只放编译期 / 模板元编程

* `3rdparty/traits.h`（模块 `traits`）只允许：类型萃取、可变参数展开、编译期序列、
  编译期数组、`constexpr` 工具函数与字面量（`BitCount`、`operator""_r`、`InitClass`）。
* 文件名叫 `traits.h` 而非 `tool.h`：避免和存放运行期组件的 `3rdparty/tool/` 目录重名。
* **运行期组件一律拆到 `3rdparty/tool/` 下并各自成模块**（见模块地图）：
  容器、同步原语、无锁栈、协程、位运算分别位于
  `containers.h` / `sync.h` / `stack.h` / `coro.h` / `bitwise.h`。
* 新增运行期组件时，同样在 `3rdparty/tool/` 下新建文件并注册到 `CMakeLists.txt`，
  不要再往 `traits.h` 里堆。

## RULE-5 `source_group_by_dir` 必须存在并生效

* 宏定义在 `cmake/Rules.cmake`，**每个 target 都必须调用一次**，
  这样在 Visual Studio 里能看到按真实目录树的分组（如 `Sources\src\tetris`）。
* 新增 target 时忘记调用 → 视为违规。

## RULE-6 所有打印必须走 `utils::console`

* 它是异步的（打印线程 + 落盘线程 + 回放线程），自带 `std::format` 格式化，
  调试输出不会拖慢搜索。
* 用法：`utils::console("nodes: {}\n", count);`
* 禁止 `std::cout` / `std::cerr` / `printf` 直接打印。
* 配置项全部是 `common::Property`（不再有 set_xxx / get_xxx）：

```cpp
utils::log().prefix          = "[bot] ";
utils::log().cout_color      = "";        // 关掉 ANSI 颜色
utils::log().source_location = true;      // 打印 [文件:行:列 函数]
utils::log().memory_budget   = utils::usage<utils::mb>(64);
```

### ANSI 转义码与文件流

* 输出到 **非 `std::cout` / `std::cerr` 的流**（文件、`ostringstream`）时，
  默认**过滤 ANSI 转义码**，避免日志文件里出现 `\033[0K`、`\033[93m` 这类噪音。
* 这是**编译期**开关：`utils::strip_ansi_for_file_stream`（`constexpr bool`，默认 `true`）。
  构建期可用 `-DTETRIS_STRIP_ANSI_IN_FILE_LOGS=OFF`（或直接定义
  `UTILS_CONSOLE_STRIP_ANSI_FOR_FILE=0`）关闭过滤，保留原始转义码。
* 控制台（cout/cerr）输出不受影响，颜色照常生效。

## RULE-7 断言必须走 `aver::verify`

* 支持运行期与编译期，Release 下不会被忽略：

```cpp
constexpr bool ok = aver::verify(1 + 1 == 2);          // 编译期
aver::verify(ptr != nullptr, "ptr 不能为空");           // 运行期（失败 → 退出并打印现场）
```

* 禁止 `assert` / `std::exit(-1)` 作为断言手段。

## RULE-8 测试统一放 `test/unit/`，且必须装 `fatal_trap` 钩子

* 每个测试 TU 必须 `import utils.fatal_trap;`，并在 `main` 里调用
  `utils::fatal::Install()`（导入时已自动安装，显式调用幂等）。
* 作用：把 CRT 断言 / 无效参数 / purecall / SEH / `std::terminate` 变成
  **确定退出码 + 调用栈证据**（写 stderr 与 exe 同目录 `fatal_trap.txt`），
  不再弹 "Debug Assertion Failed" 把进程挂死。
* `test/exp/` 是**诊断实验台**（`bot_experiment`），不属于单元测试，不参与 `ctest`；
  它同样导入 `utils.fatal_trap` 以获得崩溃现场。

## RULE-9 源码编码：UTF-8 **带 BOM**，禁止用 PowerShell / Python 文本改写

* 所有 `.h` / `.hpp` / `.cpp` 保存为 **UTF-8 with BOM**：
  BOM 让 Visual Studio 按 UTF-8 打开，中文注释不会显示成 `鈥斺€?` 这类乱码；
  编译器侧由 `/utf-8`（`enable_project_warnings()` 统一设置）保证语义一致。
* **不要**用 `Get-Content` / `Set-Content`、Python 文本脚本去批量替换源码：
  它们在 GBK 与 UTF-8 之间转码会破坏中文注释和换行（本仓库已经踩过坑）。
* 确需批量处理时只做**字节级**操作（不 decode、不 encode 文本），
  改完必须重新校验：严格 UTF-8 解码通过、无 `U+FFFD`、无 `鈥/銆/鍚` 等乱码特征。
* 有些编辑器/工具保存时会**丢掉 BOM**：每次大改后用下面这段纯字节检查补齐
  （先确认能严格 UTF-8 解码，再在开头拼 `EF BB BF`）：

```powershell
# 只读检查：列出缺 BOM 的源文件
Get-ChildItem -Recurse -Include *.h,*.hpp,*.cpp | ForEach-Object {
    if ((Get-Content -Encoding Byte -TotalCount 3 $_.FullName) -join ',' -ne '239,187,191') { $_.FullName }
}
```

---

## RULE-10 地形 row 测试必须 top-down、换行对齐、人类可读

* 地形 fixture 的 `rows` 按**从上到下**书写：`rows[0]` 是最顶行，`rows[1]` 往下；
  应用到棋盘时用 `map.set_row(top - i, rows[i])`，其中 `top = rows.size() - 1`。
* **每行一个 `0b` 字面量，单独换行**，行尾用注释标出 `yN 顶` / `yN 底`；
  禁止把整个地形压成一行数组，禁止不对齐的逗号堆。
* `0b` 位序固定：**最右位 = x=0 = 棋盘最左列**，最左位 = x=9 = 最右列。
* 新增地形测试必须附一行“从下往上看”的棋盘示意或等价注释，方便人工核对；
  没有对齐换行和位序注释的 fixture 视为不合格。

## RULE-11 `ref/` 是只读参考，修改必须先获得用户授权

* `ref/` 下的 `pw-hbts-mcts.hpp`、训练脚本、设计文档是**参考/上游材料**，
  Agent 不得自行修改、格式化、重命名或删除。
* 若确实需要修改 `ref/`（例如用户要求同步新版本），必须先明确询问用户并得到授权；
  未授权时只能读取、对比、复制到项目侧实现。
* 用户重新粘贴参考文件后，以粘贴版本为准；项目侧通过移植/适配跟进，
  不直接改 `ref/`。
* 本规则优先级高于“顺手格式化/修复”。

## RULE-12 必须保持纯 PW-HBTS 搜索架构（根基不可动摇）

* 本项目的核心搜索架构**永远是纯 `PW-HBTS`（Progressive Widening Hierarchical Bayesian Thompson Sampling，即 `TreeContext` + `DynamicTree` + 贝叶斯汤普森采样 + 渐进加宽 + 搜索树继承 + AVX2 稀疏 NNUE）**，这是不可动摇的根基。
* **严禁**引入、替换或绕道使用 Beam Search（束搜索）、Alpha-Beta、Minimax 或其它非 `PW-HBTS` 搜索引擎；无论是 MisaMino 实战服务、DLL 插件、训练数据采样、量化评估还是 1v1 对抗擂台赛，所有决策都必须 100% 经由 `PW-HBTS` 完成。
* 所有算力与棋力突破必须立足于 `PW-HBTS` 自身演进：树结构与缓存加速、贝叶斯采样与 Bellman-Thompson 回传、视界求解、跨步树继承、NNUE 价值/策略表征学习，以及对抗课程与 AlphaZero 自我博弈螺旋进化。

## RULE-13 现代 C++23 风格：优先 `std::ranges` / `std::views` 惰性求值与管道链式组合

* 对定长数组、裸指针切片（`std::views::counted`）、棋盘列/行与位掩码的遍历、过滤、映射、邻接差分与规约，**优先使用 C++23 `std::ranges` 算法与 `std::views` 惰性管道（`|` 链式组合）**，避免散落的手写下标 `for` 循环与重复三元嵌套（模块分区内优先 `std::views::counted(ptr, n)` 而非静态长度 `std::span<T, N>{ptr, N}`，以规避 MSVC IFC 导入 `C1116`）：
  * 视图组合：`std::views::iota`、`filter`、`transform`、`enumerate`、`adjacent<N>`、`pairwise_transform`、`take`、`take_while` 等；位掩码遍历可封装零开销 `std::ranges::view_interface`（如 `Tetris:Eval` 的 `detail::BitIndices`）。
  * 终端求值：`std::ranges::fold_left`、`max`、`min_element`、`any_of`、`all_of`、`none_of`、`count_if`、`contains`、`copy` / `copy_n`、`transform` 及单子式 `std::optional::and_then` / `or_else`。
* **零分配与热路径约束**：视图链必须保持**完全惰性、零堆分配、零中间容器拷贝**（禁止为了使用 ranges 而构造临时 `std::vector`）；对高频热路径（如每节点调用的洞统计、井深、凹凸、深沟惩罚），优先使用**定长连续视图**（`iota | transform | fold_left`、`counted | pairwise_transform | fold_left`、`ranges::for_each` / `ranges::find_if` / 轻量 `first_map`），避免在热循环里叠加 `std::views::filter`（MSVC 缓存迭代器会阻碍循环展开）或按值 `fold_left` 传递大结构体；改动热路径后必须运行单元测试与 `bench100` 校验数值等价且吞吐不退化。
* **合理边界**：强状态机早停循环、SIMD 手工向量化内核（如 `Tetris:NNUE` 的 AVX2 内循环）或带复杂多路副作用的树展开逻辑，可保留显式循环以保障可读性与极限性能。

## RULE-14 `tetris_ai_runner/` 只读研究边界与独立评估灵魂

* 根目录的 `tetris_ai_runner/`（`zzz_toj_v08` 参考源码）**严禁被 Git 追踪**（已写入 `.gitignore`），严禁修改，也严禁作为本项目的任何编译或运行依赖。
* 对接 `zzz_toj_v08` 对战/采样/评测**必须始终走独立 DLL 桥接**（`src/bridge/zzz_worker_x86.cpp` 托管 `zzz_toj_v08.dll`），与 `tetris_ai_runner/` 完全解耦。
* 研究 `zzz_toj_v08` 评估系统仅限提炼特征维度与博弈洞察，**严禁源码级复刻或照搬其公式与权重参数**；本项目必须坚持自有评估参数体系、双轨 Bellman 评分、C++23 `ranges` 现代风格与纯 `PW-HBTS` + NNUE 架构，保持独立灵魂并在实战评估与对局胜率上追近乃至超越对手。

## RULE-15 PW-HBTS 无限时间渐近完备性（严格对齐 `ref` C7/C10，无遗漏展开、无节点饿死）

* **禁止永久丢弃合法落点**：节点热缓存（如 32 槽位）仅作先验排序加速，超出热缓存的合法落点必须保留惰性溢出展开路径（`has_more_actions` + `expand_next_untried`），任何未穷举全部原始合法落点的节点禁止被提前标记为 `solved` 或 `dead`。
* **禁止对渐进加宽设硬封顶**：`Schedule::pw_limit_for(n, depth)` 与高空收缩 `eff_pw` **严禁**添加固定常数 `std::min` 封顶，必须满足 $n \to \infty$ 时 $\mathrm{pw\_limit}(n, d) \to \infty$。
* **必须保留 C10 Borel-Cantelli `anytime_eps` 完备探索底线**：$\tau(p) \le \tau_{\max}$ 与 $\kappa(p, n) \le \kappa_{\max}$ 保持有界；$\varepsilon(n) = c/\sqrt{n+1}$ 底线永不随进度 $p$ 关闭，在全部活子节点间均匀探索并配合无上界 `eff_pw(n) -> ∞` 数学保证零遗漏、零饿死（有限预算下的冷启动最小样本均衡仅允许有界辅助，绝不得替代或关闭 `anytime_eps` 与无上界渐进加宽）。
* **无限时间深度无截断**：当前确定性视界全部合法分支求解完成后，若仍有预算/时间，必须自动解除非终局 `solved` 标记并递增视界深度向开放环随机树延展。
* **单元测试硬验收**：`test/unit/test_tetris.cpp` 必须覆盖大预算下突破热缓存上限（`> 32`）展开全部合法动作且零饿死的断言，改动搜索树核心后必须通过单元测试与多随机种子胜率不倒退门禁。

## RULE-16 后端服务默认挂载局域网（`0.0.0.0`）且独立持久运行

* **默认绑定全网卡（局域网可达）**：本项目所有 Web / HTTP / SSE / 监控后端（如 `tools/live-dashboard.py`）**必须默认绑定 `--host 0.0.0.0`**（向局域网所有物理网卡开放），严禁默认仅绑定 `127.0.0.1` / `localhost`；启动日志须明确打印本机与局域网物理 IP 访问地址（避免仅输出 VPN/虚拟网卡地址）。
* **独立脱离会话后台运行**：启动前端看板与长时炼丹进程（`tools/live-dashboard.py`、`tools/train-loop.py`）时，必须以脱离当前终端/会话的独立后台进程启动（Windows 下使用 `Start-Process` 并将 stdout/stderr 重定向到 `runs/` 日志文件），防止会话关闭或空闲超时导致训练与看板被连带杀掉。
* **启动后必做局域网连通性实测**：每次拉起后端后必须用实测请求确认 `http://127.0.0.1:<port>/api/state` 与 `http://<LAN_IP>:<port>/api/state` 均返回 HTTP 200，并检查入站防火墙放行状态后再汇报给用户。

## RULE-17 PW-HBTS + MCTS 解耦架构、任意预览长度与 `@brief` 注释排版规范

* **PW-HBTS 与 MCTS 显式双层解耦**：`Tetris:Core` 必须清晰分离 **PW-HBTS 策略层**（`pw::PwHbtsPolicy`，负责渐进加宽、分层贝叶斯先验、汤普森采样、C10 `anytime_eps` 与根消偏排序）与 **MCTS 引擎层**（`mcts::MCTSEngine`，必须显式具备“选择 `selection`、扩展 `expansion`、模拟 `simulation`、回溯 `backpropagation`”四大阶段函数），并由 `TreeContext` 显式多继承融合二者（零虚表开销），禁止把两层逻辑揉成一团黑盒。
* **任意长度预览队列（`0 .. ∞` 零硬编码）**：`TetrisEnv` 与 `TetrisDelegator` 必须原生支持从 **0 预览到任意无穷长度** 的预览序列（`std::span<const Piece>`），严禁硬编码固定长度截断（如 `> 6` 或 `std::array<Piece, 8>` 上限）；5 槽滚动特征窗口仅用于 NNUE/静态特征投影，真实已知队列与确定性视界深度必须精确反映外部输入的全部预览块数。
* **函数空行与 `@brief` 注释规范**：
  * **严禁**使用 `// ======`、`// ------` 等长划线横幅分隔注释，统一采用 Doxygen `@brief` 风格。
  * **每个函数与核心结构体都必须具备 `@brief` 注释**：多行函数/结构体在上方写 `/// @brief ...`，紧贴排布的单行函数可在行尾写 `///< @brief ...`。
  * **空行排版**：除单行函数可紧贴成组外，**其余所有多行函数之间必须严格空一行**，保证源码层次清晰、美观易读。

## 构建

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\bin\Release\bot_demo.exe
```