// ============================================================================
//  Tetris:Eval —— 棋盘特征 / T-Slot / PC 跑道 / 专家动作与地形评估 / Bellman 双轨评分
// ============================================================================
export module Tetris:Eval;

export import std;
import :Base;
import :NNUE;

export namespace pw {

inline constexpr int kWidth = kBoardW;
inline constexpr int kVisibleH = ::kVisibleH;
inline constexpr int kTotalH = kBoardH;

constexpr int piece_id(Piece p) noexcept { return piece_to_ref_id(p); }
constexpr Piece piece_from_id(int id) noexcept { return piece_from_ref_id(id); }

// Board 统一为 TetrisMap 的轻量视图（保留兼容接口，零拷贝负担）
struct Board {
	std::array<std::uint64_t, kWidth> cols{};
	std::array<int, kWidth> heights{};

	static Board from(const TetrisMap& map) noexcept {
		Board b{};
		std::ranges::copy_n(map.data, kWidth, b.cols.begin());
		std::ranges::copy_n(map.top, kWidth, b.heights.begin());
		return b;
	}
	[[nodiscard]] TetrisMap to_map() const noexcept {
		TetrisMap m(kWidth, kTotalH);
		std::ranges::copy(cols, m.data);
		std::ranges::copy(heights, m.top);
		m.roof = (std::max)(0, std::ranges::max(heights));
		m.count = count();
		return m;
	}
	void recompute_heights() noexcept {
		std::ranges::transform(cols, heights.begin(),
			[](std::uint64_t c) noexcept { return 64 - std::countl_zero(c); });
	}
	[[nodiscard]] bool is_occupied(int x, int y) const noexcept {
		return (static_cast<unsigned>(x) >= kWidth || static_cast<unsigned>(y) >= kTotalH)
			? true : (((cols[x] >> y) & 1ULL) != 0ULL);
	}
	[[nodiscard]] bool is_air_or_empty(int x, int y) const noexcept {
		return (static_cast<unsigned>(x) >= kWidth || y < 0)
			? false : (y >= kTotalH ? true : (((cols[x] >> y) & 1ULL) == 0ULL));
	}
	[[nodiscard]] int count() const noexcept {
		return std::ranges::fold_left(
			cols | std::views::transform([](std::uint64_t c) noexcept { return std::popcount(c); }),
			0, std::plus{});
	}
	[[nodiscard]] bool empty() const noexcept {
		return std::ranges::none_of(cols, [](std::uint64_t c) noexcept { return c != 0ULL; });
	}
	[[nodiscard]] std::uint64_t hash64(std::uint64_t ctx) const noexcept {
		const std::uint64_t h = std::ranges::fold_left(
			cols | std::views::enumerate,
			TetrisMap::splitmix64(ctx),
			[](std::uint64_t acc, auto iv) noexcept {
				const auto [i, col] = iv;
				return TetrisMap::splitmix64(
					acc ^ (col + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1)));
			});
		return h ? h : 1ULL;
	}
	int clear() noexcept {
		TetrisMap tmp;
		std::ranges::copy(cols, tmp.data);
		const int c = tmp.clear_lines();
		if (c) {
			std::ranges::copy_n(tmp.data, kWidth, cols.begin());
			std::ranges::copy_n(tmp.top, kWidth, heights.begin());
		}
		return c;
	}
	void place(const TetrisNode& land) noexcept {
		auto valid_cells = land.data().points
			| std::views::transform([&](const auto& pt) noexcept {
				return std::pair{ land.x + pt.x, land.y + pt.y };
			})
			| std::views::filter([](auto xy) noexcept {
				return static_cast<unsigned>(xy.first) < kWidth && static_cast<unsigned>(xy.second) < 64U;
			});
		for (const auto [x, y] : valid_cells) cols[x] |= (1ULL << y);
		recompute_heights();
	}
};

// ---------------------------------------------------------------------------
//  动态危急高度计算：绝不硬编码 16，严格定义为“方块出生底行下方 4 行”
//    spawn_bottom_y(H, dy) = H - 2 + dy（与 TetrisNode::spawn + kSpawn 100% 一致；
//    标准 10×40 + dySpawn=-18 时出生底行 y=20 -> critical_height = 16）
// ---------------------------------------------------------------------------
export [[nodiscard]] constexpr int spawn_bottom_y(int map_height, int dy_spawn) noexcept {
	return map_height - 2 + dy_spawn;
}
export [[nodiscard]] constexpr int compute_critical_height(int map_height, int dy_spawn) noexcept {
	return (std::max)(4, spawn_bottom_y(map_height, dy_spawn) - 4);
}

// ---------------------------------------------------------------------------
//  正交精简专家评估权重（零双重计费：Terrain 专职地形/槽位/PC/战略留子，Action 专职攻击/B2B/Combo/连消）
// ---------------------------------------------------------------------------
struct Weights {
	int critical_height = compute_critical_height(kTotalH, kDefaultDySpawn); // 动态：出生位置下方 4 行
	int cheese_height = (std::max)(4, compute_critical_height(kTotalH, kDefaultDySpawn) - 6);
	int cheese_pending = 4;

	static constexpr Weights for_board(int map_height, int dy_spawn) noexcept {
		Weights w{};
		w.critical_height = compute_critical_height(map_height, dy_spawn);
		w.cheese_height = (std::max)(4, w.critical_height - 6);
		return w;
	}

	// ---- 1) 地形轨：T-Slot / 复合槽 / PC 跑道 / 战略留子（严控纸面槽分 <= 真实 TSD 引爆 52%，杜绝视界屯槽与废 T 盖帽） ----
	int tslot_safe[4] = { 340, 880, 2150, 3400 };
	int tslot_cheese[4] = { 100, 480, 1400, 2300 };
	int compound_tslot_bonus = 1250; // 每层复合 T-Slot 链（STSD / Imperial Cross / DT / BT / C-Spin）
	int compound_bridge_bonus = 450; // 1 层成型 T-Slot 下方已露出第 2 层屋檐的过渡桥梁奖励
	int tst_setup_bonus = 480;       // 3 行深竖井 + 单侧凸耳 TST 预构奖励（配合 g_tst_setup 正交进化）
	int t_valley_safe = 90, t_valley_cheese = 42;
	int t_partial_overhang_relief = 320; // 单侧 T 槽屋檐成形时的空洞惩罚独立豁免，平滑预构 T2 梯度
	int pc_runway[9] = { 0, 4800, 3000, 2050, 1400, 960, 660, 440, 280 };
	int hold_t_reserve = 520, hold_i_reserve = 195;

	// ---- 2) 地形轨：高度与出生区安全 ----
	int height_safe = -46, height_cheese = -59, height_critical = -71;
	int height_over_mid = -74, height_over_crit = -103, spawn_over_warn = -155, pending_penalty = -210;

	// ---- 3) 地形轨：横纵光滑度、主开井奖励与孤立次级井 ----
	int transition_safe = -83, transition_critical = -134;
	int open_well_bonus = 60; // 主开井每行奖励（最多 4 行，安全/中盘生效）
	int vert_trans_safe = -150, vert_trans_cheese = -190, vert_trans_critical = -240;
	int sec_well_safe = -60, sec_well_cheese = -76, sec_well_critical = -98;
	int leaf_b2b_bonus = 118;   // 视界叶节点保 B2B 延续势能（配合 leaf_b2b_bonus 正交进化）
	int leaf_combo_bonus = 38;  // 视界叶节点连击延续势能（仅 ren>=2 时计一次）
	int clear_ready_bonus = 0;  // 中高盘面/受压时 O(1) 1 步可消（clear_dist==1）可及性奖惩（进化基因可调）

	// ---- 4) 地形轨：正交空洞与掩埋簇（结合 Gen-3 实测涨胜率方向强化顶洞/垃圾井压块纪律） ----
	int cavities_safe = -404, cavities_cheese = -497, cavities_critical = -745;
	int hole_lines_safe = -374, hole_lines_cheese = -452, hole_lines_critical = -561;
	int overhangs_safe = -191, overhangs_cheese = -255, overhangs_critical = -408;
	int blocker_safe = -165, blocker_cheese = -270, blocker_critical = -450;
	int extra_blocker_safe = -93, extra_blocker_cheese = -152, extra_blocker_critical = -263;
	int garb_blk_safe = -42, garb_blk_cheese = -70, garb_blk_critical = -95;
	int garb_open_safe = 34, garb_open_cheese = 60, garb_open_critical = 80;

	// ---- 5) 动作轨：攻击 / B2B / Combo / 消行 / T-Mini 保 B2B / 留子纪律 ----
	int pc_bonus = 5000;
	int ts_action_safe[3] = { 655, 3250, 6300 };
	int ts_action_cheese[3] = { 826, 3250, 6080 };
	int mini_critical = 140, mini_cheese = 95, mini_safe2 = 160, mini_safe1 = -60;
	int mini_b2b_bonus = 280; // T-Spin Mini 保/续 B2B 战术奖励（补齐 T-Mini 1.68 vs ZZZ 4.59 差距）
	int tetris_bonus = 1002, clear_critical = 280, clear_cheese = 165;
	int safe_clear[3] = { -554, -467, -204 };
	int dirty_clear[3] = { -45, -25, 0 }; // 存在空洞时果断下挖解封，抑制低效碎双消
	int pending_cancel = 220, canceled_bonus = 575;
	int combo_safe = 442, combo_cheese = 400, combo_tetris = 733;
	int b2b_hit_safe = 640, b2b_hit_cheese = 490;
	int b2b_break_safe = -410, b2b_break_cheese = -236;
	int t_penalty_safe = -920, t_penalty_cheese = -380;
	int i_penalty = -188, hold_penalty = -28, sent_weight = 552;
	int soft_drop_base = -45, soft_drop_step = -5, soft_drop_cap = -120;
	int low_burn_bonus = 45;
};

namespace detail {
inline constexpr auto kCols = std::views::iota(0, kWidth);
inline constexpr auto kInnerCols = std::views::iota(1, kWidth - 1);

// 零分配惰性位索引视图：按最低置位顺序产出 bit index（等价 tzcnt + blsr，可无缝接入 | views 管道）
class BitIndices : public std::ranges::view_interface<BitIndices> {
	std::uint64_t mask_ = 0ULL;
public:
	struct Sentinel {};
	struct Iterator {
		using difference_type = std::ptrdiff_t;
		using value_type = int;
		std::uint64_t rem = 0ULL;

		[[nodiscard]] constexpr int operator*() const noexcept { return std::countr_zero(rem); }
		constexpr Iterator& operator++() noexcept { rem &= rem - 1ULL; return *this; }
		constexpr Iterator operator++(int) noexcept { auto tmp = *this; ++(*this); return tmp; }
		[[nodiscard]] constexpr bool operator==(const Iterator&) const noexcept = default;
		[[nodiscard]] constexpr bool operator==(Sentinel) const noexcept { return rem == 0ULL; }
	};

	constexpr BitIndices() noexcept = default;
	constexpr explicit BitIndices(std::uint64_t mask) noexcept : mask_(mask) {}
	[[nodiscard]] constexpr Iterator begin() const noexcept { return Iterator{ mask_ }; }
	[[nodiscard]] constexpr Sentinel end() const noexcept { return {}; }
};
static_assert(std::ranges::forward_range<BitIndices> && std::ranges::view<BitIndices>);

[[nodiscard]] constexpr BitIndices bit_indices(std::uint64_t mask) noexcept { return BitIndices{ mask }; }

// 惰性短接：沿视图顺序映射并在首个命中值时立刻返回（零 filter_view 缓存开销）
template <std::ranges::input_range R, typename Fn>
[[nodiscard]] constexpr auto first_map(R&& r, Fn&& fn) noexcept {
	using Opt = std::invoke_result_t<Fn&, std::ranges::range_reference_t<R>>;
	for (auto&& v : r) {
		if (auto res = fn(v)) return res;
	}
	return Opt{};
}

// 惰性短接提取视图首个元素（零拷贝、命中即停）
template <std::ranges::input_range R>
[[nodiscard]] constexpr auto first_of(R&& r) noexcept -> std::optional<std::ranges::range_value_t<R>> {
	if (auto it = std::ranges::begin(r); it != std::ranges::end(r)) return *it;
	return std::nullopt;
}

template <typename T>
[[nodiscard]] constexpr T tier_pick(int tier, T safe, T cheese, T crit) noexcept {
	return tier == 2 ? crit : (tier == 1 ? cheese : safe);
}

// 单遍位并行提取“恰有 1 列为空（9/10 满）”的洁净 TOJ 垃圾/消行掩码
[[nodiscard]] inline constexpr std::uint64_t clean9_rows_mask(const std::uint64_t* cols) noexcept {
	const auto [z1, z2] = std::ranges::fold_left(
		std::views::counted(cols, kWidth) | std::views::transform([](std::uint64_t c) noexcept { return ~c; }),
		std::pair<std::uint64_t, std::uint64_t>{ 0ULL, 0ULL },
		[](auto acc, std::uint64_t e) noexcept {
			return std::pair{ acc.first | e, acc.second | (acc.first & e) };
		});
	return z1 & ~z2;
}

inline int tier_of(int mh, int pend, const Weights& w) noexcept {
	if (mh >= w.critical_height) return 2;
	if (mh >= w.cheese_height) return 1;
	// 低盘面（如 mh=4, pend=4）保持安全档保 B2B 高 APL，绝不因少量待发垃圾恐慌乱消单/双行！
	if (pend >= w.cheese_pending && mh + pend >= w.cheese_height + 2) return 1;
	return 0;
}

inline std::pair<int, int> get_well_raw(const std::uint64_t cols[10], const int h[10]) noexcept {
	const auto hs = std::views::counted(h, kWidth);
	const int wx = static_cast<int>(std::ranges::min_element(hs) - hs.begin());
	auto wall_cols = kCols | std::views::transform([cols, wx](int i) noexcept {
		return i == wx ? ~0ULL : cols[i];
	});
	const std::uint64_t m = std::ranges::fold_left(wall_cols, ~0ULL, std::bit_and{});
	return { std::countr_one(m >> h[wx]), wx };
}

inline std::pair<int, int> get_well(const Board& cb, const int h[10]) noexcept {
	return get_well_raw(cb.cols.data(), h);
}

inline int get_transition_raw(const std::uint64_t cols[10], int mh) noexcept {
	if (mh <= 0) return 0;
	const auto cs = std::views::counted(cols, kWidth);
	const std::uint64_t wm = (1ULL << mh) - 1ULL;
	const int wall_edges = std::popcount((~cs.front()) & wm) + std::popcount((~cs.back()) & wm);
	auto inner_xors = cs | std::views::pairwise_transform(
		[](std::uint64_t a, std::uint64_t b) noexcept { return std::popcount(a ^ b); });
	return std::ranges::fold_left(inner_xors, wall_edges, std::plus{});
}

// 纵向空实翻转超额数（位并行列运算：无洞列恒为 1，扣除 kWidth 后无洞盘面恒为 0，每处垂直断层 +2）
inline int get_vert_trans_excess_raw(const std::uint64_t cols[10], int mh) noexcept {
	if (mh <= 0) return 0;
	const std::uint64_t mask = (mh >= 63) ? ~0ULL : ((1ULL << (mh + 1)) - 1ULL);
	auto col_vtrans = std::views::counted(cols, kWidth)
		| std::views::transform([mask](std::uint64_t c) noexcept {
			return std::popcount((c ^ ((c << 1) | 1ULL)) & mask);
		});
	return (std::max)(0, std::ranges::fold_left(col_vtrans, 0, std::plus{}) - kWidth);
}

// 非主井次级 1 格深井三角累积惩罚（位并行识别左右夹壁的孤立竖缝，抑制碎片化 I 依赖）
/// @brief 统计除主井 wx 与可选豁免列 exempt_x 之外的孤立次级井惩罚和
inline int get_sec_well_sum_raw(const std::uint64_t cols[10], const int h[10], int wx, int mh, int exempt_x = -1) noexcept {
	if (mh <= 1) return 0;
	const std::uint64_t cap = (mh >= 63) ? ~0ULL : ((1ULL << mh) - 1ULL);
	auto col_wells = kCols | std::views::transform([cols, h, wx, exempt_x, cap](int x) noexcept {
		if (x == wx || x == exempt_x) return 0;
		const std::uint64_t l = (x > 0) ? cols[x - 1] : cap;
		const std::uint64_t r = (x < kWidth - 1) ? cols[x + 1] : cap;
		const int d = (std::min)(6, std::countr_one((((~cols[x]) & l & r & cap) >> h[x])));
		return d * (d + 1) / 2;
	});
	return std::ranges::fold_left(col_wells, 0, std::plus{});
}

struct HoleMetrics {
	int cavities = 0, overhangs = 0, top_blocker = 0, hole_lines = 0;
	int extra_blocker = 0, garb_blk = 0;
};

struct FastHoleStats {
	int roof_holes = 0;
	int raw_holes = 0;
	int self_holes = 0;
	int top_hole_blk = 0;
	std::uint16_t roof_hcols = 0U;
	std::uint16_t empty_hcols = 0U;
	std::uint64_t clean9_rows = 0ULL;
};

// 单遍 10 列位并行洞统计（一次产出 roof_holes / raw_holes / self_holes / top_hole_blk / roof_hcols / empty_hcols / clean9_rows）
inline FastHoleStats compute_fast_hole_stats(const TetrisMap& m) noexcept {
	FastHoleStats fs{};
	fs.clean9_rows = clean9_rows_mask(m.data);
	int top_hy = -1;
	std::ranges::for_each(kCols, [&](int x) noexcept {
		if (m.top[x] <= 1) return;
		const std::uint64_t col = m.data[x];
		const std::uint64_t below = (1ULL << m.top[x]) - 1ULL;
		const std::uint64_t empty = (~col) & below;
		if (!empty) return;
		const auto col_bit = static_cast<std::uint16_t>(1U << x);
		fs.empty_hcols |= col_bit;
		fs.raw_holes += std::popcount(empty);
		if (const std::uint64_t rh = empty & (col >> 1)) {
			fs.roof_holes += std::popcount(rh);
			fs.roof_hcols |= col_bit;
			const int hy = 63 - std::countl_zero(rh);
			const int blk = m.top[x] - 1 - hy;
			if (hy > top_hy || (hy == top_hy && blk < fs.top_hole_blk)) {
				top_hy = hy;
				fs.top_hole_blk = blk;
			}
		}
		fs.self_holes += std::popcount(empty & ~fs.clean9_rows);
	});
	return fs;
}

inline HoleMetrics get_hole_metrics_raw(const std::uint64_t cols[10], const int h[10], int /*wx*/,
	const std::uint64_t* pre_clean9 = nullptr, std::uint16_t empty_hcols = 0x3FFU) noexcept {
	if (empty_hcols == 0U) return {};
	const std::uint64_t clean9_rows = pre_clean9 ? *pre_clean9 : clean9_rows_mask(cols);

	int cavities = 0, overhangs = 0;
	int top_cav_y = -1, top_blocker = 0, sum_blk = 0;
	int top_garb_y = -1, garb_blk = 0;
	std::uint64_t cav_rows = 0ULL;

	std::ranges::for_each(bit_indices(empty_hcols), [&](int x) noexcept {
		if (h[x] <= 1) return;
		const std::uint64_t holes_mask = (~cols[x]) & ((1ULL << h[x]) - 1ULL);
		std::ranges::for_each(bit_indices(holes_mask), [&](int y) noexcept {
			const int blk = h[x] - 1 - y;
			const bool is_roof = ((cols[x] >> (y + 1)) & 1ULL) != 0ULL;
			const bool adj_open = (x > 0 && h[x - 1] <= y) || (x < 9 && h[x + 1] <= y);
			if (is_roof && blk == 1 && adj_open) {
				++overhangs;
				return;
			}
			cav_rows |= (1ULL << y);
			const bool row_clean9 = ((clean9_rows >> y) & 1ULL) != 0ULL;
			if (is_roof && row_clean9) {
				const int gb = (std::min)(blk, 6);
				if (y > top_garb_y || (y == top_garb_y && gb < garb_blk)) {
					top_garb_y = y;
					garb_blk = gb;
				}
			}
			const bool is_clean_garb_cont = !is_roof && row_clean9 && (((clean9_rows >> (y + 1)) & 1ULL) != 0ULL);
			if (!is_clean_garb_cont) {
				++cavities;
				const int cblk = (std::min)(blk, 6);
				sum_blk += cblk;
				if (y > top_cav_y || (y == top_cav_y && cblk < top_blocker)) {
					top_cav_y = y;
					top_blocker = cblk;
				}
			}
			else if (blk >= 2) {
				// 连续洁净垃圾纵洞（压深 >= 2）仅计 1 单位轻度压块，等价原 cover 量纲且不误伤 1 格浅压洁净燃料
				sum_blk += 1;
			}
		});
	});

	const int extra_blocker = (std::max)(0, sum_blk - top_blocker);
	return { cavities, overhangs, top_blocker, std::popcount(cav_rows), extra_blocker, garb_blk };
}

inline HoleMetrics get_hole_metrics(const Board& cb, const int h[10], int wx,
	const std::uint64_t* pre_clean9 = nullptr) noexcept {
	return get_hole_metrics_raw(cb.cols.data(), h, wx, pre_clean9);
}

struct PreHoleStats { int roof = 0, raw = 0, top_blk = 0; };

inline PreHoleStats count_hole_stats_ext(const TetrisMap& m) noexcept {
	PreHoleStats ps{};
	int top_hy = -1;
	std::ranges::for_each(kCols, [&](int x) noexcept {
		if (m.top[x] <= 1) return;
		const std::uint64_t col = m.data[x];
		const std::uint64_t below = (1ULL << m.top[x]) - 1ULL;
		const std::uint64_t empty = (~col) & below;
		if (!empty) return;
		ps.raw += std::popcount(empty);
		if (const std::uint64_t rh = empty & (col >> 1)) {
			ps.roof += std::popcount(rh);
			const int hy = 63 - std::countl_zero(rh);
			const int blk = m.top[x] - 1 - hy;
			if (hy > top_hy || (hy == top_hy && blk < ps.top_blk)) {
				top_hy = hy;
				ps.top_blk = blk;
			}
		}
	});
	return ps;
}

// 统计非 9/10 满行洁净 TOJ 垃圾的封闭空洞（用于避免吃洁净垃圾误触发中盘乱消 Single）
inline int count_self_holes(const TetrisMap& m) noexcept {
	const std::uint64_t clean9_rows = clean9_rows_mask(m.data);
	auto col_self_holes = kCols | std::views::transform([&](int x) noexcept {
		if (m.top[x] <= 1) return 0;
		const std::uint64_t empty = (~m.data[x]) & ((1ULL << m.top[x]) - 1ULL);
		return std::popcount(empty & ~clean9_rows);
	});
	return std::ranges::fold_left(col_self_holes, 0, std::plus{});
}

inline bool pc_next_raw(const std::uint64_t cols[10], int c, int np) noexcept {
	if (static_cast<unsigned>(np) >= 7U) return false;
	if (c != 6 && c != 16 && c != 26 && c != 36) return false;
	const auto cs = std::views::counted(cols, kWidth);
	switch (np) {
	case 0:
		if (c == 36) return std::ranges::any_of(cs, [](std::uint64_t v) noexcept { return v == 0ULL; });
		if (c == 6) return std::ranges::any_of(cs | std::views::adjacent<4>,
			[](auto w) noexcept { const auto [a, b, c0, d] = w; return !a && !b && !c0 && !d; });
		return false;
	case 1:
		return c == 16 && std::ranges::any_of(cs | std::views::adjacent<2>,
			[](auto w) noexcept { const auto [a, b] = w; return !a && !b; });
	case 2:
		return c == 16 && std::ranges::any_of(cs | std::views::adjacent<3>,
			[](auto w) noexcept { const auto [a, b, d] = w; return a == 1 && !b && d == 1; });
	case 3:
		return c == 16 && std::ranges::any_of(cs | std::views::adjacent<3>,
			[](auto w) noexcept { const auto [a, b, d] = w; return a == 2 && !b && d == 1; });
	case 4:
		return c == 16 && std::ranges::any_of(cs | std::views::adjacent<3>,
			[](auto w) noexcept { const auto [a, b, d] = w; return a == 1 && !b && d == 2; });
	case 5:
		if (c == 26) return std::ranges::any_of(cs | std::views::adjacent<2>,
			[](auto w) noexcept { const auto [a, b] = w; return !a && b == 3; });
		if (c == 16) return std::ranges::any_of(cs | std::views::adjacent<3>,
			[](auto w) noexcept { const auto [a, b, d] = w; return (a == 1 && b == 1 && !d) || (!a && b == 2 && d == 2); });
		return false;
	case 6:
		if (c == 26) return std::ranges::any_of(cs | std::views::adjacent<2>,
			[](auto w) noexcept { const auto [a, b] = w; return a == 3 && !b; });
		if (c == 16) return std::ranges::any_of(cs | std::views::adjacent<3>,
			[](auto w) noexcept { const auto [a, b, d] = w; return (!a && b == 1 && d == 1) || (a == 2 && b == 2 && !d); });
		return false;
	default:
		return false;
	}
}

inline int compute_pc_need_raw(const std::uint64_t cols[10], int cnt, const int h[10], int rg, int cp, const std::array<int, 5>& nq, int hp) noexcept {
	if (rg > 0 || !cnt || cnt > 36 || (cnt & 1)) return 0;
	if (std::ranges::any_of(std::array{ cp, hp, nq[0] }, [&](int p) noexcept { return pc_next_raw(cols, cnt, p); }))
		return 1;

	const auto cs = std::views::counted(cols, kWidth);
	const auto hs = std::views::counted(h, kWidth);
	int ht = std::ranges::max(hs);
	if (ht > 4) return 0;
	if ((ht * 10 - cnt) & 3) ++ht;

	auto is_pc_height_ok = [&](int h_cand) noexcept {
		const std::uint64_t m = (1ULL << h_cand) - 1ULL;
		struct State { int e = 0; bool ok = true; };
		return std::ranges::fold_left(kCols, State{}, [&](State s, int i) noexcept {
			if (!s.ok) return s;
			if (cs[i] == m && (s.e & 3)) { s.ok = false; return s; }
			s.e += h_cand - std::popcount(cs[i]);
			if (cs[i] != m && !(cs[i] == 0 && h_cand == 4)) {
				const std::uint64_t ho = (~cs[i]) & m;
				const std::uint64_t l = i ? cs[i - 1] : m;
				const std::uint64_t r = i < 9 ? cs[i + 1] : m;
				if ((ho & l & r) == ho) s.ok = false;
			}
			return s;
		}).ok;
	};

	const int ph = first_of(
		std::views::iota(0, 3)
		| std::views::transform([ht](int step) noexcept { return ht + 2 * step; })
		| std::views::take_while([](int h_cand) noexcept { return h_cand <= 4; })
		| std::views::filter(is_pc_height_ok)
	).value_or(0);
	if (!ph) return 0;

	const int need = (ph * 10 - cnt) / 4;
	if (need < 2 || need > 8) return 0;

	const int par = std::abs(std::ranges::fold_left(
		cs | std::views::enumerate | std::views::transform([](auto iv) noexcept {
			const auto [i, col] = iv;
			const int pc = std::popcount(col);
			return (i & 1) ? pc : -pc;
		}),
		0, std::plus{})) / 2;
	if (need > 6) return par <= need ? need : 0;

	auto add_piece = [](std::pair<int, int> acc, int p) noexcept {
		const int cm_d = (p == 5 || p == 6 || p == 2) ? 1 : (p == 0 ? 2 : 0);
		const int nlj_d = (p != 5 && p != 6) ? 1 : 0;
		return std::pair{ acc.first + cm_d, acc.second + nlj_d };
	};
	const std::array<int, 6> seq{ cp, nq[0], nq[1], nq[2], nq[3], nq[4] };
	auto [cm, nlj] = std::ranges::fold_left(seq | std::views::take(need), std::pair{ 0, 0 }, add_piece);
	if (hp >= 0) std::tie(cm, nlj) = add_piece({ cm, nlj }, hp);
	if (par > cm) return 0;
	const int mc = need - (std::min)(nlj, need);
	return (mc == cm && ((par ^ mc) & 1)) ? 0 : need;
}

}  // namespace detail

// ============================================================================
//  精确完备 T-Slot / 复合 T-Slot 检测器（移植自 main 分支 tslot_tsd/tslot_tst/cave_tslot
//  + Imperial Cross + 迭代虚拟放置清行，支持 DT/BT/C-Spin/STSD/Imperial Cross）
// ============================================================================
export struct TSlotInfo {
	int count = 0;         // 迭代可连续引爆的 T2/T3 次数
	int compound = 0;      // 复合 T-Slot 链深（count >= 2 时为 count - 1）
	int t2_slots = 0;      // 检测到的 TSD 次数
	int t3_slots = 0;      // 检测到的 TST 次数
	int partial_roof = 0;  // 已构筑合法屋檐、待补齐 0/1 行的成型 T-Slot 数
	int partial_lines = 0; // 半成型屋檐当前可消行数（0 或 1）
	int slot_col = -1;     // 首个检测到的 T-Slot 中心列（仅对该列豁免 sec_well）
	bool has_roof = false; // 是否具备真实合法屋檐（严防无屋檐空沟误判）
};

namespace detail {
inline double sigmoid(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) noexcept { return x * sigmoid(x); }

// 1) TSD 精确屋檐检测（要求真实 3 角 + 明确左/右悬檐 + 天空通路 + 物理合法占位；惰性位视图短路）
inline std::optional<TetrisNode> tslot_tsd(const TetrisMap& map, std::uint16_t hole_cols = 0x3FFU) noexcept {
	if (map.roof < 2 || hole_cols == 0U) return std::nullopt;
	auto try_left = [&](int x) noexcept -> std::optional<TetrisNode> {
		const int h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h2 >= 0 && h1 <= h2 - 1 && map(x, h2) && !map(x, h2 + 1) && map(x, h2 + 2)) {
			const TetrisNode t(Piece::T, x, h2, 2);
			if (t.check(map)) return t;
		}
		return std::nullopt;
	};
	auto try_right = [&](int x) noexcept -> std::optional<TetrisNode> {
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1;
		if (h0 >= 0 && h1 <= h0 - 1 && map(x + 2, h0) && !map(x + 2, h0 + 1) && map(x + 2, h0 + 2)) {
			const TetrisNode t(Piece::T, x, h0, 2);
			if (t.check(map)) return t;
		}
		return std::nullopt;
	};
	return first_map(bit_indices(hole_cols & 0xFFU), try_left)
		.or_else([&] { return first_map(bit_indices((hole_cols >> 2) & 0xFFU), try_right); });
}

// 2) TST / STSD / Imperial Cross 竖井入口与屋檐检测（精确复现 main 分支几何条件；惰性位视图短路）
inline std::optional<TetrisNode> tslot_tst(const TetrisMap& map, std::uint16_t hole_cols = 0x3FFU) noexcept {
	if (map.roof < 4 || hole_cols == 0U) return std::nullopt;
	auto try_col = [&](int x) noexcept -> std::optional<TetrisNode> {
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h1 >= 2 && h0 <= h1 && h1 < h2) {
			if (((hole_cols >> (x + 2)) & 1U)
				&& map(x - 1, h1 + 1) == map(x - 1, h1 + 2)
				&& !map(x + 1, h1 - 1)
				&& !map(x + 2, h1) && !map(x + 2, h1 - 1) && !map(x + 2, h1 - 2)
				&& !map(x + 2, h1 + 1) && map(x + 2, h1 + 2)) {
				const TetrisNode t(Piece::T, x + 1, h1 - 2, 3);
				if (t.check(map)) return t;
			}
		}
		else if (h1 >= 2 && h2 <= h1 && h1 < h0) {
			if (((hole_cols >> x) & 1U)
				&& map(x + 3, h1 + 1) == map(x + 3, h1 + 2)
				&& !map(x + 1, h1 - 1)
				&& !map(x, h1) && !map(x, h1 - 1) && !map(x, h1 - 2)
				&& !map(x, h1 + 1) && map(x, h1 + 2)) {
				const TetrisNode t(Piece::T, x - 1, h1 - 2, 1);
				if (t.check(map)) return t;
			}
		}
		return std::nullopt;
	};
	return first_map(bit_indices((hole_cols | (hole_cols >> 2)) & 0xFFU), try_col);
}

// 3) 洞穴内嵌 T-Slot 检测（识别 DT Cannon 上层、STSD、Neo/Fin-TSD）
inline std::optional<TetrisNode> cave_tslot(const TetrisMap& map, const TetrisNode& piece) noexcept {
	const TetrisNode node = piece.drop(map);
	const int x = node.x, y = node.y;
	if (node.rs == 1) {
		if (!map(x, y + 1) && map(x, y) && map(x, y + 2) && map(x + 2, y)) {
			const TetrisNode t(Piece::T, x, y, 2);
			if (t.check(map)) return t;
		}
		else if (!map(x + 2, y) && !map(x + 3, y) && !map(x + 2, y - 1)
			&& map(x, y + 1) && map(x + 3, y + 1) && map(x + 1, y - 1) && map(x + 3, y - 1)) {
			const TetrisNode t(Piece::T, x + 1, y - 1, 2);
			if (t.check(map)) return t;
		}
	}
	else if (node.rs == 3) {
		if (!map(x + 2, y + 1) && map(x, y) && map(x + 2, y + 2) && map(x + 2, y)) {
			const TetrisNode t(Piece::T, x, y, 2);
			if (t.check(map)) return t;
		}
		else if (!map(x, y) && !map(x - 1, y) && !map(x, y - 1)
			&& map(x - 1, y + 1) && map(x - 1, y - 1) && map(x + 1, y - 1) && map(x + 2, y + 1)) {
			const TetrisNode t(Piece::T, x - 1, y - 1, 2);
			if (t.check(map)) return t;
		}
	}
	return std::nullopt;
}

inline std::uint16_t hole_cols_mask(const TetrisMap& m) noexcept {
	auto bits = kCols | std::views::transform([&](int x) noexcept -> std::uint16_t {
		return (m.top[x] > 1 && m.data[x] != ((1ULL << m.top[x]) - 1ULL))
			? static_cast<std::uint16_t>(1U << x) : std::uint16_t{ 0U };
	});
	return std::ranges::fold_left(bits, std::uint16_t{ 0U }, std::bit_or{});
}

inline std::uint16_t roof_cols_mask(const TetrisMap& m) noexcept {
	auto bits = kCols | std::views::transform([&](int x) noexcept -> std::uint16_t {
		if (m.top[x] <= 1) return 0U;
		const std::uint64_t col = m.data[x];
		const std::uint64_t below = (1ULL << m.top[x]) - 1ULL;
		return (((~col) & (col >> 1)) & below) ? static_cast<std::uint16_t>(1U << x) : std::uint16_t{ 0U };
	});
	return std::ranges::fold_left(bits, std::uint16_t{ 0U }, std::bit_or{});
}

// O(1) 零拷贝统计落点可立即消除的行数（仅检测落块触及的 1..4 行，避免候选排序期拷贝整张 TetrisMap）
inline int count_piece_clears(const TetrisMap& map, const TetrisNode& t) noexcept {
	std::uint64_t rmask[4]{};
	int rows[4]{ -1, -1, -1, -1 }, rn = 0;
	for (const auto& pt : t.data().points) {
		const int gx = t.x + pt.x, gy = t.y + pt.y;
		if (static_cast<unsigned>(gx) >= kWidth || static_cast<unsigned>(gy) >= static_cast<unsigned>(map.height)) continue;
		int idx = -1;
		for (int k = 0; k < rn; ++k) if (rows[k] == gy) { idx = k; break; }
		if (idx < 0) { idx = rn++; rows[idx] = gy; rmask[idx] = 0ULL; }
		rmask[idx] |= (1ULL << gx);
	}
	int cl = 0;
	for (int k = 0; k < rn; ++k) {
		if (((map.row(rows[k]) | rmask[k]) & 0x3FFULL) == 0x3FFULL) ++cl;
	}
	return cl;
}

/// @brief 迭代虚拟放置检测：全盘择优扫描接地可达 TSD / TST / Cave / Imperial Cross 并探测下层复合槽
inline TSlotInfo scan_tslots_impl(const TetrisMap& src, TetrisMap& work, int max_iter = 3,
	std::uint16_t init_hcols = 0x3FFU) noexcept {
	TSlotInfo info{};
	for (int iter = 0; iter < max_iter; ++iter) {
		const TetrisMap& cur_map = (iter == 0) ? src : work;
		const std::uint16_t hcols = (iter == 0 && init_hcols != 0x3FFU) ? init_hcols : hole_cols_mask(cur_map);
		if (hcols == 0U || cur_map.roof < 2) break;

		std::optional<TetrisNode> best_piece{};
		int best_cl = -1;
		auto consider = [&](const TetrisNode& cand, bool check_sky = true) noexcept {
			if (!cand.check(cur_map) || cand.getDrop(cur_map) != 0) return;
			if (check_sky && cand.rs == 2 && cand.x >= 0 && cand.x + 2 < kBoardW) {
				// 排除顶部已被深埋封死的普通假 TSD 洞穴（DT Cannon/STSD 洞穴槽由 cave_tslot 专属路径检验）
				if (cur_map.top[cand.x + 1] > cand.y + 3) return;
				const bool entry_open = (cur_map.top[cand.x + 1] <= cand.y + 2)
					|| (cur_map.top[cand.x] <= cand.y + 2 && !cur_map(cand.x, cand.y + 2))
					|| (cur_map.top[cand.x + 2] <= cand.y + 2 && !cur_map(cand.x + 2, cand.y + 2));
				if (!entry_open) return;
			}
			const int cl = count_piece_clears(cur_map, cand);
			if (cl > best_cl) { best_cl = cl; best_piece = cand; }
		};

		// 1) 扫描全部 TSD 左/右悬檐候选（优先选出最高消行数，避免左侧 cl=0/1 遮蔽右侧现成 T2）
		for (int x : bit_indices(hcols & 0xFFU)) {
			const int h1 = cur_map.top[x + 1] - 1, h2 = cur_map.top[x + 2] - 1;
			if (h2 >= 0 && h1 <= h2 - 1 && cur_map(x, h2) && !cur_map(x, h2 + 1) && cur_map(x, h2 + 2))
				consider(TetrisNode(Piece::T, x, h2, 2));
		}
		for (int x : bit_indices((hcols >> 2) & 0xFFU)) {
			const int h0 = cur_map.top[x] - 1, h1 = cur_map.top[x + 1] - 1;
			if (h0 >= 0 && h1 <= h0 - 1 && cur_map(x + 2, h0) && !cur_map(x + 2, h0 + 1) && cur_map(x + 2, h0 + 2))
				consider(TetrisNode(Piece::T, x, h0, 2));
		}

		// 2) 扫描全部 TST / Cave / Imperial Cross 家族候选（确保 3 行现成 T3 永远优于半成型或普通 T2！）
		if (cur_map.roof >= 4 && best_cl < 3) {
			auto consider_tst_family = [&](const TetrisNode& tst) noexcept {
				if (!tst.check(cur_map)) return;
				if (const auto cv = cave_tslot(cur_map, tst)) consider(*cv, false);
				const int corners = cur_map(tst.x, tst.y) + cur_map(tst.x, tst.y + 2)
					+ cur_map(tst.x + 2, tst.y) + cur_map(tst.x + 2, tst.y + 2);
				if (corners >= 3 && !tst.check(cur_map, tst.x, tst.y - 1)) {
					TetrisNode imp = tst;
					imp.rs ^= 2;
					if (imp.check(cur_map) && imp.getDrop(cur_map) == 0) consider(imp, false);
					consider(tst, false);
				}
			};
			for (int x : bit_indices((hcols | (hcols >> 2)) & 0xFFU)) {
				const int h0 = cur_map.top[x] - 1, h1 = cur_map.top[x + 1] - 1, h2 = cur_map.top[x + 2] - 1;
				if (h1 >= 2 && h0 <= h1 && h1 < h2) {
					if (((hcols >> (x + 2)) & 1U)
						&& cur_map(x - 1, h1 + 1) == cur_map(x - 1, h1 + 2)
						&& !cur_map(x + 1, h1 - 1)
						&& !cur_map(x + 2, h1) && !cur_map(x + 2, h1 - 1) && !cur_map(x + 2, h1 - 2)
						&& !cur_map(x + 2, h1 + 1) && cur_map(x + 2, h1 + 2))
						consider_tst_family(TetrisNode(Piece::T, x + 1, h1 - 2, 3));
				}
				else if (h1 >= 2 && h2 <= h1 && h1 < h0) {
					if (((hcols >> x) & 1U)
						&& cur_map(x + 3, h1 + 1) == cur_map(x + 3, h1 + 2)
						&& !cur_map(x + 1, h1 - 1)
						&& !cur_map(x, h1) && !cur_map(x, h1 - 1) && !cur_map(x, h1 - 2)
						&& !cur_map(x, h1 + 1) && cur_map(x, h1 + 2))
						consider_tst_family(TetrisNode(Piece::T, x - 1, h1 - 2, 1));
				}
				if (best_cl >= 3) break;
			}
		}

		if (!best_piece) break;

		if (best_cl >= 2) {
			TetrisMap next_map = cur_map;
			const int cl = static_cast<int>(best_piece->attach(next_map));
			info.has_roof = true;
			if (info.slot_col < 0) info.slot_col = std::clamp(best_piece->x + 1, 0, kWidth - 1);
			++info.count;
			if (cl == 2) ++info.t2_slots;
			else ++info.t3_slots;
			work = next_map; // 迭代更新虚拟棋盘，探测下层自然形成的复合 T-Slot！
		}
		else {
			// 半成型屋檐严格校验：T-stem 下方坐实地板（禁止深坑上方悬空假屋檐）且屋檐顶未被深埋（top <= y + 4）
			const bool grounded = (best_piece->getDrop(cur_map) == 0)
				&& (best_piece->rs != 2 || best_piece->y <= 0 || cur_map(best_piece->x + 1, best_piece->y - 1));
			const bool unburied = (best_piece->x >= 0 && best_piece->x + 2 < kBoardW
				&& cur_map.top[best_piece->x] <= best_piece->y + 4
				&& cur_map.top[best_piece->x + 2] <= best_piece->y + 4);
			if (grounded && unburied) {
				info.has_roof = true;
				if (info.slot_col < 0) info.slot_col = std::clamp(best_piece->x + 1, 0, kWidth - 1);
				++info.partial_roof;
				info.partial_lines = best_cl;
			}
			break;
		}
	}
	if (info.count >= 2) info.compound = info.count - 1;
	return info;
}

/// @brief 行满度门控的半成型 TST 塔形识别：先 O(1) 检验凸耳悬檐短路，再校验 3 目标行就绪（返回竖井列号或 -1）
inline int find_tst_setup_col(const TetrisMap& cb, const int h[10], int max_base = 9) noexcept {
	const auto it = std::ranges::find_if(kInnerCols, [&](int x) noexcept {
		const int base = h[x];
		if (base > max_base) return false;
		const bool left_ear = x >= 2 && h[x - 1] >= base + 3 && h[x - 1] <= base + 5 && h[x + 1] >= base + 2
			&& cb.is_occupied(x - 1, base) && !cb.is_occupied(x - 1, base + 1) && cb.is_occupied(x - 1, base + 2);
		const bool right_ear = x <= 7 && h[x + 1] >= base + 3 && h[x + 1] <= base + 5 && h[x - 1] >= base + 2
			&& cb.is_occupied(x + 1, base) && !cb.is_occupied(x + 1, base + 1) && cb.is_occupied(x + 1, base + 2);
		if (!left_ear && !right_ear) return false;
		if (base > 0 && !cb.is_occupied(x, base - 1)) return false;
		if (cb.is_occupied(x, base) || cb.is_occupied(x, base + 1) || cb.is_occupied(x, base + 2)) return false;
		// 行满度门控：避免空盘意外自造洞伪装成 TST 骗分，3 目标行须具备真实消行就绪度
		const int f0 = std::popcount(cb.row(base) & 0x3FFULL);
		const int f1 = std::popcount(cb.row(base + 1) & 0x3FFULL);
		const int f2 = std::popcount(cb.row(base + 2) & 0x3FFULL);
		return f0 >= 5 && f1 >= 5 && f2 >= 5 && (f0 + f1 + f2) >= 18;
	});
	return (it != kInnerCols.end()) ? *it : -1;
}

/// @brief 判断棋盘是否存在满足行满度门控的半成型 TST 塔形结构
inline bool has_tst_setup_map(const TetrisMap& cb, const int h[10], int max_base = 9) noexcept {
	return find_tst_setup_col(cb, h, max_base) >= 0;
}

// 几何分离式评估置换表：16 字节严格对齐（256KB 常驻 L2 缓存，零跨缓存行），
// 仅按 (nm.data, tier, ts_iters, crit_h, weights_sig) 缓存纯盘面几何特征与 T-Slot
struct EvalTT {
	static constexpr std::size_t kSize = 16384, kMask = kSize - 1;
	struct GeomVal {
		std::int16_t geom_score = 0;
		std::int16_t ts_base_raw = 0;
		std::uint8_t maxh_w = 0;
		std::uint8_t raw_spawn_h = 0;
		std::uint8_t ts_meta = 0; // low4: ts_count, high4: ts_compound
		std::uint8_t flags = 0;   // bit0:has_roof, bit1:has_partial_roof, bit2:tst_setup, bit3:zero_cavities
	};
	struct alignas(16) Entry {
		std::uint64_t key = 0;
		GeomVal val{};
	};
	std::array<Entry, kSize> tab{};
	std::uint64_t lookups = 0, hits = 0;
	void clear() noexcept { tab.fill(Entry{}); }
	bool probe(std::uint64_t k, GeomVal& out) noexcept {
		++lookups;
		const auto& e = tab[k & kMask];
		if (e.key == k) { ++hits; out = e.val; return true; }
		return false;
	}
	void store(std::uint64_t k, const GeomVal& v) noexcept {
		tab[k & kMask] = { k, v };
	}
};

struct HorizonTT {
	static constexpr std::size_t kSize = 16384, kMask = kSize - 1;
	struct Entry { std::uint64_t key = 0; std::uint32_t gen = 0; float delta = 0.0f; std::uint8_t all_dead = 0; };
	std::array<Entry, kSize> tab{};
	std::uint32_t cur_gen = 1;
	void next_gen() noexcept {
		if (++cur_gen == 0U) { tab.fill(Entry{}); cur_gen = 1U; }
	}
	bool probe(std::uint64_t k, double& out_delta, bool& out_dead) const noexcept {
		const auto& e = tab[k & kMask];
		if (e.gen == cur_gen && e.key == k) { out_delta = double(e.delta); out_dead = (e.all_dead != 0U); return true; }
		return false;
	}
	void store(std::uint64_t k, double delta, bool all_dead) noexcept {
		tab[k & kMask] = { k, cur_gen, static_cast<float>(delta), all_dead ? std::uint8_t{ 1 } : std::uint8_t{ 0 } };
	}
};

inline thread_local EvalTT tls_tt{};
inline thread_local HorizonTT tls_horizon_tt{};
inline std::atomic<std::uint64_t> g_tt_lookup{ 0 }, g_tt_hit{ 0 };
inline void flush_tt_stats() noexcept {
	g_tt_lookup.fetch_add(tls_tt.lookups, std::memory_order_relaxed);
	g_tt_hit.fetch_add(tls_tt.hits, std::memory_order_relaxed);
	tls_tt.lookups = tls_tt.hits = 0;
}
[[nodiscard]] inline double tt_hit_rate() noexcept {
	const auto l = g_tt_lookup.load(std::memory_order_relaxed);
	return l ? 100.0 * double(g_tt_hit.load(std::memory_order_relaxed)) / double(l) : 0.0;
}
}  // namespace detail

export [[nodiscard]] inline double eval_tt_hit_rate() noexcept { return detail::tt_hit_rate(); }
export inline void clear_eval_tt() noexcept { detail::tls_tt.clear(); }
export [[nodiscard]] inline TSlotInfo scan_tslots(const TetrisMap& map, int max_iter = 3) noexcept {
	TetrisMap work;
	return detail::scan_tslots_impl(map, work, max_iter);
}

// ============================================================================
//  双轨分离评分 + 跨深度公平化（Bellman 相对价值势能整形，严格解耦 acc 与地形分）
//    1) acc     : 路径累计动作分（仅记录消行/TSpin/Tetris/PC/Combo/B2B/攻击/消垃圾/浪费T&I）
//    2) terrain : 最终叶节点纯地形分（仅在叶节点评估一次，绝不累加中间盘面！）
//    3) 跨深度公平化: V_fair(d) = mu_ref + acc_d + (Phi(leaf) - Phi(root)) - d * mu_ref
//       - 根盘面零点无关：Phi(leaf) - Phi(root) 抵消所有中间盘面与绝对基线偏移
//       - 稳态深度严格不变：acc_d = d * mu_ref 且 Phi(leaf) == Phi(root) 时，d=1/3/5/7 严格相等
//       - 无 1/d 稀释效应：深层真实 TSD/TST/DT 兑现不再随深度被除小，浅层造洞失误也不会随深度被稀释！
// ============================================================================
export struct DualEval {
	double acc = 0.0;     // 类型 1：路径累计动作分（/100 尺度）
	double terrain = 0.0; // 类型 2：最终叶节点纯地形分（/100 尺度）
};

export inline constexpr double kDepthFairHorizon = 2.2;

export [[nodiscard]] inline double fair_node_score(
	double acc, double terrain, double root_terrain, int depth,
	double prior_rate = 0.0, double /*horizon_smooth*/ = kDepthFairHorizon) noexcept {
	const double d = static_cast<double>((std::max)(1, depth));
	return prior_rate + acc + (terrain - root_terrain) - d * prior_rate;
}

/// @brief 评估单步动作轨得分（消行、T-Spin、B2B、连击、抵消、攻击、留子纪律与滑塞代价）
inline double evaluate_action(const TetrisNode& land, bool use_hold, int clear,
	bool pre_b2b, bool post_b2b, bool b2b_hit, int nren, bool pc,
	int canceled, int sent, int pre_pend, int mh, const Weights& w = {},
	int burned_cells = 4, int post_holes = 0, int ate_garb = 0, int post_raw_holes = 0,
	int post_self_holes = -1, int pre_roof_holes = -1, int pre_raw_holes = -1) noexcept {
	const int spin = (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	const int tier = detail::tier_of(mh, pre_pend, w);
	const int crit_h = w.critical_height;
	const int cheese_h = w.cheese_height;
	const int sh = (post_self_holes >= 0) ? post_self_holes : post_holes;
	const bool clean_board = (sh <= 2);
	const bool active_combo = (nren >= 2);
	const bool dug_roof = (pre_roof_holes > 0 && post_holes < pre_roof_holes);
	const bool dug_hole = dug_roof
		|| (pre_raw_holes >= 0 && post_raw_holes < pre_raw_holes && sh >= 3);
	const bool need_downstack = (tier == 2)
		|| (mh >= crit_h - 1)
		|| (mh >= crit_h - 3 && sh >= 3)
		|| (pre_pend > 0 && mh + pre_pend >= crit_h + 1);
	int acc = 0;
	if (pc) acc += w.pc_bonus;
	else if (clear > 0) {
		if (spin == 2) acc += (tier >= 1 ? w.ts_action_cheese : w.ts_action_safe)[(std::min)(2, clear - 1)];
		else if (spin == 1) {
			acc += tier == 2 ? clear * w.mini_critical
				: (tier == 1 ? clear * w.mini_cheese : (clear >= 2 ? w.mini_safe2 : w.mini_safe1));
			if (pre_b2b || clear >= 2) acc += w.mini_b2b_bonus;
		}
		else if (clear >= 4) acc += (tier == 2 ? (w.tetris_bonus + 2 * w.clear_critical) : w.tetris_bonus);
		else if (tier == 2) acc += clear * w.clear_critical;
		else if (active_combo) {
			// 浅连击且低压非下挖时禁止白烧 1~2 行低效碎消；深连击/揭洞/承压完全放开
			if (spin == 0 && nren <= 3 && tier == 0 && clean_board && !need_downstack && pre_pend == 0) {
				acc += (clear == 1) ? -170 : (clear == 2 ? -240 : -110);
			}
			else if (spin == 0 && clear <= 2 && nren == 2 && tier == 1 && !dug_roof && !need_downstack && pre_pend == 0 && mh <= crit_h - 3) {
				acc += (clear == 1) ? -145 : -125;
			}
		}
		else if (dug_hole) {
			if (clear == 1 && tier == 0 && clean_board && pre_pend == 0 && mh <= cheese_h - 2 && pre_raw_holes <= 2) {
				acc += -155;
			}
			else {
				acc += w.dirty_clear[clear - 1];
				if (pre_roof_holes >= 0 && post_holes < pre_roof_holes)
					acc += 85 * (pre_roof_holes - post_holes);
			}
		}
		else if (tier == 1) {
			if (!need_downstack) acc += w.safe_clear[clear - 1];
			else acc += (clear == 1 ? (mh >= crit_h - 2 ? 40 : -35) : clear * w.clear_cheese);
		}
		else acc += (clean_board ? w.safe_clear[clear - 1] : w.dirty_clear[clear - 1]);
		if (pre_pend > 0) {
			acc += canceled * w.canceled_bonus;
			if (canceled > 0 || mh + pre_pend >= crit_h) acc += w.pending_cancel;
		}
		if (nren > 1) {
			static constexpr int kCG[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
			const bool shallow_junk_combo = (nren == 2 && pre_pend == 0 && spin == 0 && clear < 4)
				&& ((tier == 0 && clean_board) || (tier == 1 && clear <= 2 && !dug_roof && !need_downstack && mh <= crit_h - 3));
			const int c_unit = tier >= 1 ? w.combo_cheese : w.combo_safe;
			acc += (shallow_junk_combo ? (c_unit / 2) : c_unit) * kCG[(std::min)(11, nren)];
			if (nren >= 4) acc += 55 * (nren - 3) * (nren - 2);
			if (clear == 4 || spin == 2) acc += w.combo_tetris;
		}
		if (burned_cells > 0 && burned_cells < 4 && (need_downstack || nren >= 3 || spin == 2))
			acc += (4 - burned_cells) * (tier == 2 ? (w.low_burn_bonus * 2) : w.low_burn_bonus);
	}
	// 吃垃圾代价与动态高度档位联动：低盘面允许适度接洁净燃料反打，中高盘面必须果断抵消/阻断上涨
	if (ate_garb > 0) {
		if (mh <= cheese_h) acc -= 105 * ate_garb;
		else if (mh <= crit_h - 3) acc -= 175 * ate_garb;
		else acc -= 280 * ate_garb * (mh - (crit_h - 4));
	}
	if (clear > 0 && b2b_hit) acc += (tier >= 1 ? w.b2b_hit_cheese : w.b2b_hit_safe);
	if (tier < 2 && clear > 0 && pre_b2b && !post_b2b && !pc) {
		if (active_combo && nren >= 4) acc += 0;
		else if (active_combo && nren == 3 && !need_downstack) acc += -220;
		else if (dug_roof && (pre_raw_holes >= 4 || mh >= cheese_h - 1)) acc += -260;
		else if (need_downstack) acc += (tier == 1 && mh <= crit_h - 2) ? -180 : 0;
		else if (tier == 0) acc += clean_board ? w.b2b_break_safe : (w.b2b_break_safe / 2);
		else acc += (!dug_roof && pre_pend == 0 && nren <= 2 && mh <= crit_h - 3) ? w.b2b_break_safe : w.b2b_break_cheese;
	}
	// 严格 waste-T/I 评估（修复开局/低盘面 mh<=4 无条件 /6 废 T 绕过漏洞！仅极低无洞真 PC 窗口允许减半）
	const bool on_pc_runway = (!pc && mh <= 3 && pre_pend == 0 && post_raw_holes == 0);
	const bool combo_ext_t = (clear > 0 && nren >= 4);
	const bool combo_ext_i = (clear > 0 && nren >= 2);
	if (!pc && !need_downstack) {
		if (!combo_ext_t && land.type == Piece::T) {
			if (spin == 2 && clear == 1) {
				if (!pre_b2b && pre_pend == 0 && nren < 2 && mh < cheese_h - 2) acc += -80;
			}
			else if (spin == 1 && clear >= 1) {
				// T-Spin Mini 保/续 B2B 或双消豁免废 T 惩罚；无 B2B 干打单消仅收轻罚避免误杀战术保 B2B
				if (!pre_b2b && clear == 1 && pre_pend == 0 && nren < 2) acc += w.t_penalty_safe / 3;
			}
			else if (!(spin == 2 && clear >= 2)) {
				const int base_tp = (tier == 0 ? w.t_penalty_safe : (w.t_penalty_safe * 4 / 5));
				acc += on_pc_runway ? (base_tp / 2) : base_tp;
			}
		}
		if (!combo_ext_i && land.type == Piece::I && clear < 4) {
			const int base_ip = (tier == 0 ? w.i_penalty : (w.i_penalty * 4 / 5));
			acc += on_pc_runway ? (base_ip / 2) : base_ip;
		}
	}
	else if (!pc && tier == 1 && !combo_ext_t) {
		if (land.type == Piece::T && !(spin >= 1 && clear >= 1)) acc += w.t_penalty_cheese;
	}
	if (!pc && use_hold) acc += w.hold_penalty;
	const bool is_tspin_clear = (land.type == Piece::T && spin > 0 && clear > 0);
	if (!pc && tier < 2 && land.step > 0 && !is_tspin_clear) {
		const int raw_sd = (std::max)(w.soft_drop_cap, w.soft_drop_base + land.step * w.soft_drop_step);
		const int adj_sd = (clear == 0 && land.lastRotate) ? (raw_sd / 2) : raw_sd;
		acc += (tier == 1) ? (adj_sd / 2) : adj_sd;
	}
	return double(acc + sent * w.sent_weight);
}

/// @brief 评估棋盘静态地形轨得分（结合 EvalTT 几何缓存、T-Slot/TST 扫描、高危衰减与战略留子）
inline double evaluate_board_map(const TetrisMap& nm, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}, bool* out_special = nullptr,
	int max_ts_iters = 3, const detail::FastHoleStats* pre_hs = nullptr, bool use_tt = true) noexcept {
	// 严格区分“已证实无 T（防废 T 盖帽 -> 0.46）”与“深度视界未知 Piece::None（7-Bag 温和折价，既防深度囤槽又消除 -22pt 断崖）”
	int t_dist = 8;
	int known_non_t = 0;
	if (hold_p == Piece::T || cur_p == Piece::T) {
		t_dist = 0;
	}
	else {
		if (cur_p != Piece::None) ++known_non_t;
		for (int i = 0; i < 5; ++i) {
			if (next_q[i] == Piece::T) { t_dist = i + 1; break; }
			if (next_q[i] == Piece::None) break;
			++known_non_t;
		}
	}
	const bool has_t_next = (t_dist <= 5);
	const double t_prox = [&]() noexcept {
		if (has_t_next) return std::clamp(1.26 - 0.065 * double(t_dist), 0.85, 1.26);
		if (known_non_t >= 4) return 0.46; // 明确已知未来 4~6 块均无 T：严格压低纸面槽防废 T
		// 视界末尾 Piece::None：按 7-Bag 剩余是否可能含 T 温和折价（避免与 tier==1 槽位权重双重打折）
		const bool t_in_bag = ((bag_mask & (1u << 2)) != 0u);
		static constexpr double kUnkInBag[4] = { 0.74, 0.68, 0.60, 0.52 };
		static constexpr double kUnkNoBag[4] = { 0.58, 0.54, 0.50, 0.48 };
		return (t_in_bag ? kUnkInBag : kUnkNoBag)[std::clamp(known_non_t, 0, 3)];
	}();
	const int tier = detail::tier_of(eff_mh, rem_garb, w);
	const int crit_h = w.critical_height;
	const int cheese_h = w.cheese_height;
	const int over_mid_h = (std::max)(2, crit_h - 5);
	const int over_crit_h = (std::max)(3, crit_h - 1);
	const int spawn_warn_h = (std::max)(3, crit_h - 3);
	const int safe_cap_h = (std::max)(4, crit_h - 4);
	const int danger_start_h = (std::max)(3, crit_h - 7);

	const int t_supply = (hold_p == Piece::T ? 1 : 0) + (has_t_next ? 1 : 0);
	const int ts_iters = (tier == 2) ? 0 : (std::min)(max_ts_iters, (tier == 1 ? 2 : 3));
	const int cur_id = piece_id(cur_p), hold_id = piece_id(hold_p);
	int pc_need = 0;
	if (tier == 0 && eff_mh <= 4 && rem_garb == 0) {
		std::array<int, 5> next_ids{};
		std::ranges::transform(next_q, next_ids.begin(), piece_id);
		pc_need = detail::compute_pc_need_raw(nm.data, nm.count, nm.top, rem_garb, cur_id, next_ids, hold_id);
	}

	const int eff_ren_leaf = (w.leaf_combo_bonus != 0 && ren >= 2) ? (std::min)(7, ren) : 0;
	const unsigned eff_b2b_leaf = (w.leaf_b2b_bonus != 0 && b2b) ? 1U : 0U;

	detail::EvalTT::GeomVal geom{};
	bool geom_hit = false;
	std::uint64_t key = 0ULL;
	if (use_tt) {
		// 仅编码影响纯几何特征与 T-Slot 扫描的盘面参数（与 t_dist/hold/b2b/combo/rem_garb/eff_mh 解耦，跨步全深度高命中！）
		const std::uint64_t w_sig = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.cavities_safe)) * 0x9E3779B1ULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.overhangs_safe)) * 0x85EBCA77ULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.tslot_safe[2])) * 0xC2B2AE3DULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.open_well_bonus)) * 0x27D4EB2FULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.t_partial_overhang_relief)) * 0x165667B1ULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.tst_setup_bonus)) * 0x94D049BBULL)
			^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(w.clear_ready_bonus)) * 0xBF58476DULL);
		const std::uint64_t ctx = (std::uint64_t(tier) << 0)
			| (std::uint64_t(ts_iters & 3) << 2)
			| (std::uint64_t((std::min)(31, crit_h)) << 4)
			| (std::uint64_t((std::min)(31, cheese_h)) << 9)
			| ((w_sig & 0xFFFFFFFFULL) << 16);
		key = nm.hash64(ctx);
		geom_hit = detail::tls_tt.probe(key, geom);
	}

	if (!geom_hit) {
		const std::uint16_t roof_hcols = (ts_iters > 0 && nm.roof >= 2)
			? (pre_hs ? pre_hs->roof_hcols : detail::roof_cols_mask(nm))
			: std::uint16_t{ 0U };

		TSlotInfo ts_info{};
		TetrisMap work_copy{};
		const TetrisMap* work_ptr = &nm;
		int ts_base_raw = 0;
		// 无损屋檐预过滤：tslot_tsd/tst 均严格要求至少存在 1 个带屋顶封闭空洞，无屋檐时零拷贝直接跳过
		if (ts_iters > 0 && nm.roof >= 2 && roof_hcols != 0U) {
			ts_info = detail::scan_tslots_impl(nm, work_copy, ts_iters, roof_hcols);
			if (ts_info.count > 0) work_ptr = &work_copy;
			const int* tab = (tier == 1) ? w.tslot_cheese : w.tslot_safe;
			ts_base_raw = ts_info.t2_slots * tab[2] + ts_info.t3_slots * tab[3];
			if (ts_info.partial_roof > 0) {
				// 经过 grounded + unburied 严格过滤的合法半成型屋檐恢复平滑 TSD 预构梯度，保住 T2/T3 产能
				ts_base_raw += tab[std::clamp(ts_info.partial_lines, 0, 1)] + w.t_partial_overhang_relief;
			}
		}

		const TetrisMap& work = *work_ptr;
		const int* h = work.top;
		const int tst_col = (tier <= 1 && ts_iters >= 2 && ts_info.count == 0
			&& (work_ptr != &nm || roof_hcols != 0U)) ? detail::find_tst_setup_col(work, h, danger_start_h) : -1;
		const bool tst_setup = (tst_col >= 0);

		int gscore = 0;
		if (tier < 2 && !ts_info.has_roof) {
			const int valleys = static_cast<int>(std::ranges::count_if(detail::kInnerCols, [&](int x) noexcept {
				return h[x - 1] >= h[x] + 1 && h[x + 1] >= h[x] + 1
					&& (std::min)(h[x - 1], h[x + 1]) - h[x] == 1
					&& !work.is_occupied(x, h[x]);
			}));
			gscore += (tier == 0 ? w.t_valley_safe : w.t_valley_cheese) * (std::min)(valleys, 2);
		}

		const int maxh_w = work.roof;
		const int raw_spawn_h = std::ranges::max(std::views::counted(h + 3, 4));

		// 2) 横纵光滑度、主开井奖励与孤立次级井（仅豁免实际 T-Slot / TST 竖井列，绝不全盘放行次级井！）
		const auto [well_d, wx] = detail::get_well_raw(work.data, h);
		gscore += (tier == 2 ? w.transition_critical : w.transition_safe) * detail::get_transition_raw(work.data, maxh_w);
		if (tier < 2 && well_d > 0 && w.open_well_bonus != 0) {
			const int eff_wd = (std::min)(4, well_d);
			gscore += (tier == 0 ? w.open_well_bonus : (w.open_well_bonus / 2)) * eff_wd;
		}
		gscore += detail::tier_pick(tier, w.vert_trans_safe, w.vert_trans_cheese, w.vert_trans_critical)
			* detail::get_vert_trans_excess_raw(work.data, maxh_w);
		const int well_exempt_x = ts_info.has_roof ? ts_info.slot_col : tst_col;
		if (const int sec_well = detail::get_sec_well_sum_raw(work.data, h, wx, maxh_w, well_exempt_x); sec_well > 0)
			gscore += detail::tier_pick(tier, w.sec_well_safe, w.sec_well_cheese, w.sec_well_critical) * sec_well;

		// 3) 正交空洞与掩埋深度（已吸收冗余 cover，消除多头叠加）
		const std::uint64_t* pre_c9 = (pre_hs && work_ptr == &nm) ? &pre_hs->clean9_rows : nullptr;
		const std::uint16_t pre_eh = (pre_hs && work_ptr == &nm) ? pre_hs->empty_hcols : 0x3FFU;
		const auto hm = detail::get_hole_metrics_raw(work.data, h, wx, pre_c9, pre_eh);
		gscore += detail::tier_pick(tier, w.cavities_safe, w.cavities_cheese, w.cavities_critical) * hm.cavities
			+ detail::tier_pick(tier, w.hole_lines_safe, w.hole_lines_cheese, w.hole_lines_critical) * hm.hole_lines
			+ detail::tier_pick(tier, w.overhangs_safe, w.overhangs_cheese, w.overhangs_critical) * hm.overhangs
			+ detail::tier_pick(tier, w.blocker_safe, w.blocker_cheese, w.blocker_critical) * hm.top_blocker
			+ detail::tier_pick(tier, w.extra_blocker_safe, w.extra_blocker_cheese, w.extra_blocker_critical) * hm.extra_blocker;

		// 5) 洁净 9/10 行（垃圾井/消行井）与 O(1) 1步可消（clear_ready）可及性
		const std::uint64_t c9 = pre_c9 ? *pre_c9 : detail::clean9_rows_mask(work.data);
		bool clear_ready = (ts_info.count > 0);
		if (!clear_ready && c9 != 0ULL) {
			for (int x = 0; x < kWidth; ++x) {
				if (h[x] < 63 && (((~work.data[x]) & c9) >= (1ULL << h[x]))) { clear_ready = true; break; }
			}
		}
		if (hm.garb_blk > 0) {
			gscore += detail::tier_pick(tier, w.garb_blk_safe, w.garb_blk_cheese, w.garb_blk_critical) * hm.garb_blk;
		}
		else if ((tier >= 1 || hm.cavities > 0) && c9 != 0ULL) {
			const int top_g = 63 - std::countl_zero(c9);
			if (top_g < maxh_w) {
				if (const auto it = std::ranges::find_if(detail::kCols, [&](int x) noexcept {
					return ((work.data[x] >> top_g) & 1ULL) == 0ULL;
				}); it != detail::kCols.end() && h[*it] <= top_g)
					gscore += detail::tier_pick(tier, w.garb_open_safe, w.garb_open_cheese, w.garb_open_critical);
			}
		}

		geom.geom_score = static_cast<std::int16_t>(std::clamp(gscore, -32000, 32000));
		geom.ts_base_raw = static_cast<std::int16_t>(std::clamp(ts_base_raw, -32000, 32000));
		geom.maxh_w = static_cast<std::uint8_t>(std::clamp(maxh_w, 0, 63));
		geom.raw_spawn_h = static_cast<std::uint8_t>(std::clamp(raw_spawn_h, 0, 63));
		geom.ts_meta = static_cast<std::uint8_t>((std::clamp(ts_info.count, 0, 15) & 0xF)
			| ((std::clamp(ts_info.compound, 0, 15) & 0xF) << 4));
		geom.flags = static_cast<std::uint8_t>((ts_info.has_roof ? 1U : 0U)
			| (ts_info.partial_roof > 0 ? 2U : 0U)
			| (tst_setup ? 4U : 0U)
			| (hm.cavities == 0 ? 8U : 0U)
			| (clear_ready ? 16U : 0U));
		if (use_tt) detail::tls_tt.store(key, geom);
	}

	const int ts_count = static_cast<int>(geom.ts_meta & 0xFU);
	const int ts_compound = static_cast<int>((geom.ts_meta >> 4) & 0xFU);
	const bool has_roof = (geom.flags & 1U) != 0U;
	const bool has_partial = (geom.flags & 2U) != 0U;
	const bool tst_setup = (geom.flags & 4U) != 0U;
	const bool zero_cavities = (geom.flags & 8U) != 0U;
	const bool clear_ready = (geom.flags & 16U) != 0U;
	const bool is_special = (has_roof || ts_compound > 0 || tst_setup || pc_need > 0);
	if (out_special) *out_special = is_special;

	// 表外 O(1) 叠加全部动态上下文项（仅在真正高危/高压 mh+rem_garb >= crit_h-2 时平滑衰减进攻项，避免中盘双重打折！）
	const int maxh_w = static_cast<int>(geom.maxh_w);
	const int mh = (std::max)(eff_mh, maxh_w);
	const int pressure_h = mh + rem_garb;
	const double offense_att = (pressure_h <= crit_h - 3)
		? 1.00
		: std::clamp(1.00 - 0.14 * double(pressure_h - (crit_h - 3)), 0.30, 1.00);
	double score = double(geom.geom_score);
	if (geom.ts_base_raw != 0 || ts_compound > 0 || ts_count > 0) {
		double ts_bonus = double(geom.ts_base_raw) * t_prox * offense_att;
		if (ts_compound > 0) {
			const double safe_gate = detail::sigmoid(0.60 * double(safe_cap_h - eff_mh));
			ts_bonus += double(w.compound_tslot_bonus) * detail::silu(double(ts_compound)) * safe_gate * t_prox * offense_att;
		}
		else if (ts_count >= 1 && has_partial) {
			const double safe_gate = detail::sigmoid(0.60 * double(safe_cap_h - eff_mh));
			ts_bonus += double(w.compound_bridge_bonus) * safe_gate * t_prox * offense_att;
		}
		if (t_supply > 0 && ts_count > 0)
			ts_bonus += 60.0 * double((std::min)(t_supply, ts_count)) * offense_att;
		score += ts_bonus;
	}
	if (tier < 2 && !has_roof && tst_setup) {
		const double b2b_boost = b2b ? 1.35 : 1.00;
		const double tst_gate = (rem_garb > 0) ? (offense_att * 0.50) : offense_att;
		score += double(w.tst_setup_bonus) * t_prox * b2b_boost * tst_gate;
	}

	// 1) 高度与出生区抗爆发二次方护栏（计入虚拟上涨垃圾高度 risen_garb，消除中列高压盲区！）
	const int risen_garb = (std::max)(0, eff_mh - nm.roof);
	const int spawn_h = static_cast<int>(geom.raw_spawn_h) + risen_garb;
	score += double(detail::tier_pick(tier, w.height_safe, w.height_cheese, w.height_critical) * mh
		+ (mh > over_mid_h ? w.height_over_mid * (mh - over_mid_h) : 0)
		+ (mh > over_crit_h ? w.height_over_crit * (mh - over_crit_h) : 0)
		+ (spawn_h > spawn_warn_h ? w.spawn_over_warn * (spawn_h - spawn_warn_h) : 0)
		+ w.pending_penalty * rem_garb);
	if (spawn_h > spawn_warn_h) {
		const double sd = double(spawn_h - spawn_warn_h);
		score -= 160.0 * sd * sd;
	}
	if (w.clear_ready_bonus != 0 && (mh >= 5 || rem_garb > 0)) {
		const double cr_scale = (rem_garb > 0) ? 1.5 : 1.0;
		if (clear_ready) score += double(w.clear_ready_bonus) * cr_scale;
		else if (mh >= 7 || rem_garb > 0) score -= double(w.clear_ready_bonus) * (rem_garb > 0 ? 1.5 : 0.75);
	}

	// 4) 战略暂存与视界叶续价值（保 T/I + 叶节点保 B2B / 连击延续势能，随高度平滑衰减防恋战）
	if (tier < 2) {
		if (hold_p == Piece::T) score += double(w.hold_t_reserve) * offense_att;
		else if (hold_p == Piece::I) score += double(w.hold_i_reserve) * offense_att;
		if (eff_b2b_leaf) score += double(tier == 0 ? w.leaf_b2b_bonus : (w.leaf_b2b_bonus / 2)) * offense_att;
	}
	if (eff_ren_leaf >= 2) {
		score += double(w.leaf_combo_bonus * (eff_ren_leaf - 1));
	}

	// 6) PC 跑道势能
	if (pc_need > 0 && zero_cavities) score += double(w.pc_runway[std::clamp(pc_need, 0, 8)]);

	return double(static_cast<int>(std::llround(score)));
}

inline double evaluate_board(const Board& cb, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}, bool* out_special = nullptr) noexcept {
	return evaluate_board_map(cb.to_map(), eff_mh, b2b, ren, rem_garb, hold_p, cur_p, next_q, bag_mask, w, out_special);
}

}  // namespace pw
