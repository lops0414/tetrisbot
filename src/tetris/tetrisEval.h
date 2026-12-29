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
		for (int x = 0; x < kWidth; ++x) { b.cols[x] = map.data[x]; b.heights[x] = map.top[x]; }
		return b;
	}
	[[nodiscard]] TetrisMap to_map() const noexcept {
		TetrisMap m(kWidth, kTotalH);
		int r = 0, c = 0;
		for (int x = 0; x < kWidth; ++x) {
			m.data[x] = cols[x];
			m.top[x] = heights[x];
			if (heights[x] > r) r = heights[x];
			c += std::popcount(cols[x]);
		}
		m.roof = r;
		m.count = c;
		return m;
	}
	void recompute_heights() noexcept {
		for (int x = 0; x < kWidth; ++x) heights[x] = 64 - std::countl_zero(cols[x]);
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
		int r = 0; for (int i = 0; i < kWidth; ++i) r += std::popcount(cols[i]); return r;
	}
	[[nodiscard]] bool empty() const noexcept {
		for (int i = 0; i < kWidth; ++i) if (cols[i]) return false; return true;
	}
	[[nodiscard]] std::uint64_t hash64(std::uint64_t ctx) const noexcept {
		std::uint64_t h = TetrisMap::splitmix64(ctx);
		for (int i = 0; i < kWidth; ++i)
			h = TetrisMap::splitmix64(h ^ (cols[i] + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1)));
		return h ? h : 1ULL;
	}
	int clear() noexcept {
		TetrisMap tmp;
		for (int i = 0; i < kWidth; ++i) tmp.data[i] = cols[i];
		const int c = tmp.clear_lines();
		if (c) for (int i = 0; i < kWidth; ++i) { cols[i] = tmp.data[i]; heights[i] = tmp.top[i]; }
		return c;
	}
	void place(const TetrisNode& land) noexcept {
		for (const auto& pt : land.data().points) {
			const int x = land.x + pt.x, y = land.y + pt.y;
			if (static_cast<unsigned>(x) < kWidth && static_cast<unsigned>(y) < 64U)
				cols[x] |= (1ULL << y);
		}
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
//  强力专家评估（含 TST/复合 T-Slot 阶梯 + B2B 强保护 + PC 强引导 + 高空干净 Downstack）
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

	// 适度收敛纸面 T-Slot 虚高分，避免未引爆摆槽压过真实攻击/下挖；强激励真实连击与反击爆发
	int tslot_safe[4] = { 180, 360, 660, 1120 };
	int tslot_cheese[4] = { 55, 260, 600, 1080 };
	int compound_tslot_bonus = 720; // 每层复合 T-Slot 链（STSD / Imperial Cross / DT / BT / C-Spin）
	int compound_bridge_bonus = 240; // 1 层成型 T-Slot 下方已露出第 2 层屋檐的过渡桥梁奖励
	int tst_setup_bonus = 180;
	int t_valley_safe = 62, t_valley_cheese = 38;
	int height_safe = -34, height_cheese = -52, height_critical = -70;
	// 危急期单行侧边高度边际 = -(70+115+160) = -345，严格低于空洞(-680)+洞行(-180)+压块(-240)，确保宁可侧边整齐堆高 1 行也绝不造洞！
	int height_over_mid = -115, height_over_crit = -160, spawn_over_warn = -210, pending_penalty = -185;
	int well_safe = 52, well_cheese = 24;
	int well_mask[10] = { 28, 10, 10, 48, 42, 22, 48, 10, 10, 28 };
	int bump = -15, bump_critical = -34, transition_safe = -12, transition_critical = -28;
	int cavities_safe = -390, cavities_cheese = -450, cavities_critical = -680;
	int hole_lines_safe = -55, hole_lines_cheese = -95, hole_lines_critical = -180;
	int overhangs_safe = -135, overhangs_cheese = -185, overhangs_critical = -320;
	int blocker_safe = -80, blocker_cheese = -135, blocker_critical = -240;
	int extra_blocker_safe = -45, extra_blocker_cheese = -75, extra_blocker_critical = -110;
	int hmin_safe = -22, hmin_cheese = -44, hmin_critical = -76;
	int cover_safe = -24, cover_cheese = -38, cover_critical = -85;
	int pc_runway[9] = { 0, 4200, 2600, 1750, 1150, 780, 520, 340, 220 };
	int b2b_safe = 360, b2b_cheese = 240;
	int ren_step = 110;
	int ren_bonus[5] = { 240, 480, 760, 1060, 1380 };
	int action_base = 0, pc_bonus = 4500, burst10_bonus = 1100;
	int ts_action_safe[3] = { 280, 2080, 4300 };
	int ts_action_cheese[3] = { 440, 2080, 4200 };
	int mini_critical = 140, mini_cheese = 40, mini_safe2 = -40, mini_safe1 = -160;
	int tetris_bonus = 1040, clear_critical = 260, clear_cheese = 155;
	int safe_clear[3] = { -280, -185, -85 };
	int dirty_clear[3] = { -55, -25, 0 }; // 当盘面已存在 >=3 空洞时放开非 B2B 清理，防止洞数堆积超门禁
	int pending_cancel = 200, canceled_bonus = 390;
	int combo_safe = 280, combo_cheese = 240, combo_tetris = 400;
	int b2b_hit_safe = 800, b2b_hit_cheese = 600;
	int b2b_break_safe = -580, b2b_break_cheese = -360;
	int t_penalty_safe = -520, t_penalty_cheese = -160;
	int i_penalty = -160, hold_penalty = -6, sent_weight = 220;
	int soft_drop_base = -90, soft_drop_step = -8, soft_drop_cap = -210;
	int low_burn_bonus = 45;
	// 神经门控超参（Sigmoid/SwiGLU 软开关：仅在真实半成型屋檐构筑期温和缓解局部凹凸与悬檐，绝不补贴空洞！）
	double gate_overhang_relief = 0.62;
	double gate_bump_relief = 0.35;
	double gate_trans_relief = 0.30;
	double gate_cover_relief = 0.25;
	double gate_cavity_relief = 0.0;
};

namespace detail {
inline int tier_of(int mh, int pend, const Weights& w) noexcept {
	if (mh >= w.critical_height) return 2;
	if (mh >= w.cheese_height) return 1;
	// 低盘面（如 mh=4, pend=4）保持安全档保 B2B 高 APL，绝不因少量待发垃圾恐慌乱消单/双行！
	if (pend >= w.cheese_pending && mh + pend >= w.cheese_height + 2) return 1;
	return 0;
}

inline bool fits_t(const Board& b, int rot, int x, int y) noexcept {
	for (const auto& c : TetrisNode::rotateDatas[static_cast<int>(Piece::T)][rot].points)
		if (!b.is_air_or_empty(x + c.x, y + c.y)) return false;
	return true;
}

inline std::pair<int, int> get_well_raw(const std::uint64_t cols[10], const int h[10]) noexcept {
	int wx = 0;
	for (int i = 1; i < 10; ++i) if (h[i] < h[wx]) wx = i;
	std::uint64_t m = ~0ULL;
	for (int i = 0; i < 10; ++i) if (i != wx) m &= cols[i];
	return { std::countr_one(m >> h[wx]), wx };
}

inline std::pair<int, int> get_well(const Board& cb, const int h[10]) noexcept {
	return get_well_raw(cb.cols.data(), h);
}

inline int get_bump(const int h[10], int wx) noexcept {
	int bmp = 0, left = (wx == 0) ? 1 : 0;
	for (int i = 1; i < 10; ++i) {
		if (i == wx) continue;
		const int d = h[left] - h[i];
		bmp += d * d;
		left = i;
	}
	return bmp;
}

inline int get_transition_raw(const std::uint64_t cols[10], int mh) noexcept {
	if (mh <= 0) return 0;
	const std::uint64_t wm = (1ULL << mh) - 1ULL;
	int res = std::popcount((~cols[0]) & wm) + std::popcount((~cols[9]) & wm);
	for (int i = 0; i < 9; ++i) res += std::popcount(cols[i] ^ cols[i + 1]);
	return res;
}

inline int get_transition(const Board& cb, int mh) noexcept {
	return get_transition_raw(cb.cols.data(), mh);
}

struct HoleMetrics { int cavities, overhangs, top_blocker, hmin, cover, hole_lines, extra_blocker = 0, garb_blk = 0; };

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
	std::uint64_t z1 = 0ULL, z2 = 0ULL;
	for (int x = 0; x < kWidth; ++x) {
		const std::uint64_t e = ~m.data[x];
		z2 |= (z1 & e);
		z1 |= e;
	}
	FastHoleStats fs{};
	fs.clean9_rows = z1 & ~z2;
	int top_hy = -1;
	for (int x = 0; x < kWidth; ++x) {
		if (m.top[x] <= 1) continue;
		const std::uint64_t col = m.data[x];
		const std::uint64_t below = (1ULL << m.top[x]) - 1ULL;
		const std::uint64_t empty = (~col) & below;
		if (empty) {
			fs.empty_hcols |= static_cast<std::uint16_t>(1U << x);
			fs.raw_holes += std::popcount(empty);
			const std::uint64_t rh = empty & (col >> 1);
			if (rh) {
				fs.roof_holes += std::popcount(rh);
				fs.roof_hcols |= static_cast<std::uint16_t>(1U << x);
				const int hy = 63 - std::countl_zero(rh);
				const int blk = m.top[x] - 1 - hy;
				if (hy > top_hy) { top_hy = hy; fs.top_hole_blk = blk; }
				else if (hy == top_hy && blk < fs.top_hole_blk) { fs.top_hole_blk = blk; }
			}
			fs.self_holes += std::popcount(empty & ~fs.clean9_rows);
		}
	}
	return fs;
}

inline HoleMetrics get_hole_metrics_raw(const std::uint64_t cols[10], const int h[10], int wx,
	const std::uint64_t* pre_clean9 = nullptr, std::uint16_t empty_hcols = 0x3FFU) noexcept {
	if (empty_hcols == 0U) return { 0, 0, 0, h[wx], 0, 0, 0, 0 };
	std::uint64_t clean9_rows = 0ULL;
	if (pre_clean9) {
		clean9_rows = *pre_clean9;
	}
	else {
		std::uint64_t z1 = 0ULL, z2 = 0ULL;
		for (int x = 0; x < 10; ++x) {
			const std::uint64_t e = ~cols[x];
			z2 |= (z1 & e);
			z1 |= e;
		}
		clean9_rows = z1 & ~z2;
	}

	int cavities = 0, overhangs = 0, cov = 0, top_cav_y = -1, top_blocker = 0, sum_blk = 0;
	int top_garb_y = -1, garb_blk = 0;
	std::uint64_t cav_rows = 0ULL;
	for (unsigned em = empty_hcols; em; em &= em - 1U) {
		const int x = std::countr_zero(em);
		if (h[x] <= 1) continue;
		for (std::uint64_t ho = (~cols[x]) & ((1ULL << h[x]) - 1ULL); ho; ho &= ho - 1ULL) {
			const int y = std::countr_zero(ho);
			const int blk = h[x] - 1 - y;
			const bool is_roof = ((cols[x] >> (y + 1)) & 1ULL) != 0ULL;
			const bool adj_open = (x > 0 && h[x - 1] <= y) || (x < 9 && h[x + 1] <= y);
			const bool is_shallow_overhang = is_roof && (blk == 1) && adj_open;
			if (is_shallow_overhang) {
				++overhangs;
				cov += 1;
			}
			else {
				cav_rows |= (1ULL << y);
				if (is_roof && (((clean9_rows >> y) & 1ULL) != 0ULL)) {
					const int gb = (std::min)(blk, 6);
					if (y > top_garb_y) { top_garb_y = y; garb_blk = gb; }
					else if (y == top_garb_y && gb < garb_blk) { garb_blk = gb; }
				}
				const bool is_clean_garb_cont = !is_roof
					&& (((clean9_rows >> y) & 1ULL) != 0ULL)
					&& (((clean9_rows >> (y + 1)) & 1ULL) != 0ULL);
				if (!is_clean_garb_cont) {
					++cavities;
					sum_blk += (std::min)(blk, 6);
					if (y > top_cav_y) { top_cav_y = y; top_blocker = blk; }
					else if (y == top_cav_y && blk < top_blocker) top_blocker = blk;
					cov += (std::min)(blk, 5);
				}
			}
		}
	}
	const int extra_blocker = (std::max)(0, sum_blk - top_blocker);
	return { cavities, overhangs, top_blocker, h[wx], cov, std::popcount(cav_rows), extra_blocker, garb_blk };
}

inline HoleMetrics get_hole_metrics(const Board& cb, const int h[10], int wx,
	const std::uint64_t* pre_clean9 = nullptr) noexcept {
	return get_hole_metrics_raw(cb.cols.data(), h, wx, pre_clean9);
}

struct PreHoleStats { int roof = 0, raw = 0, top_blk = 0; };

inline PreHoleStats count_hole_stats_ext(const TetrisMap& m) noexcept {
	PreHoleStats ps{};
	int top_hy = -1;
	for (int x = 0; x < kWidth; ++x) {
		if (m.top[x] <= 1) continue;
		const std::uint64_t col = m.data[x];
		const std::uint64_t below = (1ULL << m.top[x]) - 1ULL;
		const std::uint64_t empty = (~col) & below;
		if (!empty) continue;
		ps.raw += std::popcount(empty);
		const std::uint64_t rh = empty & (col >> 1);
		if (rh) {
			ps.roof += std::popcount(rh);
			const int hy = 63 - std::countl_zero(rh);
			const int blk = m.top[x] - 1 - hy;
			if (hy > top_hy) { top_hy = hy; ps.top_blk = blk; }
			else if (hy == top_hy && blk < ps.top_blk) { ps.top_blk = blk; }
		}
	}
	return ps;
}

inline std::pair<int, int> count_hole_stats(const TetrisMap& m) noexcept {
	const auto ps = count_hole_stats_ext(m);
	return { ps.roof, ps.raw };
}

// 统计非 9/10 满行洁净 TOJ 垃圾的封闭空洞（用于避免吃洁净垃圾误触发中盘乱消 Single）
inline int count_self_holes(const TetrisMap& m) noexcept {
	std::uint64_t z1 = 0ULL, z2 = 0ULL;
	for (int x = 0; x < kWidth; ++x) {
		const std::uint64_t e = ~m.data[x];
		z2 |= (z1 & e);
		z1 |= e;
	}
	const std::uint64_t clean9_rows = z1 & ~z2;
	int h = 0;
	for (int x = 0; x < kWidth; ++x) {
		if (m.top[x] <= 1) continue;
		const std::uint64_t empty = (~m.data[x]) & ((1ULL << m.top[x]) - 1ULL);
		h += std::popcount(empty & ~clean9_rows);
	}
	return h;
}

inline bool pc_next_raw(const std::uint64_t cols[10], int c, int np) noexcept {
	if (static_cast<unsigned>(np) >= 7U) return false;
	if (c != 6 && c != 16 && c != 26 && c != 36) return false;
	if (np == 0) {
		if (c == 36) { for (int i = 0; i < 10; ++i) if (!cols[i]) return true; }
		else if (c == 6) { for (int i = 0; i < 7; ++i) if (!cols[i] && !cols[i + 1] && !cols[i + 2] && !cols[i + 3]) return true; }
	}
	else if (np == 1 && c == 16) { for (int i = 0; i < 9; ++i) if (!cols[i] && !cols[i + 1]) return true; }
	else if (np == 2 && c == 16) { for (int i = 0; i < 8; ++i) if (cols[i] == 1 && !cols[i + 1] && cols[i + 2] == 1) return true; }
	else if (np == 3 && c == 16) { for (int i = 0; i < 8; ++i) if (cols[i] == 2 && !cols[i + 1] && cols[i + 2] == 1) return true; }
	else if (np == 4 && c == 16) { for (int i = 0; i < 8; ++i) if (cols[i] == 1 && !cols[i + 1] && cols[i + 2] == 2) return true; }
	else if (np == 6) {
		if (c == 26) { for (int i = 0; i < 9; ++i) if (cols[i] == 3 && !cols[i + 1]) return true; }
		else if (c == 16) { for (int i = 0; i < 8; ++i) if ((!cols[i] && cols[i + 1] == 1 && cols[i + 2] == 1) || (cols[i] == 2 && cols[i + 1] == 2 && !cols[i + 2])) return true; }
	}
	else if (np == 5) {
		if (c == 26) { for (int i = 0; i < 9; ++i) if (!cols[i] && cols[i + 1] == 3) return true; }
		else if (c == 16) { for (int i = 0; i < 8; ++i) if ((cols[i] == 1 && cols[i + 1] == 1 && !cols[i + 2]) || (!cols[i] && cols[i + 1] == 2 && cols[i + 2] == 2)) return true; }
	}
	return false;
}

inline int compute_pc_need_raw(const std::uint64_t cols[10], int cnt, const int h[10], int rg, int cp, const std::array<int, 5>& nq, int hp) noexcept {
	if (rg > 0) return 0;
	if (!cnt || cnt > 36 || (cnt & 1)) return 0;
	if (pc_next_raw(cols, cnt, cp) || pc_next_raw(cols, cnt, hp) || pc_next_raw(cols, cnt, nq[0])) return 1;
	int ht = *std::max_element(h, h + 10);
	if (ht > 4) return 0;
	if ((ht * 10 - cnt) & 3) ++ht;
	int ph = 0;
	while (ht <= 4) {
		const std::uint64_t m = (1ULL << ht) - 1ULL;
		int e = 0; bool ok = true;
		for (int i = 0; i < 10 && ok; ++i) {
			if (cols[i] == m && (e & 3)) ok = false;
			e += ht - std::popcount(cols[i]);
			if (cols[i] != m && !(cols[i] == 0 && ht == 4)) {
				const std::uint64_t ho = (~cols[i]) & m, l = i ? cols[i - 1] : m, r = i < 9 ? cols[i + 1] : m;
				if ((ho & l & r) == ho) ok = false;
			}
		}
		if (ok) { ph = ht; break; }
		ht += 2;
	}
	if (!ph) return 0;
	const int need = (ph * 10 - cnt) / 4;
	if (need < 2 || need > 8) return 0;
	int par = 0;
	for (int i = 0; i < 10; ++i) par += (i & 1) ? std::popcount(cols[i]) : -std::popcount(cols[i]);
	par = std::abs(par) / 2;
	if (need > 6) return par <= need ? need : 0;
	int seq[7]{}, sn = 0; seq[sn++] = cp;
	for (int i = 0; i < 5 && sn < need; ++i) seq[sn++] = nq[i];
	int cm = 0, nlj = 0;
	for (int i = 0; i < sn; ++i) { const int p = seq[i]; cm += (p == 5 || p == 6 || p == 2) ? 1 : (p == 0 ? 2 : 0); if (p != 5 && p != 6) ++nlj; }
	if (hp >= 0) { cm += (hp == 5 || hp == 6 || hp == 2) ? 1 : (hp == 0 ? 2 : 0); if (hp != 5 && hp != 6) ++nlj; }
	if (par > cm) return 0;
	const int mc = need - (std::min)(nlj, need);
	return (mc == cm && ((par ^ mc) & 1)) ? 0 : need;
}

inline int compute_pc_need(const Board& cb, const int h[10], int rg, int cp, const std::array<int, 5>& nq, int hp) noexcept {
	return compute_pc_need_raw(cb.cols.data(), cb.count(), h, rg, cp, nq, hp);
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
	bool has_roof = false; // 是否具备真实合法屋檐（严防无屋檐空沟误判）
};

namespace detail {
inline double sigmoid(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) noexcept { return x * sigmoid(x); }

// 1) TSD 精确屋檐检测（要求真实 3 角 + 明确左/右悬檐 + 天空通路 + 物理合法占位；位迭代 hole_cols 零空转）
inline std::optional<TetrisNode> tslot_tsd(const TetrisMap& map, std::uint16_t hole_cols = 0x3FFU) noexcept {
	if (map.roof < 2 || hole_cols == 0U) return std::nullopt;
	for (unsigned m = hole_cols & 0xFFU; m; m &= m - 1U) {
		const int x = std::countr_zero(m);
		const int h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h2 >= 0 && h1 <= h2 - 1 && map(x, h2) && !map(x, h2 + 1) && map(x, h2 + 2)) {
			const TetrisNode t(Piece::T, x, h2, 2);
			if (t.check(map)) return t;
		}
	}
	for (unsigned m = (hole_cols >> 2) & 0xFFU; m; m &= m - 1U) {
		const int x = std::countr_zero(m);
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1;
		if (h0 >= 0 && h1 <= h0 - 1 && map(x + 2, h0) && !map(x + 2, h0 + 1) && map(x + 2, h0 + 2)) {
			const TetrisNode t(Piece::T, x, h0, 2);
			if (t.check(map)) return t;
		}
	}
	return std::nullopt;
}

// 2) TST / STSD / Imperial Cross 竖井入口与屋檐检测（精确复现 main 分支几何条件；位迭代 hole_cols 零空转）
inline std::optional<TetrisNode> tslot_tst(const TetrisMap& map, std::uint16_t hole_cols = 0x3FFU) noexcept {
	if (map.roof < 4 || hole_cols == 0U) return std::nullopt;
	const unsigned cand = (hole_cols | (hole_cols >> 2)) & 0xFFU;
	for (unsigned m = cand; m; m &= m - 1U) {
		const int x = std::countr_zero(m);
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h1 >= 2 && h0 <= h1 && h1 < h2) {
			if (!((hole_cols >> (x + 2)) & 1U)) continue;
			if (map(x - 1, h1 + 1) == map(x - 1, h1 + 2)
				&& !map(x + 1, h1 - 1)
				&& !map(x + 2, h1) && !map(x + 2, h1 - 1) && !map(x + 2, h1 - 2)
				&& !map(x + 2, h1 + 1) && map(x + 2, h1 + 2)) {
				const TetrisNode t(Piece::T, x + 1, h1 - 2, 3);
				if (t.check(map)) return t;
			}
		}
		else if (h1 >= 2 && h2 <= h1 && h1 < h0) {
			if (!((hole_cols >> x) & 1U)) continue;
			if (map(x + 3, h1 + 1) == map(x + 3, h1 + 2)
				&& !map(x + 1, h1 - 1)
				&& !map(x, h1) && !map(x, h1 - 1) && !map(x, h1 - 2)
				&& !map(x, h1 + 1) && map(x, h1 + 2)) {
				const TetrisNode t(Piece::T, x - 1, h1 - 2, 1);
				if (t.check(map)) return t;
			}
		}
	}
	return std::nullopt;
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
	std::uint16_t mask = 0U;
	for (int x = 0; x < kWidth; ++x) {
		if (m.top[x] > 1 && m.data[x] != ((1ULL << m.top[x]) - 1ULL))
			mask |= static_cast<std::uint16_t>(1U << x);
	}
	return mask;
}

// 迭代虚拟放置检测：命中 TSD/TST/Cave/Imperial Cross 后在 work 上虚拟落 T 消行，
// 持续检测自然暴露出的下一层 T-Slot（精确识别 DT/BT/C-Spin/STSD/Imperial Cross 等复合结构）
inline TSlotInfo scan_tslots_impl(const TetrisMap& src, TetrisMap& work, int max_iter = 3,
	std::uint16_t init_hcols = 0x3FFU) noexcept {
	TSlotInfo info{};
	for (int iter = 0; iter < max_iter; ++iter) {
		const TetrisMap& cur_map = (iter == 0) ? src : work;
		const std::uint16_t hcols = (iter == 0 && init_hcols != 0x3FFU) ? init_hcols : hole_cols_mask(cur_map);
		if (hcols == 0U) break;
		std::optional<TetrisNode> piece;
		if (auto tsd = tslot_tsd(cur_map, hcols)) {
			piece = tsd;
		}
		else if (auto tst = tslot_tst(cur_map, hcols)) {
			// 同时评估 cave_tslot / Imperial Cross (rs^=2) / 原生 TST，择优取最大合法消行数（避免 cave 1 行遮蔽 Imperial Cross 2 行！）
			auto eval_cand = [&](const TetrisNode& cand) -> int {
				if (!cand.check(cur_map)) return -1;
				TetrisMap tmp = cur_map;
				return static_cast<int>(cand.attach(tmp));
			};
			int best_cl = -1;
			if (auto cave = cave_tslot(cur_map, *tst)) {
				const int ccl = eval_cand(*cave);
				if (ccl > best_cl) { best_cl = ccl; piece = cave; }
			}
			const int corners = cur_map(tst->x, tst->y) + cur_map(tst->x, tst->y + 2)
				+ cur_map(tst->x + 2, tst->y) + cur_map(tst->x + 2, tst->y + 2);
			if (corners >= 3 && !tst->check(cur_map, tst->x, tst->y - 1)) {
				TetrisNode imperial = *tst;
				imperial.rs ^= 2;
				if (imperial.check(cur_map) && imperial.getDrop(cur_map) == 0) {
					const int icl = eval_cand(imperial);
					if (icl > best_cl) { best_cl = icl; piece = imperial; }
				}
				const int tcl = eval_cand(*tst);
				if (tcl > best_cl) { best_cl = tcl; piece = tst; }
			}
		}
		if (!piece || !piece->check(cur_map)) break;

		TetrisMap next_map = cur_map;
		const int cl = static_cast<int>(piece->attach(next_map));
		info.has_roof = true;
		if (cl >= 2) {
			++info.count;
			if (cl == 2) ++info.t2_slots;
			else ++info.t3_slots;
			work = next_map; // 迭代更新虚拟棋盘，探测下层自然形成的复合 T-Slot！
		}
		else {
			++info.partial_roof;
			info.partial_lines = cl;
			break;
		}
	}
	if (info.count >= 2) info.compound = info.count - 1;
	return info;
}

// 半成型 TST 塔形识别：3 行深竖槽 + 单侧凸耳已就位（零拷贝直读 TetrisMap）
inline bool has_tst_setup_map(const TetrisMap& cb, const int h[10], int max_base = 9) noexcept {
	for (int x = 1; x <= 8; ++x) {
		const int base = h[x];
		if (base > max_base) continue;
		if (base > 0 && !cb.is_occupied(x, base - 1)) continue;
		if (cb.is_occupied(x, base) || cb.is_occupied(x, base + 1) || cb.is_occupied(x, base + 2)) continue;
		// 左侧凸耳悬檐（x-1 处 y=base 实心支撑、y=base+1 空、y=base+2 实心，右侧墙壁 >= base+2）
		if (x >= 2 && h[x - 1] >= base + 3 && h[x + 1] >= base + 2
			&& cb.is_occupied(x - 1, base) && !cb.is_occupied(x - 1, base + 1) && cb.is_occupied(x - 1, base + 2))
			return true;
		// 右侧凸耳悬檐（x+1 处 y=base 实心支撑、y=base+1 空、y=base+2 实心，左侧墙壁 >= base+2）
		if (x <= 7 && h[x + 1] >= base + 3 && h[x - 1] >= base + 2
			&& cb.is_occupied(x + 1, base) && !cb.is_occupied(x + 1, base + 1) && cb.is_occupied(x + 1, base + 2))
			return true;
	}
	return false;
}

struct EvalTT {
	static constexpr std::size_t kSize = 32768, kMask = kSize - 1;
	struct Entry { std::uint64_t key = 0; int val = 0; };
	std::array<Entry, kSize> tab{};
	std::uint64_t lookups = 0, hits = 0;
	bool probe(std::uint64_t k, int& out) noexcept {
		++lookups;
		const auto& e = tab[k & kMask];
		if (e.key == k) { ++hits; out = e.val; return true; }
		return false;
	}
	void store(std::uint64_t k, int v) noexcept { tab[k & kMask] = { k, v }; }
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

inline double evaluate_action(const TetrisNode& land, bool use_hold, int clear,
	bool pre_b2b, bool post_b2b, bool b2b_hit, int nren, bool pc,
	int canceled, int sent, int pre_pend, int mh, const Weights& w = {},
	int burned_cells = 4, int post_holes = 0, int ate_garb = 0, int post_raw_holes = 0,
	int post_self_holes = -1, int pre_roof_holes = -1, int pre_raw_holes = -1,
	int pre_top_blk = -1, int post_top_blk = -1, int post_clear_dist = 1) noexcept {
	const int spin = (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	const int tier = detail::tier_of(mh, pre_pend, w);
	const int sh = (post_self_holes >= 0) ? post_self_holes : post_holes;
	const bool clean_board = (sh <= 2);
	const bool active_combo = (nren >= 2);
	const bool dug_roof = (pre_roof_holes > 0 && post_holes < pre_roof_holes);
	const bool dug_hole = dug_roof
		|| (pre_raw_holes >= 0 && post_raw_holes < pre_raw_holes && sh >= 3);
	const bool need_downstack = (tier == 2)
		|| (mh >= 15)
		|| (mh >= 13 && sh >= 3)
		|| (pre_pend > 0 && mh + pre_pend >= 17);
	int acc = w.action_base;
	if (pc) acc += w.pc_bonus;
	else if (clear > 0) {
		if (spin == 2) acc += (tier >= 1 ? w.ts_action_cheese : w.ts_action_safe)[(std::min)(2, clear - 1)];
		else if (spin == 1) acc += tier == 2 ? clear * w.mini_critical : (tier == 1 ? clear * w.mini_cheese : (clear >= 2 ? w.mini_safe2 : w.mini_safe1));
		else if (clear >= 4) acc += (tier == 2 ? (w.tetris_bonus + 2 * w.clear_critical) : w.tetris_bonus);
		else if (tier == 2) acc += clear * w.clear_critical;
		else if (active_combo) {
			// 浅连击 (nren<=3) 且盘面干净低压时禁止白烧 1 行低效 single；深连击/脏盘面/承压完全放开
			if (clear == 1 && spin == 0 && nren <= 3 && tier == 0 && clean_board && !need_downstack) acc += -90;
		}
		else if (dug_hole) {
			// 真实揭开被掩埋垃圾洞/封闭洞的消行：仅在承压/脏盘面/多行消行时放宽，安全浅盘面 (mh<=8 且 raw_holes<=2) 禁止用 0 攻单消烧掉洁净燃料！
			if (clear == 1 && tier == 0 && clean_board && pre_pend == 0 && mh <= 8 && pre_raw_holes <= 2) {
				acc += -155;
			}
			else {
				acc += w.dirty_clear[clear - 1];
				if (pre_roof_holes >= 0 && post_holes < pre_roof_holes)
					acc += 85 * (pre_roof_holes - post_holes);
			}
		}
		else if (tier == 1) {
			// 中高盘面仍干净且无重压时严守 B2B/APL，禁止乱消 1~2 行碎块；脏盘面或高危压顶平衡下挖速度与 APL
			if (!need_downstack) acc += w.safe_clear[clear - 1];
			else acc += (clear == 1 ? (mh >= 14 ? 40 : -35) : clear * w.clear_cheese);
		}
		else acc += (clean_board ? w.safe_clear[clear - 1] : w.dirty_clear[clear - 1]);
		if (pre_pend > 0) {
			acc += canceled * w.canceled_bonus;
			// 仅在真正抵消垃圾或临近危急线需要阻断顶起时奖励 pending_cancel，杜绝低中盘面刷 0 攻 Single 骗分！
			if (canceled > 0 || mh + pre_pend >= 16) acc += w.pending_cancel;
		}
		if (nren > 1) {
			static constexpr int kCG[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
			acc += (tier >= 1 ? w.combo_cheese : w.combo_safe) * kCG[(std::min)(11, nren)];
			if (clear == 4 || spin == 2) acc += w.combo_tetris;
		}
		if (burned_cells > 0 && burned_cells < 4 && (need_downstack || nren >= 2 || spin == 2))
			acc += (4 - burned_cells) * (tier == 2 ? (w.low_burn_bonus * 2) : w.low_burn_bonus);
	}
	// 平滑吃垃圾代价：安全/中盘面干净 TOJ 垃圾是反打燃料，禁止用 -1640 断崖逼出 0 攻 Single 乱消！
	if (ate_garb > 0) {
		if (mh <= 13) acc -= 28 * ate_garb;
		else if (mh <= 15) acc -= 90 * ate_garb * (mh - 12);
		else acc -= 180 * ate_garb * (mh - 13);
	}
	const int tot_atk = sent + canceled;
	if (clear > 0 && !pc && !need_downstack && tier < 2) {
		const int eff_delta = tot_atk * 100 - 150 * clear;
		const double eff_w = (tier == 0) ? 0.55 : 0.25;
		acc += static_cast<int>(std::clamp(eff_w * static_cast<double>(eff_delta), -160.0, 320.0));
	}
	if (tot_atk >= 4) {
		const int ex = (std::min)(tot_atk, 14) - 3;
		acc += 120 * ex + 38 * ex * ex;
	}
	if (tot_atk >= 10) acc += 450; // 10+ 单发爆发/PC 里程碑加成
	// 反打溢出奖励：成功抵消对手一波攻势并打出反击溢出伤害
	if (pre_pend >= 3 && canceled >= 3 && sent >= 2) {
		acc += 140 + 45 * (std::min)(sent, 10);
	}
	// T2/T3 起手续爆协同（对齐宗师 T2->Combo->T4 节奏：打出 T2/T3 且落盘后 1 块即可续消连击）
	if (spin == 2 && clear >= 2 && post_clear_dist == 1) {
		acc += 240;
	}
	// 攻击后防御反打准备度：仅在真正高危压顶期 (mh >= 11) 发出攻击后陷入 3+ 块无消行真空期时重罚！
	if (sent >= 2 && mh >= 11 && post_clear_dist >= 3) acc -= 85 * (post_clear_dist - 2);
	if (clear > 0 && b2b_hit) acc += (tier >= 1 ? w.b2b_hit_cheese : w.b2b_hit_safe);
	if (tier < 2 && clear > 0 && pre_b2b && !post_b2b && !pc) {
		// 承受大爆发高危压顶、高连击续航或真实解封垃圾井时放开 B2B 断链罚分，干净盘面严禁白断 B2B
		if (active_combo && nren >= 4) acc += 0;
		else if (active_combo && nren == 3 && !need_downstack) acc += -220;
		else if (dug_roof && (pre_raw_holes >= 4 || mh >= 9)) acc += -260;
		else if (need_downstack) acc += (tier == 1 && mh <= 14) ? -180 : 0;
		else if (tier == 0) acc += clean_board ? w.b2b_break_safe : (w.b2b_break_safe / 2);
		else acc += w.b2b_break_cheese;
	}
	// 严格 waste-T 评估（真实统计口径保持 !(spin==2 && clear>=2) 不变，但 B2B/抗压 T1 绝不再遭 -520 误伤！）
	const bool combo_ext_t = (clear > 0 && nren >= 4);
	const bool combo_ext_i = (clear > 0 && nren >= 2);
	if (!pc && !need_downstack) {
		if (!combo_ext_t && land.type == Piece::T) {
			if (spin == 2 && clear == 1) acc += (tier == 0 && pre_pend == 0 && nren < 2 && mh < 9) ? -220 : 0;
			else if (!(spin == 2 && clear >= 2)) acc += (tier == 0 ? w.t_penalty_safe : -380);
		}
		if (!combo_ext_i && land.type == Piece::I && clear < 4) acc += (tier == 0 ? w.i_penalty : -120);
	}
	else if (!pc && tier == 1 && !combo_ext_t) {
		if (land.type == Piece::T && !(spin == 2 && clear >= 1)) acc += w.t_penalty_cheese;
	}
	if (!pc && use_hold) acc += w.hold_penalty;
	// 软降惩罚（精准对齐 main::soft_drop）：仅对能够完成 T-Spin 消行的 T 块、PC 及危急期豁免
	const bool is_tspin_clear = (land.type == Piece::T && spin > 0 && clear > 0);
	if (!pc && tier < 2 && land.step > 0 && !is_tspin_clear) {
		const int raw_sd = (std::max)(w.soft_drop_cap, w.soft_drop_base + land.step * w.soft_drop_step);
		acc += (tier == 1) ? (raw_sd / 2) : raw_sd;
	}
	return double(acc + sent * w.sent_weight);
}

inline double evaluate_board_map(const TetrisMap& nm, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}, bool* out_special = nullptr,
	int max_ts_iters = 3, const detail::FastHoleStats* pre_hs = nullptr, bool use_tt = true,
	int pre_cd = -1) noexcept {
	const bool has_t_next = (cur_p == Piece::T) || (next_q[0] == Piece::T) || (next_q[1] == Piece::T)
		|| (next_q[2] == Piece::T) || (next_q[3] == Piece::T) || (next_q[4] == Piece::T);
	const int tier = detail::tier_of(eff_mh, rem_garb, w);
	const int crit_h = w.critical_height;
	const int over_mid_h = (std::max)(2, crit_h - 5);
	const int over_crit_h = (std::max)(3, crit_h - 1);
	const int spawn_warn_h = (std::max)(3, crit_h - 3);
	const int safe_cap_h = (std::max)(4, crit_h - 4);
	const int danger_start_h = (std::max)(3, crit_h - 7);

	const int t_supply = (hold_p == Piece::T ? 1 : 0) + ((has_t_next || ((bag_mask & (1u << piece_id(Piece::T))) != 0u)) ? 1 : 0);
	const int ts_iters = (tier == 2) ? 0 : (std::min)(max_ts_iters, (tier == 1 ? 2 : 3));
	const int cur_id = piece_id(cur_p), hold_id = piece_id(hold_p);
	const std::uint8_t cur_nid = (cur_id < 0) ? 7U : static_cast<std::uint8_t>(cur_id);
	const std::uint8_t hold_nid = (hold_id < 0) ? 7U : static_cast<std::uint8_t>(hold_id);
	int pc_need = 0;
	if (tier == 0 && eff_mh <= 4 && rem_garb == 0) {
		std::array<int, 5> next_ids{};
		for (int i = 0; i < 5; ++i) next_ids[i] = piece_id(next_q[i]);
		pc_need = detail::compute_pc_need_raw(nm.data, nm.count, nm.top, rem_garb, cur_id, next_ids, hold_id);
	}

	std::uint64_t key = 0ULL;
	if (use_tt) {
		const std::uint64_t ctx = (std::uint64_t(b2b) << 0) | (std::uint64_t((std::min)(15, ren)) << 1)
			| (std::uint64_t((std::min)(31, rem_garb)) << 5) | (std::uint64_t(t_supply) << 10)
			| (std::uint64_t(pc_need) << 13) | (std::uint64_t((std::min)(31, eff_mh)) << 17)
			| (std::uint64_t(tier) << 22) | (std::uint64_t((std::min)(31, crit_h)) << 24)
			| (std::uint64_t(ts_iters & 3) << 29)
			| (std::uint64_t(cur_nid == 0U || hold_nid == 0U) << 31)
			| (std::uint64_t(cur_nid == 2U || hold_nid == 2U) << 32);
		key = nm.hash64(ctx);
		int cached = 0;
		if (detail::tls_tt.probe(key, cached)) {
			if (out_special) *out_special = (pc_need > 0);
			return cached;
		}
	}

	double score = 0.0;
	double paper_ts_bonus = 0.0;
	std::uint16_t roof_hcols = 0U;
	if (ts_iters > 0 && nm.roof >= 2) {
		if (pre_hs) {
			roof_hcols = pre_hs->roof_hcols;
		}
		else {
			for (int x = 0; x < 10; ++x) {
				if (nm.top[x] <= 1) continue;
				const std::uint64_t col = nm.data[x];
				const std::uint64_t below = (1ULL << nm.top[x]) - 1ULL;
				if (((~col) & (col >> 1)) & below) roof_hcols |= static_cast<std::uint16_t>(1U << x);
			}
		}
	}

	TSlotInfo ts_info{};
	TetrisMap work_copy{};
	const TetrisMap* work_ptr = &nm;
	// 无损屋檐预过滤：tslot_tsd/tst 均严格要求至少存在 1 个带屋顶封闭空洞，无屋檐时零拷贝直接跳过！
	if (ts_iters > 0 && nm.roof >= 2 && roof_hcols != 0U) {
		ts_info = detail::scan_tslots_impl(nm, work_copy, ts_iters, roof_hcols);
		if (ts_info.count > 0) work_ptr = &work_copy;
		const int* tab = (tier == 1) ? w.tslot_cheese : w.tslot_safe;
		paper_ts_bonus += double(ts_info.t2_slots * tab[2] + ts_info.t3_slots * tab[3]);
		if (ts_info.partial_roof > 0) paper_ts_bonus += double(tab[std::clamp(ts_info.partial_lines, 0, 1)]);
		// SwiGLU 自门控复合 T-Slot 奖励：仅在确实命中复合/桥梁 T-Slot 时才计算 sigmoid，避免 99% 普通盘面白跑 std::exp！
		if (ts_info.compound > 0) {
			const double safe_gate = detail::sigmoid(0.60 * double(safe_cap_h - eff_mh));
			const double swiglu = detail::silu(double(ts_info.compound)) * safe_gate;
			paper_ts_bonus += double(w.compound_tslot_bonus) * swiglu;
		}
		else if (ts_info.count >= 1 && ts_info.partial_roof > 0) {
			const double safe_gate = detail::sigmoid(0.60 * double(safe_cap_h - eff_mh));
			paper_ts_bonus += double(w.compound_bridge_bonus) * safe_gate;
		}
		if (t_supply > 0 && ts_info.count > 0) paper_ts_bonus += 55.0 * double((std::min)(t_supply, ts_info.count));
		score += paper_ts_bonus;
	}

	const TetrisMap& work = *work_ptr;
	const int* h = work.top;
	const bool tst_setup = (tier == 0 && ts_iters >= 2 && ts_info.count == 0
		&& (work_ptr != &nm || roof_hcols != 0U) && detail::has_tst_setup_map(work, h, danger_start_h));
	if (out_special) *out_special = (ts_info.has_roof || ts_info.compound > 0 || tst_setup || pc_need > 0);

	if (tier < 2 && !ts_info.has_roof) {
		int tv = 0;
		for (int x = 1; x <= 8; ++x)
			if (h[x - 1] >= h[x] + 1 && h[x + 1] >= h[x] + 1 && (std::min)(h[x - 1], h[x + 1]) - h[x] == 1 && !work.is_occupied(x, h[x])) ++tv;
		score += double((tier == 0 ? w.t_valley_safe : w.t_valley_cheese) * (std::min)(tv, 2));
		if (tst_setup) score += double(w.tst_setup_bonus);
	}

	const int maxh_w = work.roof;
	const int mh = (std::max)(eff_mh, maxh_w);

	// 神经激活软门控（Sigmoid 0~1 动态开关，全部相对动态 critical_height 计算）
	const double ts_signal = 1.6 * double(ts_info.t2_slots)
		+ 2.6 * double(ts_info.t3_slots)
		+ 2.4 * double(ts_info.compound)
		+ 1.0 * double(ts_info.partial_roof)
		+ (tst_setup ? 0.90 : 0.0);
	const double danger = (std::max)(0.0, double(mh - danger_start_h)) * 0.55
		+ (std::max)(0.0, double(rem_garb - 2)) * 0.40;
	const double ts_gate = (ts_signal > 0.0 && tier < 2)
		? detail::sigmoid(1.5 * ts_signal - 0.50 - danger)
		: 0.0;

	const bool has_partial_ts = (ts_info.partial_roof > 0 || tst_setup);
	const double overhang_scale = has_partial_ts ? (1.0 - w.gate_overhang_relief * ts_gate) : 1.0;
	const double bump_scale = 1.0 - w.gate_bump_relief * ts_gate;
	const double trans_scale = 1.0 - w.gate_trans_relief * ts_gate;
	const double cover_scale = has_partial_ts ? (1.0 - w.gate_cover_relief * ts_gate) : 1.0;
	const double cavity_scale = 1.0;

	int spawn_h = 0;
	for (int x = 3; x <= 6; ++x) if (h[x] > spawn_h) spawn_h = h[x];

	score += double((tier == 2 ? w.height_critical : (tier == 1 ? w.height_cheese : w.height_safe)) * mh
		+ (mh > over_mid_h ? w.height_over_mid * (mh - over_mid_h) : 0)
		+ (mh > over_crit_h ? w.height_over_crit * (mh - over_crit_h) : 0)
		+ (spawn_h > spawn_warn_h ? w.spawn_over_warn * (spawn_h - spawn_warn_h) : 0)
		+ w.pending_penalty * rem_garb);
	// 出生区 4 列 (x=3..6) 抗爆发二次方安全护栏：防止高空压顶被对手一记 TSD/Tetris 秒杀
	if (spawn_h > spawn_warn_h) {
		const double sd = double(spawn_h - spawn_warn_h);
		score -= 160.0 * sd * sd;
	}
	// 通用出生区凸包防线（单侧惩罚 + T-Slot/TST 构筑期豁免：保持中低边高，抗住对手爆发秒杀）
	if (spawn_h >= 7 && !ts_info.has_roof && !tst_setup) {
		const int edge_sum = h[0] + h[1] + h[2] + h[7] + h[8] + h[9];
		const int dome_excess = spawn_h * 6 - edge_sum - 10;
		if (dome_excess > 0) score -= double((tier == 2 ? 22 : 12) * dome_excess);
	}

	auto [well, wx] = detail::get_well_raw(work.data, h);
	const int ew = (tier == 0) ? (std::min)(well, 4) : (tier == 1 ? (std::min)(well, 2) : 0);
	const double well_bonus = double(ew * (tier == 0 ? w.well_safe : w.well_cheese) + ((ew > 0 && tier == 0) ? w.well_mask[wx] : 0));
	score += well_bonus;
	score += bump_scale * double((tier == 2 ? w.bump_critical : w.bump) * detail::get_bump(h, wx));
	score += trans_scale * double((tier == 2 ? w.transition_critical : w.transition_safe) * detail::get_transition_raw(work.data, maxh_w));
	// 通用非主井 3+ 格深沟依赖惩罚（仅在非 T-Slot/TST 构筑期生效，防止误伤 T3/STSD/DT 构筑槽位）
	if (!ts_info.has_roof && !tst_setup) {
		int dep_pen = 0;
		for (int x = 0; x < 10; ++x) {
			if (x == wx) continue;
			const int lh = (x > 0) ? h[x - 1] : 20;
			const int rh = (x < 9) ? h[x + 1] : 20;
			const int d = (std::min)(lh, rh) - h[x];
			if (d >= 3) {
				const int ex = (std::min)(d, 6) - 2;
				dep_pen += ex * (ex + 1) / 2;
			}
		}
		if (dep_pen > 0) score -= bump_scale * double((tier == 2 ? 75 : 45) * dep_pen);
	}

	const std::uint64_t* pre_c9 = (pre_hs && work_ptr == &nm) ? &pre_hs->clean9_rows : nullptr;
	const std::uint16_t pre_eh = (pre_hs && work_ptr == &nm) ? pre_hs->empty_hcols : 0x3FFU;
	const auto hm = detail::get_hole_metrics_raw(work.data, h, wx, pre_c9, pre_eh);
	score += cavity_scale * double((tier == 2 ? w.cavities_critical : (tier == 1 ? w.cavities_cheese : w.cavities_safe)) * hm.cavities);
	// 精确 1 格 T-Slot 屋檐宽容（仅安全高度 tier==0 + 真实半成型屋檐 + 整盘仅 1..2 洞时，缓解 2 格厚屋檐被误判为普通空洞）
	if (tier == 0 && ts_info.has_roof && has_partial_ts && hm.cavities >= 1 && hm.cavities <= 2) {
		score += 0.55 * ts_gate * double(-w.cavities_safe);
	}
	score += double((tier == 2 ? w.hole_lines_critical : (tier == 1 ? w.hole_lines_cheese : w.hole_lines_safe)) * hm.hole_lines);
	score += overhang_scale * double((tier == 2 ? w.overhangs_critical : (tier == 1 ? w.overhangs_cheese : w.overhangs_safe)) * hm.overhangs);
	score += double((tier == 2 ? w.blocker_critical : (tier == 1 ? w.blocker_cheese : w.blocker_safe)) * hm.top_blocker);
	score += double((tier == 2 ? w.extra_blocker_critical : (tier == 1 ? w.extra_blocker_cheese : w.extra_blocker_safe)) * hm.extra_blocker);
	score += double((tier == 2 ? w.hmin_critical : (tier == 1 ? w.hmin_cheese : w.hmin_safe)) * hm.hmin);
	score += cover_scale * double((tier == 2 ? w.cover_critical : (tier == 1 ? w.cover_cheese : w.cover_safe)) * hm.cover);
	// 通用洁净 9/10 行（垃圾井/消行井）可及性：惩罚压盖顶层洁净行，奖励保持通道畅通
	if (hm.garb_blk > 0) {
		score -= double((tier == 2 ? 125 : (tier == 1 ? 85 : 50)) * hm.garb_blk);
	}
	else if (tier >= 1 || hm.cavities > 0) {
		const std::uint64_t c9 = pre_c9 ? *pre_c9 : [&]() noexcept {
			std::uint64_t z1 = 0ULL, z2 = 0ULL;
			for (int x = 0; x < 10; ++x) { const std::uint64_t e = ~work.data[x]; z2 |= (z1 & e); z1 |= e; }
			return z1 & ~z2;
		}();
		if (c9) {
			const int top_g = 63 - std::countl_zero(c9);
			if (top_g < maxh_w) {
				for (int x = 0; x < 10; ++x) {
					if (((work.data[x] >> top_g) & 1ULL) == 0ULL) {
						if (h[x] <= top_g) score += (tier == 2 ? 110.0 : (tier == 1 ? 80.0 : 45.0));
						break;
					}
				}
			}
		}
	}
	// clear_dist 防御反打准备度 & 续爆势能（仅在高危压顶期或真实 2+ 连击时计算一次；若上层已算且未做虚拟清行直接复用）
	int cd_leaf = 1;
	if (mh >= 11 || rem_garb >= 3 || ren >= 2) {
		cd_leaf = (pre_cd > 0 && work_ptr == &nm) ? pre_cd : compute_clear_dist_raw(work.data, h, maxh_w, cur_nid, hold_nid);
	}
	if (mh >= 11 || rem_garb >= 3) {
		if (cd_leaf > 1) {
			const int ex = cd_leaf - 1;
			const int base_w = (tier == 2) ? 140 : 75;
			const int quad_w = (tier == 2) ? 45 : 30;
			score -= double(base_w * ex + quad_w * ex * (ex - 1));
		}
		else {
			score += (tier == 2 ? 75.0 : 35.0);
		}
	}

	if (pc_need > 0 && hm.cavities == 0) score += double(w.pc_runway[std::clamp(pc_need, 0, 8)]);
	if (tier < 2 && b2b && hm.cavities < 5) score += double(tier == 1 ? w.b2b_cheese : w.b2b_safe);
	if (ren > 1) {
		const double base_ren = double((ren - 1) * w.ren_step + (ren > 2 ? w.ren_bonus[std::clamp((ren - 2) / 2, 0, 4)] : 0));
		if (cd_leaf == 1) {
			const double live_ext = (ren >= 3) ? (65.0 * double((std::min)(ren, 8)) * (rem_garb > 0 ? 1.25 : 1.0)) : 0.0;
			score += base_ren + live_ext;
		}
		else {
			score += 0.35 * base_ren;
		}
	}

	const int iscore = static_cast<int>(std::llround(score));
	if (use_tt) detail::tls_tt.store(key, iscore);
	return double(iscore);
}

inline double evaluate_board(const Board& cb, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}, bool* out_special = nullptr) noexcept {
	return evaluate_board_map(cb.to_map(), eff_mh, b2b, ren, rem_garb, hold_p, cur_p, next_q, bag_mask, w, out_special);
}

}  // namespace pw
