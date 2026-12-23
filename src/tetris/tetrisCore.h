// ============================================================================
//  Tetris:Core —— 位并行搜索 / 路径规划 / 强力评估 / 缓存加速 PW-HBTS / 调度器
// ============================================================================
export module Tetris:Core;

export import std;
import traits;
import :Base;
import :NNUE;
import utils.concurrency;
import utils.property;
import utils.console;
import utils.aver;

// ============================================================================
//  Search —— 位并行落点枚举 + 精确最短路径搜索（支持 SoftDrop 与 T-Spin）
// ============================================================================
export struct Search {
	static std::vector<TetrisNode> search(const TetrisNode& first, const TetrisMap& map) {
		TetrisNode buf[128];
		const int n = movegen::enumerate(map, first, buf, 128);
		return std::vector<TetrisNode>(buf, buf + n);
	}

	static std::vector<Oper> make_path(const TetrisNode& startNode, const TetrisNode& landPoint,
		const TetrisMap& map, bool NoSoftToBottom = false) {
		struct MoveNode { int parent; TetrisNode node; Oper oper; int cost; };
		constexpr int kYBias = 2, kXBias = 2, kVisH = 44;
		std::array<std::uint8_t, 4 * 12 * kVisH> vis{};
		auto slot = [&](int r, int x, int y) -> std::uint8_t& {
			return vis[(static_cast<std::size_t>(r) * 12 + (x + kXBias)) * kVisH + (y + kYBias)];
		};
		const bool need_rot = (landPoint.type == Piece::T)
			&& (landPoint.typeTSpin != TSpinType::None || (landPoint.lastRotate && landPoint.spin));

		std::vector<MoveNode> q;
		q.reserve(512);
		q.push_back({ -1, startNode, Oper::None, 0 });
		if (startNode.x + kXBias >= 0 && startNode.x + kXBias < 12
			&& startNode.y + kYBias >= 0 && startNode.y + kYBias < kVisH)
			slot(startNode.rs, startNode.x, startNode.y) |= 1U;

		int best_idx = -1, best_cost = (std::numeric_limits<int>::max)();
		for (std::size_t i = 0; i < q.size(); ++i) {
			const MoveNode cur = q[i];
			if (cur.cost >= best_cost) continue;
			auto try_push = [&](const std::optional<TetrisNode>& nxt, Oper op, bool is_rot, int step_cost) {
				if (!nxt) return;
				const int nx = nxt->x, ny = nxt->y, nr = nxt->rs;
				if (nx + kXBias < 0 || nx + kXBias >= 12 || ny + kYBias < 0 || ny + kYBias >= kVisH) return;
				const int nc = cur.cost + step_cost;
				if (*nxt == landPoint && (!need_rot || is_rot)) {
					if (nc < best_cost) {
						best_cost = nc;
						best_idx = static_cast<int>(q.size());
						q.push_back({ static_cast<int>(i), *nxt, op, nc });
					}
					return;
				}
				const std::uint8_t bit = (need_rot && is_rot) ? 2U : 1U;
				auto& v = slot(nr, nx, ny);
				if ((v & bit) == 0U) {
					v |= bit;
					q.push_back({ static_cast<int>(i), *nxt, op, nc });
				}
			};
			try_push(TetrisNode::shift(cur.node, map, -1, 0), Oper::Left, false, 1);
			try_push(TetrisNode::shift(cur.node, map, 1, 0), Oper::Right, false, 1);
			try_push(TetrisNode::rotate<true>(cur.node, map), Oper::Cw, true, 1);
			try_push(TetrisNode::rotate<false>(cur.node, map), Oper::Ccw, true, 1);
			const int d = cur.node.getDrop(map);
			if (d > 0) {
				if (d > 1) {
					TetrisNode bot = cur.node;
					bot.y -= d;
					try_push(bot, Oper::DropToBottom, false, 2);
				}
				try_push(TetrisNode::shift(cur.node, map, 0, -1), Oper::SoftDrop, false, 3);
			}
		}

		if (best_idx < 0) return {};
		std::vector<Oper> rev;
		for (int cur = best_idx; cur > 0; cur = q[cur].parent) {
			const auto& mn = q[cur];
			if (mn.oper == Oper::DropToBottom && NoSoftToBottom) {
				const int sd = q[mn.parent].node.y - mn.node.y;
				for (int k = 0; k < sd; ++k) rev.push_back(Oper::SoftDrop);
			}
			else if (mn.oper != Oper::None) {
				rev.push_back(mn.oper);
			}
		}
		std::reverse(rev.begin(), rev.end());
		while (!rev.empty() && !need_rot && (rev.back() == Oper::SoftDrop || rev.back() == Oper::DropToBottom))
			rev.pop_back();
		rev.push_back(Oper::HardDrop);
		return rev;
	}
};

// ============================================================================
//  pw —— 极速 PW-HBTS 核心组件（统一使用 TetrisMap，零转置零堆分配）
// ============================================================================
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

struct FastRNG {
	std::uint64_t s0 = 1, s1 = 2;
	bool has_spare = false;
	double spare = 0.0;

	explicit FastRNG(std::uint64_t seed = 42) noexcept { reseed(seed); }
	static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept { return TetrisMap::splitmix64(x); }
	void reseed(std::uint64_t seed) noexcept {
		s0 = splitmix64(seed);
		s1 = splitmix64(seed + 0x9E3779B97F4A7C15ULL);
		if ((s0 | s1) == 0) s0 = 1;
		has_spare = false;
	}
	std::uint64_t operator()() noexcept {
		const std::uint64_t r = s0 + s1, x = s1 ^ s0;
		s0 = std::rotl(s0, 24) ^ x ^ (x << 16);
		s1 = std::rotl(x, 37);
		return r;
	}
	double u01() noexcept {
		return std::clamp(((*this)() >> 11) * (1.0 / 9007199254740992.0), 1e-12, 1.0 - 1e-12);
	}
	double normal() noexcept {
		if (has_spare) { has_spare = false; return spare; }
		double u = 0, v = 0, s = 0;
		do { u = 2.0 * u01() - 1.0; v = 2.0 * u01() - 1.0; s = u * u + v * v; } while (s >= 1.0 || s <= 1e-15);
		const double m = std::sqrt(-2.0 * std::log(s) / s);
		spare = v * m; has_spare = true;
		return u * m;
	}
	double gamma(double a, double scale) noexcept {
		a = (std::max)(a, 1e-6);
		if (a < 1.0) return gamma(a + 1.0, scale) * std::pow(u01(), 1.0 / a);
		const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
		for (;;) {
			const double z = normal();
			double v = 1.0 + c * z;
			if (v <= 0.0) continue;
			v = v * v * v;
			const double u = u01(), z2 = z * z;
			if (u < 1.0 - 0.0331 * z2 * z2 || std::log(u) < 0.5 * z2 + d * (1.0 - v + std::log(v)))
				return d * v * scale;
		}
	}
};

struct CredibleInterval { double mean, std_dev, lower_95, upper_95; };

template <bool Cont = true>
struct Belief {
	double mu0 = 0.0, n0 = 0.0, var0 = 1.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;

	void init_root() noexcept { mu0 = Cont ? 0.0 : 0.5; n0 = Cont ? 0.0 : 2.0; var0 = Cont ? 0.25 : 1.0; obs_n = obs_sum = obs_m2 = 0.0; }
	void init_child(double m, double s, double pv) noexcept {
		mu0 = Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4);
		n0 = (std::max)(1.0, s); var0 = (std::max)(1e-6, pv); obs_n = obs_sum = obs_m2 = 0.0;
	}
	void update(double r) noexcept {
		obs_n += 1.0;
		if constexpr (Cont) { const double d = r - obs_sum; obs_sum += d / obs_n; obs_m2 += d * (r - obs_sum); }
		else obs_sum += r;
	}
	void shift_mean(double delta) noexcept {
		if constexpr (Cont) {
			mu0 += delta;
			if (obs_n > 0.0) obs_sum += delta;
		}
	}
	void damp_obs(double max_obs) noexcept {
		if constexpr (Cont) {
			if (obs_n > max_obs && max_obs > 0.0) {
				obs_m2 *= (max_obs / obs_n);
				obs_n = max_obs;
			}
		}
	}
	void merge_obs(const Belief& o) noexcept {
		if (o.obs_n <= 0.0) return;
		if constexpr (Cont) {
			if (obs_n <= 0.0) { obs_n = o.obs_n; obs_sum = o.obs_sum; obs_m2 = o.obs_m2; return; }
			const double n12 = obs_n + o.obs_n, d = o.obs_sum - obs_sum;
			obs_sum = (obs_n * obs_sum + o.obs_n * o.obs_sum) / n12;
			obs_m2 += o.obs_m2 + d * d * (obs_n * o.obs_n / n12);
			obs_n = n12;
		}
		else { obs_n += o.obs_n; obs_sum += o.obs_sum; }
	}
	[[nodiscard]] double mean() const noexcept {
		const double dn = n0 + obs_n;
		if (dn <= 0.0) return mu0;
		return Cont ? (n0 * mu0 + obs_n * obs_sum) / dn : (n0 * mu0 + obs_sum) / dn;
	}
	[[nodiscard]] double var_scale() const noexcept {
		const double a = 2.0 + 0.5 * (n0 + obs_n);
		const double gap = (obs_n > 0.0 && n0 > 0.0) ? (n0 * obs_n * (obs_sum - mu0) * (obs_sum - mu0)) / (2.0 * (n0 + obs_n)) : 0.0;
		return (var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + gap) / (std::max)(1.0, a - 1.0);
	}
	[[nodiscard]] double sample(FastRNG& rng, double tau) const noexcept {
		const double eff = (std::max)(1.0, n0 + obs_n), vs = var_scale();
		if (obs_n >= 4.0) return mean() + std::sqrt(vs / (eff * tau)) * rng.normal();
		const double a = 2.0 + 0.5 * (n0 + obs_n), b = vs * (std::max)(1.0, a - 1.0);
		const double prec = (std::max)(rng.gamma(a, 1.0 / (std::max)(b, 1e-9)), 1e-9);
		return mean() + std::sqrt(1.0 / (prec * eff * tau)) * rng.normal();
	}
	[[nodiscard]] CredibleInterval ci95() const noexcept {
		const double m = mean(), eff = (std::max)(1.0, n0 + obs_n), df = 4.0 + n0 + obs_n;
		const double sd = std::sqrt(var_scale() / eff), tc = 1.96 + 2.37 / (std::max)(1.0, df - 1.5);
		return { m, sd, m - tc * sd, m + tc * sd };
	}
};

struct Schedule {
	double omega = 1.0, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
	double n0_min = 1.0, n0_max = 8.0, child_n0_cap = 5.0, pw_coef = 2.4, pw_pow = 0.5;
	double anytime_eps_coef = 0.03;

	double tau(double p) const noexcept { return (std::min)(tau_max, std::pow(1.0 - p, -omega)); }
	double kappa(double p, std::size_t n) const noexcept {
		return (std::min)(kappa_max, kappa0 * (std::min)(std::pow(1.0 - p, -eta), std::sqrt(n + 1.0)));
	}
	double n0_meta(double p) const noexcept { return n0_min + (n0_max - n0_min) * p; }
	double n0_child(double p, std::size_t pn) const noexcept {
		return (std::min)(n0_min + (child_n0_cap - n0_min) * p, (std::max)(1.0, 0.25 * pn));
	}
	std::size_t pw_limit(std::size_t n) const noexcept {
		return (std::max)(std::size_t{ 1 }, static_cast<std::size_t>(std::ceil(pw_coef * std::pow(n + 1.0, pw_pow))));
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

	// 强激励 TST 与复合 T-Slot（STSD / Imperial Cross / DT / BT / C-Spin），平衡无洞干净度与爆发力
	int tslot_safe[4] = { 110, 240, 540, 1100 };
	int tslot_cheese[4] = { 40, 250, 540, 1080 };
	int compound_tslot_bonus = 880; // 每层复合 T-Slot 链（STSD / Imperial Cross / DT / BT / C-Spin）强激励
	int compound_bridge_bonus = 360; // 1 层成型 T-Slot 下方已露出第 2 层屋檐的过渡桥梁奖励
	int tst_setup_bonus = 240;
	int t_valley_safe = 36, t_valley_cheese = 22;
	int height_safe = -24, height_cheese = -52, height_critical = -70;
	// 危急期单行侧边高度边际 = -(70+130+160) = -360，严格低于空洞(-680)+洞行(-180)+压块(-240)，确保宁可侧边整齐堆高 1 行也绝不造洞！
	int height_over_mid = -130, height_over_crit = -160, spawn_over_warn = -190, pending_penalty = -185;
	int well_safe = 52, well_cheese = 24;
	int well_mask[10] = { 28, 10, 10, 48, 42, 22, 48, 10, 10, 28 };
	int bump = -15, bump_critical = -34, transition_safe = -12, transition_critical = -28;
	int cavities_safe = -390, cavities_cheese = -450, cavities_critical = -680;
	int hole_lines_safe = -45, hole_lines_cheese = -85, hole_lines_critical = -180;
	int overhangs_safe = -32, overhangs_cheese = -50, overhangs_critical = -190;
	int blocker_safe = -68, blocker_cheese = -120, blocker_critical = -240;
	int hmin_safe = -22, hmin_cheese = -44, hmin_critical = -76;
	int cover_safe = -24, cover_cheese = -38, cover_critical = -85;
	int pc_runway[9] = { 0, 3600, 2200, 1450, 950, 620, 400, 250, 150 };
	int b2b_safe = 320, b2b_cheese = 240;
	int ren_step = 70;
	int ren_bonus[5] = { 170, 340, 540, 760, 1020 };
	int action_base = 0, pc_bonus = 4500, burst10_bonus = 1100;
	int ts_action_safe[3] = { 220, 1380, 3600 };
	int ts_action_cheese[3] = { 440, 1420, 3500 };
	int mini_critical = 140, mini_cheese = 40, mini_safe2 = -40, mini_safe1 = -160;
	int tetris_bonus = 680, clear_critical = 260, clear_cheese = 35;
	int safe_clear[3] = { -240, -165, -80 };
	int dirty_clear[3] = { -55, -25, 0 }; // 当盘面已存在 >=3 空洞时放开非 B2B 清理，防止洞数堆积超门禁
	int pending_cancel = 150, canceled_bonus = 240;
	int combo_safe = 200, combo_cheese = 160, combo_tetris = 260;
	int b2b_hit_safe = 540, b2b_hit_cheese = 420;
	int b2b_break_safe = -580, b2b_break_cheese = -200;
	int t_penalty_safe = -520, t_penalty_cheese = -240;
	int i_penalty = -160, hold_penalty = -6, sent_weight = 85;
	int soft_drop_base = -12, soft_drop_step = -2, soft_drop_cap = -38;
	int low_burn_bonus = 45;
	// 神经门控超参（Sigmoid/SwiGLU 软开关：低危期构筑真实屋檐/复合 T-Slot 时平滑缓解局部地形与槽腔惩罚）
	double gate_overhang_relief = 0.80;
	double gate_bump_relief = 0.60;
	double gate_trans_relief = 0.50;
	double gate_cover_relief = 0.55;
	double gate_cavity_relief = 0.15;
};

namespace detail {
inline int tier_of(int mh, int pend, const Weights& w) noexcept {
	return mh >= w.critical_height ? 2 : ((mh >= w.cheese_height || pend >= w.cheese_pending) ? 1 : 0);
}

inline bool fits_t(const Board& b, int rot, int x, int y) noexcept {
	for (const auto& c : TetrisNode::rotateDatas[static_cast<int>(Piece::T)][rot].points)
		if (!b.is_air_or_empty(x + c.x, y + c.y)) return false;
	return true;
}

inline std::pair<int, int> get_well(const Board& cb, const int h[10]) noexcept {
	int wx = 0;
	for (int i = 1; i < 10; ++i) if (h[i] < h[wx]) wx = i;
	std::uint64_t m = ~0ULL;
	for (int i = 0; i < 10; ++i) if (i != wx) m &= cb.cols[i];
	return { std::countr_one(m >> h[wx]), wx };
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

inline int get_transition(const Board& cb, int mh) noexcept {
	if (mh <= 0) return 0;
	const std::uint64_t wm = (1ULL << mh) - 1ULL;
	int res = std::popcount((~cb.cols[0]) & wm) + std::popcount((~cb.cols[9]) & wm);
	for (int i = 0; i < 9; ++i) res += std::popcount(cb.cols[i] ^ cb.cols[i + 1]);
	return res;
}

struct HoleMetrics { int cavities, overhangs, top_blocker, hmin, cover, hole_lines; };

inline HoleMetrics get_hole_metrics(const Board& cb, const int h[10], int wx) noexcept {
	int cavities = 0, overhangs = 0, cov = 0, top_cav_y = -1, top_blocker = 0;
	std::uint64_t cav_rows = 0ULL;
	for (int x = 0; x < 10; ++x) {
		if (h[x] <= 1) continue;
		for (std::uint64_t ho = (~cb.cols[x]) & ((1ULL << h[x]) - 1ULL); ho; ho &= ho - 1ULL) {
			const int y = std::countr_zero(ho);
			const bool ol = (x > 0 && h[x - 1] <= y) || (x > 1 && h[x - 1] <= y - 1 && h[x - 2] <= y);
			const bool or_ = (x < 9 && h[x + 1] <= y) || (x < 8 && h[x + 1] <= y - 1 && h[x + 2] <= y);
			if (ol || or_) ++overhangs;
			else {
				++cavities;
				cav_rows |= (1ULL << y);
				const int blk = h[x] - 1 - y;
				if (y > top_cav_y) { top_cav_y = y; top_blocker = blk; }
				else if (y == top_cav_y && blk < top_blocker) top_blocker = blk;
			}
			cov += (std::min)(h[x] - 1 - y, 5);
		}
	}
	return { cavities, overhangs, top_blocker, h[wx], cov, std::popcount(cav_rows) };
}

inline bool pc_next(const Board& cb, int np) noexcept {
	if (static_cast<unsigned>(np) >= 7U) return false;
	const int c = cb.count();
	if (c != 6 && c != 16 && c != 26 && c != 36) return false;
	if (np == 0) {
		if (c == 36) { for (int i = 0; i < 10; ++i) if (!cb.cols[i]) return true; }
		else if (c == 6) { for (int i = 0; i < 7; ++i) if (!cb.cols[i] && !cb.cols[i + 1] && !cb.cols[i + 2] && !cb.cols[i + 3]) return true; }
	}
	else if (np == 1 && c == 16) { for (int i = 0; i < 9; ++i) if (!cb.cols[i] && !cb.cols[i + 1]) return true; }
	else if (np == 2 && c == 16) { for (int i = 0; i < 8; ++i) if (cb.cols[i] == 1 && !cb.cols[i + 1] && cb.cols[i + 2] == 1) return true; }
	else if (np == 3 && c == 16) { for (int i = 0; i < 8; ++i) if (cb.cols[i] == 2 && !cb.cols[i + 1] && cb.cols[i + 2] == 1) return true; }
	else if (np == 4 && c == 16) { for (int i = 0; i < 8; ++i) if (cb.cols[i] == 1 && !cb.cols[i + 1] && cb.cols[i + 2] == 2) return true; }
	else if (np == 6) {
		if (c == 26) { for (int i = 0; i < 9; ++i) if (cb.cols[i] == 3 && !cb.cols[i + 1]) return true; }
		else if (c == 16) { for (int i = 0; i < 8; ++i) if ((!cb.cols[i] && cb.cols[i + 1] == 1 && cb.cols[i + 2] == 1) || (cb.cols[i] == 2 && cb.cols[i + 1] == 2 && !cb.cols[i + 2])) return true; }
	}
	else if (np == 5) {
		if (c == 26) { for (int i = 0; i < 9; ++i) if (!cb.cols[i] && cb.cols[i + 1] == 3) return true; }
		else if (c == 16) { for (int i = 0; i < 8; ++i) if ((cb.cols[i] == 1 && cb.cols[i + 1] == 1 && !cb.cols[i + 2]) || (!cb.cols[i] && cb.cols[i + 1] == 2 && cb.cols[i + 2] == 2)) return true; }
	}
	return false;
}

inline int compute_pc_need(const Board& cb, const int h[10], int rg, int cp, const std::array<int, 5>& nq, int hp) noexcept {
	if (rg > 0) return 0;
	const int cnt = cb.count();
	if (!cnt || cnt > 36 || (cnt & 1)) return 0;
	if (pc_next(cb, cp) || pc_next(cb, hp) || pc_next(cb, nq[0])) return 1;
	int ht = *std::max_element(h, h + 10);
	if (ht > 4) return 0;
	if ((ht * 10 - cnt) & 3) ++ht;
	int ph = 0;
	while (ht <= 4) {
		const std::uint64_t m = (1ULL << ht) - 1ULL;
		int e = 0; bool ok = true;
		for (int i = 0; i < 10 && ok; ++i) {
			if (cb.cols[i] == m && (e & 3)) ok = false;
			e += ht - std::popcount(cb.cols[i]);
			if (cb.cols[i] != m && !(cb.cols[i] == 0 && ht == 4)) {
				const std::uint64_t ho = (~cb.cols[i]) & m, l = i ? cb.cols[i - 1] : m, r = i < 9 ? cb.cols[i + 1] : m;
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
	for (int i = 0; i < 10; ++i) par += (i & 1) ? std::popcount(cb.cols[i]) : -std::popcount(cb.cols[i]);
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

// 1) TSD 精确屋檐检测（要求真实 3 角 + 明确左/右悬檐 + 天空通路 + 物理合法占位）
inline std::optional<TetrisNode> tslot_tsd(const TetrisMap& map) noexcept {
	for (int x = 0; x < map.width - 2; ++x) {
		const int h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h2 >= 0 && h1 <= h2 - 1 && map(x, h2) && !map(x, h2 + 1) && map(x, h2 + 2)) {
			const TetrisNode t(Piece::T, x, h2, 2);
			if (t.check(map)) return t;
		}
	}
	for (int x = 0; x < map.width - 2; ++x) {
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1;
		if (h0 >= 0 && h1 <= h0 - 1 && map(x + 2, h0) && !map(x + 2, h0 + 1) && map(x + 2, h0 + 2)) {
			const TetrisNode t(Piece::T, x, h0, 2);
			if (t.check(map)) return t;
		}
	}
	return std::nullopt;
}

// 2) TST / STSD / Imperial Cross 竖井入口与屋檐检测（精确复现 main 分支几何条件）
inline std::optional<TetrisNode> tslot_tst(const TetrisMap& map) noexcept {
	for (int x = 0; x < map.width - 2; ++x) {
		const int h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
		if (h1 >= 2 && h0 <= h1 && h1 < h2) {
			if (map(x - 1, h1 + 1) == map(x - 1, h1 + 2)
				&& !map(x + 1, h1 - 1)
				&& !map(x + 2, h1) && !map(x + 2, h1 - 1) && !map(x + 2, h1 - 2)
				&& !map(x + 2, h1 + 1) && map(x + 2, h1 + 2)) {
				const TetrisNode t(Piece::T, x + 1, h1 - 2, 3);
				if (t.check(map)) return t;
			}
		}
		else if (h1 >= 2 && h2 <= h1 && h1 < h0) {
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

// 迭代虚拟放置检测：命中 TSD/TST/Cave/Imperial Cross 后在 work 上虚拟落 T 消行，
// 持续检测自然暴露出的下一层 T-Slot（精确识别 DT/BT/C-Spin/STSD/Imperial Cross 等复合结构）
inline TSlotInfo scan_tslots_impl(const TetrisMap& src, TetrisMap& work, int max_iter = 3) noexcept {
	work = src;
	TSlotInfo info{};
	for (int iter = 0; iter < max_iter; ++iter) {
		std::optional<TetrisNode> piece;
		if (auto tsd = tslot_tsd(work)) {
			piece = tsd;
		}
		else if (auto tst = tslot_tst(work)) {
			// 同时评估 cave_tslot / Imperial Cross (rs^=2) / 原生 TST，择优取最大合法消行数（避免 cave 1 行遮蔽 Imperial Cross 2 行！）
			auto eval_cand = [&](const TetrisNode& cand) -> int {
				if (!cand.check(work)) return -1;
				TetrisMap tmp = work;
				return static_cast<int>(cand.attach(tmp));
			};
			int best_cl = -1;
			if (auto cave = cave_tslot(work, *tst)) {
				const int ccl = eval_cand(*cave);
				if (ccl > best_cl) { best_cl = ccl; piece = cave; }
			}
			const int corners = work(tst->x, tst->y) + work(tst->x, tst->y + 2)
				+ work(tst->x + 2, tst->y) + work(tst->x + 2, tst->y + 2);
			if (corners >= 3 && !tst->check(work, tst->x, tst->y - 1)) {
				TetrisNode imperial = *tst;
				imperial.rs ^= 2;
				if (imperial.check(work) && imperial.getDrop(work) == 0) {
					const int icl = eval_cand(imperial);
					if (icl > best_cl) { best_cl = icl; piece = imperial; }
				}
				const int tcl = eval_cand(*tst);
				if (tcl > best_cl) { best_cl = tcl; piece = tst; }
			}
		}
		if (!piece || !piece->check(work)) break;

		TetrisMap next_map = work;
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

// 半成型 TST 塔形识别：3 行深竖槽 + 单侧凸耳已就位（含单侧悬檐半成型 TST 塔，强力诱导主动搭 TST）
inline bool has_tst_setup(const Board& cb, const int h[10], int max_base = 9) noexcept {
	for (int x = 1; x <= 8; ++x) {
		const int base = h[x];
		if (base > max_base) continue;
		if (cb.is_occupied(x, base) || cb.is_occupied(x, base + 1) || cb.is_occupied(x, base + 2)) continue;
		// 左侧凸耳悬檐（x-1 处 y=base+1 空、y=base+2 实心，右侧墙壁 >= base+2）
		if (x >= 2 && h[x - 1] >= base + 3 && h[x + 1] >= base + 2
			&& !cb.is_occupied(x - 1, base + 1) && cb.is_occupied(x - 1, base + 2))
			return true;
		// 右侧凸耳悬檐（x+1 处 y=base+1 空、y=base+2 实心，左侧墙壁 >= base+2）
		if (x <= 7 && h[x + 1] >= base + 3 && h[x - 1] >= base + 2
			&& !cb.is_occupied(x + 1, base + 1) && cb.is_occupied(x + 1, base + 2))
			return true;
	}
	return false;
}

struct EvalTT {
	static constexpr std::size_t kSize = 16384, kMask = kSize - 1;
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

inline thread_local EvalTT tls_tt{};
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
//  双轨分离评分 + 跨深度公平化（参考 main 分支 acc_eval / transient_eval 严格解耦）
//    1) acc        : 路径累计动作分（仅记录消行/TSpin/Tetris/PC/Combo/B2B/攻击/消垃圾/浪费T&I）
//    2) leaf_board : 最终叶节点纯地形分（仅在叶节点评估一次，绝不累加中间盘面！）
//    3) 跨深度公平化: V_fair(d) = (acc_d + (Phi(leaf) - Phi(root)) + H0 * mu_ref) / (d + H0)
//       - 根盘面零点无关：Phi(leaf) - Phi(root) 抵消所有中间盘面与绝对基线偏移
//       - 稳态深度完全不变：acc_d = d * mu_ref 且 Phi(leaf) == Phi(root) 时，d=1/3/5 严格相等
//       - 消除 d=1 囤槽/单步爆击虚高欺骗，同时避免 d=5 路径简单累加虚高
// ============================================================================
export struct DualEval {
	double acc = 0.0;        // 类型 1：路径累计动作分（/100 尺度）
	double leaf_board = 0.0; // 类型 2：最终叶节点纯地形分（/100 尺度）
};

export inline constexpr double kDepthFairHorizon = 3.0;

export [[nodiscard]] inline double fair_node_score(
	double acc, double leaf_board, double root_board, int depth,
	double prior_rate = 0.0, double horizon_smooth = kDepthFairHorizon) noexcept {
	const double d = static_cast<double>((std::max)(1, depth));
	const double h0 = (std::max)(0.0, horizon_smooth);
	return (acc + (leaf_board - root_board) + h0 * prior_rate) / (d + h0);
}

inline double evaluate_action(const TetrisNode& land, bool use_hold, int clear,
	bool pre_b2b, bool post_b2b, bool b2b_hit, int nren, bool pc,
	int canceled, int sent, int pre_pend, int mh, const Weights& w = {}, int burned_cells = 4, int post_holes = 0) noexcept {
	const int spin = (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	const int tier = detail::tier_of(mh, pre_pend, w);
	const bool clean_board = (post_holes <= 2);
	int acc = w.action_base;
	if (pc) acc += w.pc_bonus;
	else if (clear > 0) {
		if (spin == 2) acc += (tier >= 1 ? w.ts_action_cheese : w.ts_action_safe)[(std::min)(2, clear - 1)];
		else if (spin == 1) acc += tier == 2 ? clear * w.mini_critical : (tier == 1 ? clear * w.mini_cheese : (clear >= 2 ? w.mini_safe2 : w.mini_safe1));
		else if (clear >= 4) acc += (tier == 2 ? (w.tetris_bonus + 2 * w.clear_critical) : w.tetris_bonus);
		else if (tier == 2) acc += clear * w.clear_critical;
		else if (tier == 1) acc += clear * w.clear_cheese;
		else acc += (clean_board ? w.safe_clear[clear - 1] : w.dirty_clear[clear - 1]);
		if (pre_pend > 0) acc += w.pending_cancel + canceled * w.canceled_bonus;
		if (nren > 1) {
			static constexpr int kCG[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
			acc += (tier >= 1 ? w.combo_cheese : w.combo_safe) * kCG[(std::min)(11, nren)];
			if (clear == 4 || spin == 2) acc += w.combo_tetris;
		}
		if (burned_cells > 0 && burned_cells < 4 && (tier >= 1 || nren > 1 || spin == 2))
			acc += (4 - burned_cells) * (tier == 2 ? (w.low_burn_bonus * 2) : w.low_burn_bonus);
	}
	if (sent + canceled >= 10) acc += w.burst10_bonus; // 单发爆发 >= 10 行强激励（助推 Burst>=10 门禁）
	if (clear > 0 && b2b_hit) acc += (tier >= 1 ? w.b2b_hit_cheese : w.b2b_hit_safe);
	if (tier < 2 && clear > 0 && pre_b2b && !post_b2b && !pc) {
		if (tier == 0) acc += clean_board ? w.b2b_break_safe : (w.b2b_break_safe / 3);
		else acc += clean_board ? w.b2b_break_cheese : 0;
	}
	// 严格 waste-T 惩罚：安全期未打出 TSD(2) 或 TST(3) 即视作浪费 T 块！
	if (!pc && tier == 0) {
		if (land.type == Piece::T && !(spin == 2 && clear >= 2)) acc += w.t_penalty_safe;
		if (land.type == Piece::I && clear < 4) acc += w.i_penalty;
	}
	else if (!pc && tier == 1 && land.type == Piece::T && !(spin == 2 && clear >= 2)) acc += w.t_penalty_cheese;
	if (!pc && use_hold) acc += w.hold_penalty;
	// 软降惩罚（精准对齐 main::soft_drop）：仅对能够完成 T-Spin 消行的 T 块、PC 及危急期豁免
	const bool is_tspin_clear = (land.type == Piece::T && spin > 0 && clear > 0);
	if (!pc && tier < 2 && land.step > 0 && !is_tspin_clear) {
		const int raw_sd = (std::max)(w.soft_drop_cap, w.soft_drop_base + land.step * w.soft_drop_step);
		acc += (tier == 1) ? (raw_sd / 2) : raw_sd;
	}
	return double(acc + sent * w.sent_weight);
}

inline double evaluate_board(const Board& cb, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}, bool* out_special = nullptr) noexcept {
	const int cur_id = piece_id(cur_p), hold_id = piece_id(hold_p);
	std::array<int, 5> next_ids{};
	for (int i = 0; i < 5; ++i) next_ids[i] = piece_id(next_q[i]);
	const bool has_t_next = (cur_p == Piece::T) || (std::find(next_q.begin(), next_q.end(), Piece::T) != next_q.end());
	const int tier = detail::tier_of(eff_mh, rem_garb, w);
	const int crit_h = w.critical_height;
	const int over_mid_h = (std::max)(2, crit_h - 5);
	const int over_crit_h = (std::max)(3, crit_h - 1);
	const int spawn_warn_h = (std::max)(3, crit_h - 3);
	const int safe_cap_h = (std::max)(4, crit_h - 4);
	const int danger_start_h = (std::max)(3, crit_h - 7);

	const int t_supply = (hold_p == Piece::T ? 1 : 0) + ((has_t_next || ((bag_mask & (1u << piece_id(Piece::T))) != 0u)) ? 1 : 0);
	const int ts_iters = (tier == 2) ? 0 : (tier == 1 ? 2 : 3);
	const int pc_need = (tier == 0) ? detail::compute_pc_need(cb, cb.heights.data(), rem_garb, cur_id, next_ids, hold_id) : 0;

	const std::uint64_t ctx = (std::uint64_t(b2b) << 0) | (std::uint64_t((std::min)(15, ren)) << 1)
		| (std::uint64_t((std::min)(31, rem_garb)) << 5) | (std::uint64_t(t_supply) << 10)
		| (std::uint64_t(pc_need) << 13) | (std::uint64_t((std::min)(31, eff_mh)) << 17)
		| (std::uint64_t(tier) << 22) | (std::uint64_t((std::min)(31, crit_h)) << 24);
	const std::uint64_t key = cb.hash64(ctx);
	int cached = 0;
	if (detail::tls_tt.probe(key, cached)) {
		if (out_special) *out_special = (pc_need > 0);
		return cached;
	}

	double score = 0.0;
	TetrisMap work_map = cb.to_map();
	TSlotInfo ts_info{};
	if (ts_iters > 0) {
		ts_info = detail::scan_tslots_impl(work_map, work_map, ts_iters);
		const int* tab = (tier == 1) ? w.tslot_cheese : w.tslot_safe;
		score += double(ts_info.t2_slots * tab[2] + ts_info.t3_slots * tab[3]);
		if (ts_info.partial_roof > 0) score += double(tab[std::clamp(ts_info.partial_lines, 0, 1)]);
		// SwiGLU 自门控复合 T-Slot 奖励：高度相对动态危急线越安全，复合结构（STSD/Imperial Cross/DT/BT/C-Spin）激励越强
		const double safe_gate = detail::sigmoid(0.60 * double(safe_cap_h - eff_mh));
		if (ts_info.compound > 0) {
			const double swiglu = detail::silu(double(ts_info.compound)) * safe_gate;
			score += double(w.compound_tslot_bonus) * swiglu;
		}
		else if (ts_info.count >= 1 && ts_info.partial_roof > 0) {
			score += double(w.compound_bridge_bonus) * safe_gate;
		}
		if (t_supply > 0 && ts_info.count > 0) score += 55.0 * double((std::min)(t_supply, ts_info.count));
	}

	const Board work = Board::from(work_map);
	const int* h = work.heights.data();
	const bool tst_setup = (tier == 0 && ts_info.count == 0 && detail::has_tst_setup(work, h, danger_start_h));
	if (out_special) *out_special = (ts_info.has_roof || ts_info.compound > 0 || tst_setup || pc_need > 0);

	if (tier < 2 && !ts_info.has_roof) {
		int tv = 0;
		for (int x = 1; x <= 8; ++x)
			if (h[x - 1] >= h[x] + 1 && h[x + 1] >= h[x] + 1 && (std::min)(h[x - 1], h[x + 1]) - h[x] == 1 && !work.is_occupied(x, h[x])) ++tv;
		score += double((tier == 0 ? w.t_valley_safe : w.t_valley_cheese) * (std::min)(tv, 2));
		if (tst_setup) score += double(w.tst_setup_bonus);
	}

	const int maxh_w = *std::max_element(h, h + 10);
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

	const double overhang_scale = 1.0 - w.gate_overhang_relief * ts_gate;
	const double bump_scale = 1.0 - w.gate_bump_relief * ts_gate;
	const double trans_scale = 1.0 - w.gate_trans_relief * ts_gate;
	const double cover_scale = 1.0 - w.gate_cover_relief * ts_gate;
	const double cavity_scale = (mh <= danger_start_h && (ts_info.partial_roof > 0 || ts_info.compound > 0))
		? (1.0 - w.gate_cavity_relief * ts_gate)
		: 1.0;

	int spawn_h = 0;
	for (int x = 3; x <= 6; ++x) if (h[x] > spawn_h) spawn_h = h[x];

	score += double((tier == 2 ? w.height_critical : (tier == 1 ? w.height_cheese : w.height_safe)) * mh
		+ (mh > over_mid_h ? w.height_over_mid * (mh - over_mid_h) : 0)
		+ (mh > over_crit_h ? w.height_over_crit * (mh - over_crit_h) : 0)
		+ (spawn_h > spawn_warn_h ? w.spawn_over_warn * (spawn_h - spawn_warn_h) : 0)
		+ w.pending_penalty * rem_garb);

	auto [well, wx] = detail::get_well(work, h);
	const int ew = (tier == 0) ? (std::min)(well, 4) : (tier == 1 ? (std::min)(well, 2) : 0);
	score += double(ew * (tier == 0 ? w.well_safe : w.well_cheese) + ((ew > 0 && tier == 0) ? w.well_mask[wx] : 0));
	score += bump_scale * double((tier == 2 ? w.bump_critical : w.bump) * detail::get_bump(h, wx));
	score += trans_scale * double((tier == 2 ? w.transition_critical : w.transition_safe) * detail::get_transition(work, maxh_w));

	const auto hm = detail::get_hole_metrics(work, h, wx);
	score += cavity_scale * double((tier == 2 ? w.cavities_critical : (tier == 1 ? w.cavities_cheese : w.cavities_safe)) * hm.cavities);
	score += double((tier == 2 ? w.hole_lines_critical : (tier == 1 ? w.hole_lines_cheese : w.hole_lines_safe)) * hm.hole_lines);
	score += overhang_scale * double((tier == 2 ? w.overhangs_critical : (tier == 1 ? w.overhangs_cheese : w.overhangs_safe)) * hm.overhangs);
	score += double((tier == 2 ? w.blocker_critical : (tier == 1 ? w.blocker_cheese : w.blocker_safe)) * hm.top_blocker);
	score += double((tier == 2 ? w.hmin_critical : (tier == 1 ? w.hmin_cheese : w.hmin_safe)) * hm.hmin);
	score += cover_scale * double((tier == 2 ? w.cover_critical : (tier == 1 ? w.cover_cheese : w.cover_safe)) * hm.cover);

	if (pc_need > 0 && hm.cavities == 0) score += double(w.pc_runway[std::clamp(pc_need, 0, 8)]);
	if (tier < 2 && b2b && hm.cavities < 3) score += double(tier == 1 ? w.b2b_cheese : w.b2b_safe);
	if (ren > 1) score += double((ren - 1) * w.ren_step + (ren > 2 ? w.ren_bonus[std::clamp((ren - 2) / 2, 0, 4)] : 0));

	const int iscore = static_cast<int>(std::llround(score));
	detail::tls_tt.store(key, iscore);
	return double(iscore);
}

// ============================================================================
//  TetrisEnv —— 纯栈零堆分配 POD 环境（修复全部 7 个环境/NNUE Bug）
// ============================================================================
inline std::atomic<std::uint64_t> g_legal_calls{ 0 }, g_legal_actions{ 0 };
export inline void reset_legal_stats() noexcept { g_legal_calls.store(0); g_legal_actions.store(0); }
export inline std::pair<std::uint64_t, std::uint64_t> legal_stats() noexcept { return { g_legal_calls.load(), g_legal_actions.load() }; }

export class TetrisEnv {
public:
	struct Action {
		TetrisNode land{};
		bool use_hold = false;
		bool operator==(const Action&) const noexcept = default;
	};
	struct SampleSnap {
		std::uint16_t rows[20]{};
		std::uint8_t cur = 0, hold = 7, nq[5]{}, b2b = 0, cmb = 0, pend = 0, mh = 0, meta = 0;
		float mcts_v = 0.0f, pol = 0.0f;
	};
	// 面对 incoming 垃圾攻击（upAtt > 0）的单步确定性生存/抵消诊断（对齐 main 分支 pick(upAtt)）
	struct MoveDefenseInfo {
		int clear = 0;
		int attack = 0;
		int canceled = 0;
		int rem_pending = 0;
		int post_roof = 0;
		int post_spawn_roof = 0;
		int imm_rise = 0;
		bool lethal_now = false; // 落子或本回合立即顶起会直接顶出界自杀
		bool safe_vs_up = true;  // 面对当前 upAtt 能确保生存（消行阻断/抵消，或全吃垃圾后仍安全）
	};

	static constexpr bool kIsZeroSum = false, kContinuousReward = true, kIsStochastic = true;

	TetrisEnv(const TetrisMap& map, Piece cur, Piece hold, bool can_hold,
		const std::vector<Piece>& known_next, int up_att, int b2b, int combo,
		int dy_spawn, std::uint64_t seed, const NNUEEngine* nnue = nullptr, bool messy_garbage = false) noexcept
		: map_(map), cur_(cur), hold_(hold), can_hold_(can_hold), messy_(messy_garbage),
		  full_nnue_(nnue && nnue->is_ready() ? nnue : nullptr),
		  dy_spawn_(dy_spawn), weights_(Weights::for_board(map.height, dy_spawn)),
		  rng_(seed), up_att_((std::max)(0, up_att)), b2b_(b2b), combo_(combo) {
		known_len_ = static_cast<std::uint8_t>((std::min)(known_next.size(), std::size_t{ 8 }));
		for (std::uint8_t i = 0; i < known_len_; ++i) known_[i] = known_next[i];
		for (int i = 0; i < 5; ++i) q_[i] = draw();
		check_top_out();
		nnue_refresh();
	}

	[[nodiscard]] bool is_terminal() const noexcept { return top_out_; }
	[[nodiscard]] int current_player() const noexcept { return 0; }
	void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
	[[nodiscard]] Piece current_piece() const noexcept { return cur_; }
	[[nodiscard]] Piece hold_piece() const noexcept { return hold_; }
	[[nodiscard]] Piece next_piece() const noexcept { return q_[0]; }
	[[nodiscard]] bool has_nnue() const noexcept { return full_nnue_ != nullptr; }

	// 节点动作缓存校验键：唯一标识当前盘面与决定合法动作/排序的上下文
	[[nodiscard]] std::uint64_t cache_key() const noexcept {
		const std::uint64_t ctx = (static_cast<std::uint64_t>(static_cast<int>(cur_) + 2) << 0)
			| (static_cast<std::uint64_t>(static_cast<int>(hold_) + 2) << 4)
			| (static_cast<std::uint64_t>(static_cast<int>(q_[0]) + 2) << 8)
			| (static_cast<std::uint64_t>(static_cast<int>(q_[1]) + 2) << 12)
			| (static_cast<std::uint64_t>(can_hold_ ? 1 : 0) << 16)
			| (static_cast<std::uint64_t>(b2b_ > 0 ? 1 : 0) << 17)
			| (static_cast<std::uint64_t>((std::min)(15, combo_)) << 18)
			| (static_cast<std::uint64_t>((std::min)(63, up_att_)) << 22);
		return map_.hash64(ctx);
	}

	// 树继承校验键：锚定当前可见物理状态（盘面/当前块/Hold/前两预览块/挂起垃圾/B2B/Combo），
	// 允许队列尾部新补入的未知块变化而不破坏子树继承，同时防止跨局不同序列误命中
	[[nodiscard]] std::uint64_t inherit_key() const noexcept {
		const std::uint64_t ctx = (static_cast<std::uint64_t>(static_cast<int>(cur_) + 2) << 0)
			| (static_cast<std::uint64_t>(static_cast<int>(hold_) + 2) << 4)
			| (static_cast<std::uint64_t>(static_cast<int>(q_[0]) + 2) << 8)
			| (static_cast<std::uint64_t>(static_cast<int>(q_[1]) + 2) << 12)
			| (static_cast<std::uint64_t>(can_hold_ ? 1 : 0) << 16)
			| (static_cast<std::uint64_t>(b2b_ > 0 ? 1 : 0) << 17)
			| (static_cast<std::uint64_t>((std::min)(15, combo_)) << 18)
			| (static_cast<std::uint64_t>((std::min)(63, up_att_)) << 22)
			| (0xA5A5ULL << 32);
		return map_.hash64(ctx);
	}

	[[nodiscard]] std::array<std::uint16_t, 20> rows20() const noexcept {
		std::array<std::uint16_t, 20> out{};
		map_.to_rows20(out.data());
		return out;
	}
	[[nodiscard]] std::array<std::uint8_t, 5> next_ids() const noexcept {
		std::array<std::uint8_t, 5> out{};
		for (int i = 0; i < 5; ++i) out[i] = nnue_piece(q_[i]);
		return out;
	}

	// 零堆分配单次评估筛选：返回按先验分降序排好的候选动作（Top-11 + Spins + TSlot/PC）
	int fill_legal_actions_buf(Action* out, double* out_scores, int cap) const noexcept {
		g_legal_calls.fetch_add(1, std::memory_order_relaxed);
		if (top_out_ || cap <= 0) return 0;

		Action raw[160];
		int rn = 0;
		auto add_for = [&](Piece p, bool uh) {
			if (p == Piece::None) return;
			const auto first = TetrisNode::spawn(p, &map_, dy_spawn_);
			TetrisNode buf[80];
			const int n = movegen::enumerate(map_, first, buf, 80);
			for (int i = 0; i < n && rn < 160; ++i) raw[rn++] = Action{ buf[i], uh };
		};
		add_for(cur_, false);
		if (can_hold_) {
			const Piece sw = (hold_ == Piece::None) ? q_[0] : hold_;
			if (sw != Piece::None && sw != cur_) add_for(sw, true);
		}
		if (rn == 0) return 0;

		struct SA { Action a; double v; bool must_keep; bool soft_keep; bool lethal; bool safe_up; int canceled; int clear; };
		SA scored[160];
		const bool check_ts = (cur_ == Piece::T || hold_ == Piece::T || q_[0] == Piece::T || q_[1] == Piece::T);
		const bool check_pc = (map_.roof <= 4 && up_att_ == 0);
		const bool under_up = (up_att_ > 0);
		const int spawn_lim = spawn_y();
		const bool high_up_danger = under_up && (map_.roof + up_att_ >= spawn_lim - 1);
		int alive_cnt = 0;
		for (int i = 0; i < rn; ++i) {
			MoveDefenseInfo def{};
			const auto [v, sp, is_tspin_clear] = eval_action_preview_ex(raw[i], check_ts, check_pc, &def);
			const bool survival_keep = is_tspin_clear
				|| (check_pc && sp && !def.lethal_now)
				|| (high_up_danger && !def.lethal_now && (def.clear > 0 || def.canceled > 0));
			scored[i] = { raw[i], v, survival_keep, sp || (under_up && def.clear > 0), def.lethal_now, def.safe_vs_up, def.canceled, def.clear };
			if (!def.lethal_now) ++alive_cnt;
		}

		// 若存在非必死着法，直接滤除必然立即顶出界自杀的着法（死亡节点前置剪枝）
		int eff_n = rn;
		if (alive_cnt > 0 && alive_cnt < rn) {
			eff_n = 0;
			for (int i = 0; i < rn; ++i) {
				if (!scored[i].lethal) scored[eff_n++] = scored[i];
			}
		}

		auto sa_better = [&](const SA& a, const SA& b) noexcept {
			if (a.lethal != b.lethal) return !a.lethal;
			if (under_up && a.safe_up != b.safe_up) return a.safe_up;
			if (under_up && !a.safe_up && !b.safe_up) {
				if (a.canceled != b.canceled) return a.canceled > b.canceled;
				if (a.clear != b.clear) return a.clear > b.clear;
			}
			return a.v > b.v;
		};

		// 100% 强制保送全部真实 T-Spin 消行及承受高危攻击时的保命抵消着法，再补 Top-11 + 最多 4 个 TSlot/PC 候选
		int keep_n = 0;
		if (eff_n <= 16) {
			std::sort(scored, scored + eff_n, sa_better);
			keep_n = (std::min)(eff_n, cap);
			for (int i = 0; i < keep_n; ++i) { out[i] = scored[i].a; if (out_scores) out_scores[i] = scored[i].v; }
		}
		else {
			SA picked[24];
			bool taken[160]{};
			// 先将 must_keep 依优排序后保送（最多 6 个），确保承受攻击时最高效的抵消/保命消行绝不被截断
			int mk_idx[160], mk_n = 0;
			for (int i = 0; i < eff_n; ++i) if (scored[i].must_keep) mk_idx[mk_n++] = i;
			std::sort(mk_idx, mk_idx + mk_n, [&](int a, int b) { return sa_better(scored[a], scored[b]); });
			for (int i = 0; i < mk_n && keep_n < 6; ++i) {
				picked[keep_n++] = scored[mk_idx[i]];
				taken[mk_idx[i]] = true;
			}
			// 对剩余动作按生存/分数取 Top-11
			int rem_idx[160], rem_n = 0;
			for (int i = 0; i < eff_n; ++i) if (!taken[i]) rem_idx[rem_n++] = i;
			const int top_k = (std::min)(11, rem_n);
			std::partial_sort(rem_idx, rem_idx + top_k, rem_idx + rem_n,
				[&](int a, int b) { return sa_better(scored[a], scored[b]); });
			for (int i = 0; i < top_k && keep_n < 20; ++i) picked[keep_n++] = scored[rem_idx[i]];
			for (int i = top_k, ex = 0; i < rem_n && ex < 4 && keep_n < 20; ++i) {
				if (scored[rem_idx[i]].soft_keep) { picked[keep_n++] = scored[rem_idx[i]]; ++ex; }
			}
			std::sort(picked, picked + keep_n, sa_better);
			keep_n = (std::min)(keep_n, cap);
			for (int i = 0; i < keep_n; ++i) { out[i] = picked[i].a; if (out_scores) out_scores[i] = picked[i].v; }
		}
		g_legal_actions.fetch_add(static_cast<std::uint64_t>(keep_n), std::memory_order_relaxed);
		return keep_n;
	}

	void fill_legal_actions(std::vector<Action>& out) const {
		Action buf[32];
		const int n = fill_legal_actions_buf(buf, nullptr, 32);
		out.insert(out.end(), buf, buf + n);
	}

	[[nodiscard]] std::vector<Action> legal_actions() const {
		std::vector<Action> out; out.reserve(20); fill_legal_actions(out); return out;
	}

	Action pick_best_heuristic(std::span<const Action> cs) const noexcept {
		aver::verify(!cs.empty(), "pick_best_heuristic 需要至少一个动作");
		Action best = cs.front();
		double best_v = -1e30;
		for (const auto& a : cs) {
			const double v = eval_action_preview(a, false, false).first;
			if (v > best_v) { best_v = v; best = a; }
		}
		return best;
	}

	Action rollout_action(FastRNG& rng) const noexcept {
		Action buf[32];
		const int n = fill_legal_actions_buf(buf, nullptr, 32);
		if (n == 0) return Action{};
		return ((rng() & 31ULL) != 0ULL) ? buf[0] : buf[rng() % static_cast<unsigned>(n)];
	}

	int step_and_get_sent(const Action& act) noexcept {
		if (top_out_) return 0;
		const int pre_b2b = b2b_, pre_combo = combo_, pre_pend = up_att_;

		if (act.use_hold) {
			if (hold_ == Piece::None) { hold_ = cur_; shift_q(); cur_ = q_[0]; shift_q(); }
			else { hold_ = cur_; cur_ = q_[0]; shift_q(); }
		}
		else {
			cur_ = q_[0]; shift_q();
		}

		// 记录落子影响行（供 NNUE 增量更新）
		int touched[4]{ -1, -1, -1, -1 }, tn = 0;
		if (full_nnue_) {
			for (const auto& pt : act.land.data().points) {
				const int gy = act.land.y + pt.y;
				if (static_cast<unsigned>(gy) < kVisibleH) {
					bool seen = false;
					for (int k = 0; k < tn; ++k) if (touched[k] == gy) seen = true;
					if (!seen) touched[tn++] = gy;
				}
			}
		}

		// 落子但不消行，先获取精确 cleared_mask 以统计“落子消耗参与消行的格数 (burned_cells)”
		(void)act.land.attach<false>(map_);
		std::uint64_t cleared_mask = 0;
		const int clear = map_.clear_lines(&cleared_mask);
		int burned = 0;
		if (clear > 0) {
			for (const auto& pt : act.land.data().points) {
				const int gy = act.land.y + pt.y;
				if (static_cast<unsigned>(gy) < 64U && ((cleared_mask >> gy) & 1ULL)) ++burned;
			}
			burned_cells_ += static_cast<std::size_t>(burned);
		}
		last_burned_ = burned;

		const int spin = spin_of(act.land);
		const bool pc = map_.empty();
		const Status st = resolve_status(pre_b2b, pre_combo, clear, spin, pc);

		const int canceled = (std::min)(st.attack, up_att_);
		const int sent = st.attack - canceled;
		up_att_ -= canceled;

		lines_ += static_cast<std::size_t>(clear);
		total_attack_ += static_cast<std::size_t>(st.attack);
		b2b_attack_ += static_cast<std::size_t>(st.b2b_attack);
		total_canceled_ += static_cast<std::size_t>(canceled);
		total_sent_ += static_cast<std::size_t>(sent);

		// 12 项细粒度技战术统计
		if (spin == 1 && clear > 0) { ++t_mini_; }
		else if (spin == 2 && clear > 0) {
			if (clear == 1) ++t1_;
			else if (clear == 2) ++t2_;
			else ++t3_;
		}
		else if (clear > 0) {
			if (clear == 1) ++single_;
			else if (clear == 2) ++double_;
			else if (clear == 3) ++triple_;
			else ++tetrises_;
		}
		// 严格 waste-T 定义：未打出 T-Spin Double(2) 或 T-Spin Triple(3) 的 T 块均记为浪费
		if (act.land.type == Piece::T && !(spin == 2 && clear >= 2)) ++waste_t_;
		if (act.land.type == Piece::I && clear < 4) ++waste_i_;
		if (st.b2b_hit) ++b2b_hits_;
		if (pc) ++pc_count_;

		// 上升沿检测复合 T-Slot 构筑（DT/BT/C-Spin/STSD/Imperial Cross 等，避免同盘面重复计数）
		const bool has_comp = (map_.roof < kVisibleH) && (scan_tslots(map_, 3).compound > 0);
		if (has_comp && !prev_had_compound_) ++compound_tslots_;
		prev_had_compound_ = has_comp;

		bool rose = false;
		if (clear == 0 && up_att_ > 0) {
			const int rise = (std::min)(8, up_att_);
			up_att_ -= rise;
			apply_garbage(rise);
			rose = true;
		}

		nnue_meta_ = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
			| ((static_cast<unsigned>(spin) & 3U) << 3) | (act.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
		const int mh = map_.roof;
		if (mh >= kVisibleH + 4) top_out_ = true;

		if (full_nnue_) {
			if (clear == 0 && !rose) {
				for (int k = 0; k < tn; ++k) {
					const int r = touched[k];
					const std::uint16_t nm = static_cast<std::uint16_t>(map_.row(r) & 0x3FFU);
					full_nnue_->apply_row_delta(nnue_acc_, r, nnue_rows_[r], nm);
					nnue_rows_[r] = nm;
				}
			}
			else nnue_refresh();
		}

		const int post_h = holes();
		const double step_acc = evaluate_action(act.land, act.use_hold, clear,
			pre_b2b > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, pre_pend, mh, weights_, burned, post_h);
		acc_eval_ += step_acc;
		last_step_acc_ = step_acc / 100.0;
		search_acc_ += last_step_acc_;
		++search_depth_;
		b2b_ = st.b2b;
		combo_ = st.combo;
		mcmb_ = (std::max)(mcmb_, static_cast<std::size_t>(st.combo));
		max_attack_ = (std::max)(max_attack_, static_cast<std::size_t>(st.attack));
		++pieces_;
		check_top_out();
		if (top_out_ && rose) dead_from_rise_ = true;
		return sent;
	}

	void step(const Action& act) noexcept { (void)step_and_get_sent(act); }

	// 搜索开始前清零路径累计动作分与搜索深度（确保只统计 root -> leaf 的路径 acc）
	void reset_search_path() noexcept {
		search_acc_ = 0.0;
		last_step_acc_ = 0.0;
		search_depth_ = 0;
	}

	// 类型 1：从搜索根节点至今的路径累计动作分（严格不含任何盘面地形项）
	[[nodiscard]] double path_acc_score() const noexcept { return search_acc_; }
	[[nodiscard]] double last_step_acc() const noexcept { return last_step_acc_; }
	[[nodiscard]] int search_depth() const noexcept { return search_depth_; }

	// 类型 2：纯最终叶节点地形分（仅在叶节点算一次，绝不累加中间盘面！）
	[[nodiscard]] double leaf_board_score() const noexcept {
		if (top_out_) return -100.0;
		if (full_nnue_) {
			const auto nq = next_ids();
			const double nn_v = double(full_nnue_->eval(nnue_acc_, map_.data, nnue_piece(cur_), nnue_piece(hold_), nq.data(),
				b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
				static_cast<std::uint8_t>((std::min)(9, up_att_)),
				static_cast<std::uint8_t>((std::min)(19, map_.roof)), nnue_meta_).value) * 10.0;
			// 动态高空危急区(critical_height - 1 及以上)平滑接入精确 Downstack 地形评审，消除 NNUE 视野截断区造洞幻觉
			const int blend_start = weights_.critical_height - 1;
			if (map_.roof >= blend_start) {
				const double crit_v = evaluate_board(Board::from(map_), map_.roof, b2b_ > 0, combo_, up_att_,
					hold_, cur_, q_, bag_mask_, weights_) / 100.0;
				const double a = std::clamp(double(map_.roof - (blend_start - 1)) / 4.0, 0.0, 0.75);
				return (1.0 - a) * nn_v + a * crit_v;
			}
			return nn_v;
		}
		return evaluate_board(Board::from(map_), map_.roof, b2b_ > 0, combo_, up_att_,
			hold_, cur_, q_, bag_mask_, weights_) / 100.0;
	}

	[[nodiscard]] DualEval dual_eval() const noexcept {
		return DualEval{ search_acc_, leaf_board_score() };
	}

	// 跨深度公平节点评分：节点分 = fair_node_score(累计 acc, 最终叶节点地形分, 根盘面基线, depth)
	[[nodiscard]] double evaluate_fair(double root_board, double prior_rate = 0.0,
		double horizon_smooth = kDepthFairHorizon) const noexcept {
		if (top_out_) return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(search_depth_));
		// NNUE 模式下其叶节点价值头已包含部分折扣攻击预期，acc 按 0.55 融合以兼顾深度进攻记忆与生存稳健性
		const double acc_eff = full_nnue_ ? (0.55 * search_acc_) : search_acc_;
		return fair_node_score(acc_eff, leaf_board_score(), root_board, search_depth_, prior_rate, horizon_smooth);
	}

	// 兼容入口：返回累计动作分 + 当前叶节点地形分
	[[nodiscard]] double evaluate_p0() const noexcept {
		if (top_out_) return -100.0;
		return search_acc_ + leaf_board_score();
	}

	void receive_garbage(int lines) noexcept { if (lines > 0) up_att_ += lines; }
	[[nodiscard]] std::size_t pieces() const noexcept { return pieces_; }
	[[nodiscard]] std::size_t lines() const noexcept { return lines_; }
	[[nodiscard]] std::size_t total_attack() const noexcept { return total_attack_; }
	[[nodiscard]] std::size_t total_sent() const noexcept { return total_sent_; }
	[[nodiscard]] std::size_t total_canceled() const noexcept { return total_canceled_; }
	[[nodiscard]] int pending_garbage() const noexcept { return up_att_; }
	[[nodiscard]] int max_height() const noexcept { return map_.roof; }
	[[nodiscard]] int spawn_y() const noexcept { return spawn_bottom_y(map_.height, dy_spawn_); }
	[[nodiscard]] int critical_height() const noexcept { return weights_.critical_height; }
	[[nodiscard]] bool b2b_active() const noexcept { return b2b_ > 0; }
	[[nodiscard]] int spawn_roof() const noexcept {
		int s = 0;
		for (int x = 3; x <= 6; ++x) if (map_.top[x] > s) s = map_.top[x];
		return s;
	}
	[[nodiscard]] MoveDefenseInfo inspect_action(const Action& act) const noexcept {
		MoveDefenseInfo d{};
		if (top_out_) { d.lethal_now = true; d.safe_vs_up = false; return d; }
		TetrisMap nm = map_;
		(void)act.land.attach<false>(nm);
		d.clear = nm.clear_lines();
		const int spin = spin_of(act.land);
		const bool pc = nm.empty();
		const Status st = resolve_status(b2b_, combo_, d.clear, spin, pc);
		d.attack = st.attack;
		d.canceled = (std::min)(st.attack, up_att_);
		d.rem_pending = up_att_ - d.canceled;
		d.imm_rise = (d.clear == 0 && d.rem_pending > 0) ? (std::min)(8, d.rem_pending) : 0;
		d.post_roof = nm.roof;
		int sroof = 0;
		for (int x = 3; x <= 6; ++x) if (nm.top[x] > sroof) sroof = nm.top[x];
		d.post_spawn_roof = sroof;

		Piece ncur = q_[0];
		if (act.use_hold && hold_ == Piece::None) ncur = q_[1];
		const bool spawn_blocked = (ncur != Piece::None) && !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm);
		// 与 apply_garbage / check_top_out 100% 一致：任一列在顶起后 >= kVisibleH+1，或出生区被顶满，或落子堵死出生点即判必死
		d.lethal_now = (nm.roof >= kVisibleH + 4) || spawn_blocked
			|| (d.imm_rise > 0 && (nm.roof + d.imm_rise >= kVisibleH + 1 || sroof + d.imm_rise >= kVisibleH));
		if (up_att_ == 0) {
			d.safe_vs_up = !d.lethal_now;
		}
		else {
			// 对齐 main 分支 pick(upAtt)：消行本回合直接阻断垃圾上涨；不消行则必须保证全吃垃圾后出生区与最高列均安全
			d.safe_vs_up = !d.lethal_now
				&& (d.clear > 0 || (nm.roof + d.rem_pending <= kVisibleH && sroof + d.rem_pending <= kVisibleH));
		}
		return d;
	}
	[[nodiscard]] bool died_from_garbage() const noexcept { return dead_from_rise_; }
	[[nodiscard]] std::size_t single() const noexcept { return single_; }
	[[nodiscard]] std::size_t double_clear() const noexcept { return double_; }
	[[nodiscard]] std::size_t triple() const noexcept { return triple_; }
	[[nodiscard]] std::size_t tetrises() const noexcept { return tetrises_; }
	[[nodiscard]] std::size_t t0() const noexcept { return t_mini_; }
	[[nodiscard]] std::size_t t1() const noexcept { return t1_; }
	[[nodiscard]] std::size_t t2() const noexcept { return t2_; }
	[[nodiscard]] std::size_t t3() const noexcept { return t3_; }
	[[nodiscard]] std::size_t t_mini() const noexcept { return t_mini_; }
	[[nodiscard]] std::size_t waste_t() const noexcept { return waste_t_; }
	[[nodiscard]] std::size_t waste_i() const noexcept { return waste_i_; }
	[[nodiscard]] std::size_t compound_tslots() const noexcept { return compound_tslots_; }
	[[nodiscard]] std::size_t burned_cells() const noexcept { return burned_cells_; }
	[[nodiscard]] int last_burned() const noexcept { return last_burned_; }
	// APL (Attack Per Line): 发送攻击 / 消除行（除零安全）
	[[nodiscard]] double apl() const noexcept { return lines_ ? double(total_attack_) / double(lines_) : 0.0; }
	// APBC (Attack Per Burned Cell): 发送攻击 / 消耗自身落子参与消行的格数（除零安全）
	[[nodiscard]] double apbc() const noexcept { return burned_cells_ ? double(total_attack_) / double(burned_cells_) : 0.0; }
	[[nodiscard]] std::size_t pc_count() const noexcept { return pc_count_; }
	[[nodiscard]] std::size_t b2b_hits() const noexcept { return b2b_hits_; }
	[[nodiscard]] std::size_t max_combo() const noexcept { return mcmb_; }
	[[nodiscard]] std::size_t max_attack() const noexcept { return max_attack_; }
	[[nodiscard]] double cancel_rate() const noexcept { return total_attack_ ? double(total_canceled_) / double(total_attack_) : 0.0; }
	[[nodiscard]] std::size_t net() const noexcept { return total_sent_ + total_canceled_; }
	[[nodiscard]] double app() const noexcept { return pieces_ ? double(total_attack_) / double(pieces_) : 0.0; }
	// 修复 Bug #2：B2B% = B2B 攻击行数 / 总攻击行数（与参考实现与门控口径 100% 一致）
	[[nodiscard]] double b2b_pct() const noexcept { return total_attack_ ? 100.0 * double(b2b_attack_) / double(total_attack_) : 0.0; }
	[[nodiscard]] double acc_base() const noexcept { return full_nnue_ ? 0.0 : (acc_eval_ / 100.0); }

	// 供数据生成采集 OOD 负样本：枚举原始全部落点（不剪枝），返回数量
	int enumerate_raw_actions(Action* out, int cap) const noexcept {
		if (top_out_ || cap <= 0) return 0;
		int rn = 0;
		auto add_for = [&](Piece p, bool uh) {
			if (p == Piece::None) return;
			TetrisNode buf[80];
			const int n = movegen::enumerate(map_, TetrisNode::spawn(p, &map_, dy_spawn_), buf, 80);
			for (int i = 0; i < n && rn < cap; ++i) out[rn++] = Action{ buf[i], uh };
		};
		add_for(cur_, false);
		if (can_hold_) {
			const Piece sw = (hold_ == Piece::None) ? q_[0] : hold_;
			if (sw != Piece::None && sw != cur_) add_for(sw, true);
		}
		return rn;
	}

	[[nodiscard]] int holes() const noexcept {
		int h = 0;
		for (int x = 0; x < kWidth; ++x)
			if (map_.top[x] > 1) h += std::popcount((~map_.data[x]) & ((1ULL << map_.top[x]) - 1ULL));
		return h;
	}

	[[nodiscard]] static std::uint8_t nnue_piece(Piece p) noexcept {
		const int id = piece_id(p);
		return id < 0 ? 7 : static_cast<std::uint8_t>(id);
	}

	[[nodiscard]] SampleSnap make_snap(float mcts_v, float pol) const noexcept {
		SampleSnap s{};
		map_.to_rows20(s.rows);
		s.cur = nnue_piece(cur_); s.hold = nnue_piece(hold_);
		for (int i = 0; i < 5; ++i) s.nq[i] = nnue_piece(q_[i]);
		s.b2b = b2b_ ? 1 : 0;
		s.cmb = static_cast<std::uint8_t>((std::min)(15, combo_));
		s.pend = static_cast<std::uint8_t>((std::min)(31, up_att_));
		s.mh = static_cast<std::uint8_t>((std::min)(20, map_.roof));
		s.meta = nnue_meta_; s.mcts_v = mcts_v; s.pol = pol;
		return s;
	}

private:
	struct Status { int attack = 0, b2b_attack = 0, b2b = 0, combo = 0; bool b2b_hit = false; };

	static int spin_of(const TetrisNode& land) noexcept {
		return (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	}

	static Status resolve_status(int pre_b2b, int pre_combo, int clear, int spin, bool pc) noexcept {
		Status s{};
		s.combo = clear > 0 ? pre_combo + 1 : 0;
		const bool pre = pre_b2b > 0;
		s.b2b = pre_b2b;
		if (clear > 0) {
			int atk = 0;
			if (spin == 2) { static constexpr int kT[5] = { 0, 2, 4, 6, 6 }; atk = kT[(std::min)(clear, 4)]; }
			else if (spin == 1) { atk = (clear >= 2) ? 1 : 0; }
			else { static constexpr int kN[5] = { 0, 0, 1, 2, 4 }; atk = kN[(std::min)(clear, 4)]; }
			if (clear == 4 || spin != 0) {
				if (pre) { atk += 1; s.b2b_hit = true; }
				s.b2b = pre_b2b + 1;
				s.b2b_attack = atk;
			}
			else s.b2b = 0;
			static constexpr int kCombo[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
			atk += kCombo[std::clamp(s.combo, 0, 11)];
			if (pc) { atk += 10; s.b2b_attack += 10; }
			s.attack = atk;
		}
		return s;
	}

	Piece draw() noexcept {
		if (known_i_ < known_len_) return known_[known_i_++];
		if (bag_mask_ == 0u) bag_mask_ = 0x7Fu;
		int avail[7], n = 0;
		for (int i = 0; i < 7; ++i) if (bag_mask_ & (1u << i)) avail[n++] = i;
		const int pick = avail[rng_() % static_cast<unsigned>(n)];
		bag_mask_ &= static_cast<std::uint8_t>(~(1u << pick));
		return piece_from_id(pick);
	}
	void shift_q() noexcept {
		q_[0] = q_[1]; q_[1] = q_[2]; q_[2] = q_[3]; q_[3] = q_[4]; q_[4] = draw();
	}
	void nnue_refresh() noexcept {
		if (!full_nnue_) return;
		map_.to_rows20(nnue_rows_.data());
		full_nnue_->refresh_board(nnue_acc_, nnue_rows_.data(), map_.roof);
	}
	void apply_garbage(int n) noexcept {
		const std::uint64_t full = (1ULL << map_.width) - 1ULL;
		for (int g = 0; g < n; ++g) {
			if (messy_) {
				int nc = static_cast<int>(rng_() % 9ULL);
				if (nc >= last_gcol_) ++nc;
				last_gcol_ = nc;
			}
			else if ((rng_() % 10ULL) < 3ULL) {
				last_gcol_ = static_cast<int>(rng_() % 10ULL);
			}
			for (int x = 0; x < map_.width; ++x)
				if ((map_.data[x] >> (kVisibleH - 1)) & 1ULL) top_out_ = true;
			map_.push_row(full & ~(1ULL << last_gcol_));
		}
		if (map_.roof >= kVisibleH + 1) { top_out_ = true; dead_from_rise_ = true; }
	}
	void check_top_out() noexcept {
		if (!TetrisNode::spawn(cur_, &map_, dy_spawn_).check(map_)) top_out_ = true;
	}

	// 统一动作前瞻（精确对齐 NNUE 推理与训练特征，返回 {分数, 构造特殊位, 是否真实TSpin消行}，并可选输出生存/抵消诊断）
	std::tuple<double, bool, bool> eval_action_preview_ex(const Action& act, bool check_ts, bool check_pc,
		MoveDefenseInfo* out_def = nullptr) const noexcept {
		TetrisMap nm = map_;
		int touched[4]{ -1, -1, -1, -1 }, tn = 0;
		if (full_nnue_) {
			for (const auto& pt : act.land.data().points) {
				const int gy = act.land.y + pt.y;
				if (static_cast<unsigned>(gy) < kVisibleH) {
					bool seen = false;
					for (int k = 0; k < tn; ++k) if (touched[k] == gy) seen = true;
					if (!seen) touched[tn++] = gy;
				}
			}
		}
		(void)act.land.attach<false>(nm);
		std::uint64_t cleared_mask = 0;
		const int clear = nm.clear_lines(&cleared_mask);
		int burned = 0;
		if (clear > 0) {
			for (const auto& pt : act.land.data().points) {
				const int gy = act.land.y + pt.y;
				if (static_cast<unsigned>(gy) < 64U && ((cleared_mask >> gy) & 1ULL)) ++burned;
			}
		}
		const int spin = spin_of(act.land);
		const bool is_tspin_clear = (spin == 2 && clear > 0);
		const bool pc = nm.empty();
		const Status st = resolve_status(b2b_, combo_, clear, spin, pc);
		const int canceled = (std::min)(st.attack, up_att_);
		const int sent = st.attack - canceled;
		const int rem = up_att_ - canceled;
		const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
		const int eff_mh = nm.roof + imm_rise;
		int sroof = 0;
		for (int x = 3; x <= 6; ++x) if (nm.top[x] > sroof) sroof = nm.top[x];

		Piece nh = hold_, ncur = q_[0];
		std::array<Piece, 5> nq = q_;
		if (act.use_hold) {
			if (nh == Piece::None) { nh = cur_; ncur = q_[1]; for (int i = 0; i < 3; ++i) nq[i] = q_[i + 2]; nq[3] = nq[4] = Piece::None; }
			else { nh = cur_; for (int i = 0; i < 4; ++i) nq[i] = q_[i + 1]; nq[4] = Piece::None; }
		}
		else {
			for (int i = 0; i < 4; ++i) nq[i] = q_[i + 1]; nq[4] = Piece::None;
		}

		const bool spawn_blocked = (ncur != Piece::None) && !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm);
		const bool lethal_now = (nm.roof >= kVisibleH + 4) || spawn_blocked
			|| (imm_rise > 0 && (eff_mh >= kVisibleH + 1 || sroof + imm_rise >= kVisibleH));
		const bool safe_vs_up = (up_att_ == 0)
			? !lethal_now
			: (!lethal_now && (clear > 0 || (nm.roof + rem <= kVisibleH && sroof + rem <= kVisibleH)));

		if (out_def) {
			out_def->clear = clear;
			out_def->attack = st.attack;
			out_def->canceled = canceled;
			out_def->rem_pending = rem;
			out_def->post_roof = nm.roof;
			out_def->post_spawn_roof = sroof;
			out_def->imm_rise = imm_rise;
			out_def->lethal_now = lethal_now;
			out_def->safe_vs_up = safe_vs_up;
		}
		// 关键修复：仅在真正 lethal_now 时短路返回 -99！
		// 10x40 棋盘中侧边触及 y=19..22 但出生区安全仍完全存活，绝不可跳过 evaluate_board 导致高空失明乱造洞！
		if (lethal_now) {
			return { -99.0 - double((std::max)(0, eff_mh - kVisibleH)) + 0.5 * double(canceled), false, false };
		}

		if (full_nnue_) {
			NNUEAcc tmp = nnue_acc_;
			if (clear == 0) {
				for (int k = 0; k < tn; ++k) {
					const int r = touched[k];
					const std::uint16_t rowm = static_cast<std::uint16_t>(nm.row(r) & 0x3FFU);
					full_nnue_->apply_row_delta(tmp, r, nnue_rows_[r], rowm);
				}
			}
			else {
				std::uint16_t r20[20];
				nm.to_rows20(r20);
				full_nnue_->refresh_board(tmp, r20, nm.roof);
			}
			std::uint8_t nq_id[5];
			for (int i = 0; i < 5; ++i) nq_id[i] = nnue_piece(nq[i]);
			const std::uint8_t meta = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
				| ((static_cast<unsigned>(spin) & 3U) << 3) | (act.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
			const auto out = full_nnue_->eval(tmp, nm.data, nnue_piece(ncur), nnue_piece(nh), nq_id,
				st.b2b > 0 ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, st.combo)),
				static_cast<std::uint8_t>((std::min)(9, rem)),
				static_cast<std::uint8_t>((std::min)(19, eff_mh)), meta);
			double pv = double(out.policy_logit) + double(out.value) * 2.0;
			// 动态高空危急区(critical_height - 1 及以上)融合精确 Downstack 候选排序，防止 NNUE 把造洞坏走法排进前 8！
			const int blend_start = weights_.critical_height - 1;
			if (eff_mh >= blend_start) {
				const Board nb = Board::from(nm);
				int post_h = 0;
				for (int x = 0; x < kWidth; ++x)
					if (nm.top[x] > 1) post_h += std::popcount((~nm.data[x]) & ((1ULL << nm.top[x]) - 1ULL));
				const double step_acc = evaluate_action(act.land, act.use_hold, clear,
					b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned, post_h);
				const double crit_v = (step_acc + evaluate_board(nb, eff_mh, st.b2b > 0, st.combo, rem, nh, ncur, nq, bag_mask_, weights_)) / 100.0;
				const double a = std::clamp(double(eff_mh - (blend_start - 1)) / 4.0, 0.0, 0.80);
				pv = (1.0 - a) * pv + a * (crit_v * 0.25);
			}
			// 承受濒死攻击时给 NNUE 候选排序叠加抵消/阻断上涨先验，避免错过保命消行
			if (up_att_ > 0 && nm.roof + up_att_ >= spawn_y() - 1) {
				if (clear > 0) pv += 1.5 + 0.6 * double(canceled);
			}
			bool is_pc_path = pc;
			if (!is_pc_path && check_pc && rem == 0 && nm.roof <= 4) {
				std::array<int, 5> nids{};
				for (int i = 0; i < 5; ++i) nids[i] = piece_id(nq[i]);
				is_pc_path = detail::compute_pc_need(Board::from(nm), nm.top, 0, piece_id(ncur), nids, piece_id(nh)) > 0;
			}
			return { pv, is_pc_path || (clear >= 4), is_tspin_clear };
		}

		const Board nb = Board::from(nm);
		int post_h = 0;
		for (int x = 0; x < kWidth; ++x)
			if (nm.top[x] > 1) post_h += std::popcount((~nm.data[x]) & ((1ULL << nm.top[x]) - 1ULL));
		bool has_sp = false;
		// 1-ply 候选排序同样严格分离：仅本步动作分 + 落子后盘面地形分（不混入历史对局 acc_eval_）
		const double step_acc = evaluate_action(act.land, act.use_hold, clear,
			b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned, post_h);
		const double leaf_b = evaluate_board(nb, eff_mh, st.b2b > 0, st.combo, rem, nh, ncur, nq, bag_mask_, weights_, &has_sp);
		return { (step_acc + leaf_b) / 100.0, has_sp || pc || (clear >= 4), is_tspin_clear };
	}

	std::pair<double, bool> eval_action_preview(const Action& act, bool check_ts, bool check_pc) const noexcept {
		auto [v, sp, ts] = eval_action_preview_ex(act, check_ts, check_pc);
		return { v, sp || ts };
	}

	TetrisMap map_;
	Piece cur_ = Piece::None, hold_ = Piece::None;
	bool can_hold_ = true, top_out_ = false, dead_from_rise_ = false, messy_ = false, prev_had_compound_ = false;
	const NNUEEngine* full_nnue_ = nullptr;
	NNUEAcc nnue_acc_{};
	std::array<std::uint16_t, 20> nnue_rows_{};
	std::uint8_t nnue_meta_ = 0, bag_mask_ = 0x7Fu, known_len_ = 0, known_i_ = 0;
	int dy_spawn_ = 0, up_att_ = 0, b2b_ = 0, combo_ = 0, last_gcol_ = 4;
	Weights weights_{};
	std::array<Piece, 8> known_{};
	std::array<Piece, 5> q_{};
	FastRNG rng_;
	double acc_eval_ = 0.0;
	double search_acc_ = 0.0, last_step_acc_ = 0.0;
	int search_depth_ = 0;
	std::size_t pieces_ = 0, lines_ = 0, total_attack_ = 0, b2b_attack_ = 0, total_sent_ = 0, total_canceled_ = 0;
	std::size_t single_ = 0, double_ = 0, triple_ = 0, tetrises_ = 0;
	std::size_t t1_ = 0, t2_ = 0, t3_ = 0, t_mini_ = 0, waste_t_ = 0, waste_i_ = 0, compound_tslots_ = 0, burned_cells_ = 0;
	int last_burned_ = 0;
	std::size_t pc_count_ = 0, b2b_hits_ = 0, mcmb_ = 0, max_attack_ = 0;
};

}  // namespace pw

// ============================================================================
//  StaticSearchContext + DynamicTree + TreeContext
//  参考 main 分支动静分离架构：
//    - StaticSearchContext: 只读不可变静态配置（预算、调度参数、种子），多线程零竞争共享
//    - DynamicTree:         每 Worker 独享的双 Arena 持久化搜索树，跨步自动 BFS 压缩继承子树
// ============================================================================
inline constexpr std::uint32_t kInvalidNode = (std::numeric_limits<std::uint32_t>::max)();

export struct StaticSearchContext {
	std::size_t budget = 1600;
	std::size_t rollout_max_depth = 0;
	std::uint64_t seed = 20250501ULL;
	pw::Schedule schedule{};
};

struct TreeNode {
	using Action = pw::TetrisEnv::Action;
	static constexpr int kMaxCached = 16;

	Action action{};
	std::uint32_t parent = kInvalidNode;
	std::uint32_t first_child = kInvalidNode, next_sibling = kInvalidNode;
	std::size_t depth = 0, n = 0;
	pw::Belief<true> belief{};
	bool terminal = false;
	bool dead = false;         // 死亡节点剪枝标记（自身顶死，或全部合法子节点均被证死）
	bool safe_vs_up = true;    // 面对 incoming 垃圾攻击（upAtt > 0）是否确保生存
	std::uint8_t step_clear = 0, step_canceled = 0, step_attack = 0;

	// 树继承状态指纹 + 本边纯动作分（用于跨步子树匹配与基线对齐）
	std::uint64_t post_key = 0;
	double edge_acc = 0.0;

	// 节点动作缓存：在确定性前缀与重复访问时 100% 跳过枚举与重排序
	std::uint64_t cached_key = 0;
	std::uint8_t cached_count = 0, next_untried = 0;
	std::array<Action, kMaxCached> cached_acts{};
	std::array<std::uint32_t, kMaxCached> cached_cids{};

	void reset() noexcept {
		action = Action{};
		parent = first_child = next_sibling = kInvalidNode;
		depth = n = 0;
		terminal = false;
		dead = false;
		safe_vs_up = true;
		step_clear = step_canceled = step_attack = 0;
		post_key = 0;
		edge_acc = 0.0;
		cached_key = 0;
		cached_count = next_untried = 0;
	}
};

export class TreeContext {
public:
	using Config = StaticSearchContext;

	struct ActionStats {
		pw::TetrisEnv::Action action;
		std::size_t visits = 0;
		pw::CredibleInterval ci{};
		pw::Belief<true> belief{};
		bool all_dead = false;
		pw::TetrisEnv::MoveDefenseInfo defense{};
	};

	struct Result {
		bool found = false;
		pw::TetrisEnv::Action best{};
		std::vector<ActionStats> roots;
		std::size_t sims = 0, expanded = 0, max_depth = 0, root_expanded = 0;
		std::size_t inherited_nodes = 0, inherited_visits = 0, pruned_dead = 0;
		double root_board = 0.0, root_prior_rate = 0.0;
	};

	void reset() noexcept {
		for (auto& w : workers_) w.dyn.clear();
	}

	template <class ParallelFor>
	Result search(const pw::TetrisEnv& root_env, const StaticSearchContext& static_ctx, ParallelFor&& parallel_for,
		std::size_t workers, std::chrono::steady_clock::time_point deadline) {
		const std::size_t budget = (std::max)(std::size_t{ 1 }, static_ctx.budget);
		const std::size_t nw = (workers > 1) ? (std::min)(workers, budget) : 1;
		while (workers_.size() < nw) workers_.emplace_back();
		for (std::size_t i = 0; i < nw; ++i) {
			workers_[i].static_ctx = static_ctx;
			workers_[i].rng.reseed(static_ctx.seed ^ (0x9E3779B97F4A7C15ULL * (i + 1)));
		}
		if (nw > 1) {
			parallel_for(nw, [&](std::size_t i) {
				workers_[i].run(root_env, budget / nw + (i < budget % nw ? 1 : 0), deadline);
			});
		}
		else workers_[0].run(root_env, budget, deadline);

		Result result{};
		std::size_t sum_visits = 0, sum_new_sims = 0;
		for (std::size_t w = 0; w < nw; ++w) {
			result.max_depth = (std::max)(result.max_depth, workers_[w].max_depth);
			result.expanded += workers_[w].dyn.used;
			result.root_expanded = (std::max)(result.root_expanded, workers_[w].root_expanded);
			result.inherited_nodes += workers_[w].inherited_nodes;
			result.inherited_visits += workers_[w].inherited_visits;
			result.pruned_dead += workers_[w].pruned_dead;
			sum_new_sims += workers_[w].new_sims;
			for (const auto& st : workers_[w].stats) {
				sum_visits += st.visits;
				auto it = std::find_if(result.roots.begin(), result.roots.end(),
					[&](const ActionStats& x) { return x.action == st.action; });
				if (it == result.roots.end()) result.roots.push_back(st);
				else {
					it->visits += st.visits;
					it->belief.merge_obs(st.belief);
					it->all_dead = it->all_dead && st.all_dead;
				}
			}
		}
		for (auto& st : result.roots) {
			st.ci = st.belief.ci95();
			st.defense = root_env.inspect_action(st.action);
		}
		result.sims = sum_new_sims;
		if (nw > 0) {
			result.root_board = workers_[0].last_root_board;
			result.root_prior_rate = workers_[0].last_root_prior_rate;
		}

		// =========================================================================
		//  承受攻击保底急救扫描 + 最终 getBest 反自杀裁决（对齐并超越 main 分支 pick(upAtt)）：
		//    1) 若当前已展开候选全为死亡/无法抵御即将顶出界的攻击，立即扫描全部原始合法落点，
		//       救回任何能消行阻断上涨 / 抵消垃圾 / 生存的保命走法（绝不允许有生路却自杀！）
		//    2) 严格分层排序：!lethal_now > !all_dead > safe_vs_up > 危急态主动消行抵消 > MCTS 置信下界
		// =========================================================================
		const int up_att = root_env.pending_garbage();
		const bool any_safe_root = std::any_of(result.roots.begin(), result.roots.end(),
			[](const ActionStats& s) { return !s.all_dead && s.defense.safe_vs_up; });
		if (!any_safe_root && !root_env.is_terminal()) {
			pw::TetrisEnv::Action raw[160];
			const int rn = root_env.enumerate_raw_actions(raw, 160);
			for (int i = 0; i < rn; ++i) {
				const auto def = root_env.inspect_action(raw[i]);
				if (!def.safe_vs_up && !(up_att > 0 && (def.canceled > 0 || def.clear > 0) && !def.lethal_now)) continue;
				const bool already = std::any_of(result.roots.begin(), result.roots.end(),
					[&](const ActionStats& x) { return x.action == raw[i]; });
				if (already) continue;
				pw::TetrisEnv tmp = root_env;
				tmp.reset_search_path();
				tmp.step(raw[i]);
				const double ev = tmp.evaluate_fair(result.root_board, result.root_prior_rate);
				ActionStats rescue{};
				rescue.action = raw[i];
				rescue.visits = 1;
				rescue.belief.init_child(ev, 1.0, 0.25);
				rescue.ci = rescue.belief.ci95();
				rescue.all_dead = tmp.is_terminal();
				rescue.defense = def;
				result.roots.push_back(rescue);
			}
		}

		if (!result.roots.empty()) {
			const std::size_t min_rel = (std::max)(std::size_t{ 8 }, sum_visits / 12);
			std::sort(result.roots.begin(), result.roots.end(), [&](const ActionStats& a, const ActionStats& b) {
				// 1) 绝对禁止选择必然当步顶死自杀的走法
				if (a.defense.lethal_now != b.defense.lethal_now) return !a.defense.lethal_now;
				// 2) 绝对优先活子树，跳过全部子分支已证死的节点
				if (a.all_dead != b.all_dead) return !a.all_dead;
				// 3) 承受攻击时：确保生存（消行阻断上涨或吃满垃圾仍不顶出界）严格优先于会被顶出界的走法
				if (up_att > 0 && a.defense.safe_vs_up != b.defense.safe_vs_up) return a.defense.safe_vs_up;
				// 4) 若双方均无法单步彻底脱离致死威胁（对齐 main::prefer_select）：优先抵消攻击最多 / 消行阻断上涨者
				if (up_att > 0 && !a.defense.safe_vs_up && !b.defense.safe_vs_up) {
					if (a.defense.canceled != b.defense.canceled) return a.defense.canceled > b.defense.canceled;
					if (a.defense.attack != b.defense.attack) return a.defense.attack > b.defense.attack;
					if (a.defense.clear != b.defense.clear) return a.defense.clear > b.defense.clear;
					if (a.defense.post_roof != b.defense.post_roof) return a.defense.post_roof < b.defense.post_roof;
				}
				// 5) 同等生存保障下（不恐慌乱堵洁净井）：按可靠访问量 + 置信下界择优
				const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
				if (ra != rb) return ra;
				if (ra && rb) {
					const double la = a.ci.mean - 0.5 * a.ci.std_dev;
					const double lb = b.ci.mean - 0.5 * b.ci.std_dev;
					if (std::abs(la - lb) > 1e-9) return la > lb;
				}
				return a.visits > b.visits;
			});
			result.found = true;
			result.best = result.roots.front().action;
		}
		return result;
	}

private:
	// 非静态动态树状态：双 Arena 零堆分配 + 跨步 BFS 压缩继承
	struct DynamicTree {
		std::array<std::vector<TreeNode>, 2> arenas;
		std::vector<std::uint32_t> remap, bfs_old;
		int active = 0;
		std::size_t used = 0;
		bool has_tree = false;
		double prev_prior_rate = 0.0;

		std::vector<TreeNode>& arena() noexcept { return arenas[active]; }
		const std::vector<TreeNode>& arena() const noexcept { return arenas[active]; }

		void clear() noexcept {
			used = 0;
			has_tree = false;
			prev_prior_rate = 0.0;
		}

		std::uint32_t alloc() noexcept {
			auto& a = arena();
			const auto id = static_cast<std::uint32_t>(used++);
			a[id].reset();
			return id;
		}

		// 返回 {inherited_nodes, inherited_visits, inherited_max_depth}
		std::tuple<std::size_t, std::size_t, std::size_t> prepare_root(
			const pw::TetrisEnv& root_env, std::size_t extra_budget, double new_prior_rate) {
			const std::uint64_t target_key = root_env.inherit_key();

			if (has_tree && used > 0) {
				auto& src = arenas[active];
				// 情况 1：与上一步根节点完全一致（例如连续增量加时搜索）
				if (src[0].post_key == target_key) {
					if (src.size() < used + extra_budget + 2) src.resize(used + extra_budget + 2);
					const double shift = new_prior_rate - prev_prior_rate;
					std::size_t md = 0;
					for (std::size_t i = 0; i < used; ++i) {
						if (std::abs(shift) > 1e-9) src[i].belief.shift_mean(shift);
						md = (std::max)(md, src[i].depth);
					}
					src[0].terminal = root_env.is_terminal();
					prev_prior_rate = new_prior_rate;
					return { used, src[0].n, md };
				}

				// 情况 2：在上一步根节点的直接子节点中命中本步状态 -> BFS 紧凑迁移子树到备用 Arena
				std::uint32_t match = kInvalidNode;
				for (std::uint32_t cid = src[0].first_child; cid != kInvalidNode; cid = src[cid].next_sibling) {
					if (src[cid].post_key == target_key) { match = cid; break; }
				}
				if (match != kInvalidNode) {
					const std::size_t max_keep = (std::max)(extra_budget * 4, std::size_t{ 4096 });
					remap.assign(used, kInvalidNode);
					bfs_old.clear();
					bfs_old.push_back(match);
					remap[match] = 0;
					for (std::size_t qi = 0; qi < bfs_old.size() && bfs_old.size() < max_keep; ++qi) {
						const std::uint32_t u = bfs_old[qi];
						for (std::uint32_t c = src[u].first_child; c != kInvalidNode; c = src[c].next_sibling) {
							if (bfs_old.size() >= max_keep) break;
							remap[c] = static_cast<std::uint32_t>(bfs_old.size());
							bfs_old.push_back(c);
						}
					}

					const std::size_t kept = bfs_old.size();
					auto& dst = arenas[active ^ 1];
					if (dst.size() < kept + extra_budget + 2) dst.resize(kept + extra_budget + 2);

					const std::size_t base_depth = src[match].depth;
					const double edge_spike = src[match].edge_acc;
					const double shift = new_prior_rate - prev_prior_rate;
					const bool need_damp = (std::abs(edge_spike) > 1.0);
					std::size_t md = 0;
					for (std::size_t ni = 0; ni < kept; ++ni) {
						const std::uint32_t oi = bfs_old[ni];
						TreeNode& out = dst[ni];
						out = src[oi];
						out.depth = (ni == 0) ? 0 : (src[oi].depth - base_depth);
						out.parent = (ni == 0) ? kInvalidNode : remap[src[oi].parent];
						out.first_child = kInvalidNode;
						out.next_sibling = kInvalidNode;
						// 若刚执行的步产生大幅单步清行爆发，柔化旧观测权重避免历史爆发残留污染新根
						if (need_damp) out.belief.damp_obs(4.0);
						if (std::abs(shift) > 1e-9) out.belief.shift_mean(shift);
						// 重映射 cached_cids，保留已访问槽位、被截断槽位置空并归零 next_untried
						for (int k = 0; k < out.cached_count; ++k) {
							const std::uint32_t oc = out.cached_cids[k];
							out.cached_cids[k] = (oc != kInvalidNode && oc < used) ? remap[oc] : kInvalidNode;
						}
						out.next_untried = 0;
						md = (std::max)(md, out.depth);
					}
					// 按 BFS 顺序重建兄弟链表（保证所有保留父子链接 100% 有效）
					for (std::size_t ni = 1; ni < kept; ++ni) {
						const std::uint32_t p = dst[ni].parent;
						dst[ni].next_sibling = dst[p].first_child;
						dst[p].first_child = static_cast<std::uint32_t>(ni);
					}
					dst[0].action = TreeNode::Action{};
					dst[0].edge_acc = 0.0;
					dst[0].terminal = root_env.is_terminal();

					active ^= 1;
					used = kept;
					has_tree = true;
					prev_prior_rate = new_prior_rate;
					return { kept, dst[0].n, md };
				}
			}

			// 情况 3：未命中（新对局 / 收到外部垃圾行 / 跳步）-> 全新根节点
			auto& a = arenas[active];
			if (a.size() < extra_budget + 2) a.resize(extra_budget + 2);
			used = 0;
			const std::uint32_t rid = alloc();
			a[rid].belief.init_root();
			a[rid].terminal = root_env.is_terminal();
			a[rid].post_key = target_key;
			a[rid].edge_acc = 0.0;
			has_tree = true;
			prev_prior_rate = new_prior_rate;
			return { 0, 0, 0 };
		}
	};

	struct Worker {
		StaticSearchContext static_ctx{};
		pw::FastRNG rng{ 42 };
		DynamicTree dyn{};
		std::size_t max_depth = 0, root_expanded = 0, new_sims = 0;
		std::size_t inherited_nodes = 0, inherited_visits = 0, pruned_dead = 0;
		double last_root_board = 0.0, last_root_prior_rate = 0.0;
		std::vector<ActionStats> stats;

		// 死亡节点向上剪枝（参考 main 分支 prune_death_path）：
		// 当某父节点的全部候选动作均已展开且均为死亡节点时，将该父节点标记为必死并继续向上回溯剪枝
		void propagate_dead(std::uint32_t uid) noexcept {
			auto& arena = dyn.arena();
			while (uid != kInvalidNode) {
				TreeNode& u = arena[uid];
				if (u.dead) break;
				if (u.cached_key != 0ULL) {
					bool any_alive_or_untried = false;
					for (int i = 0; i < u.cached_count; ++i) {
						const std::uint32_t c = u.cached_cids[i];
						if (c == kInvalidNode || !arena[c].dead) {
							any_alive_or_untried = true;
							break;
						}
					}
					if (any_alive_or_untried) break;
				}
				else {
					if (u.first_child != kInvalidNode) break;
				}
				u.dead = true;
				u.terminal = true;
				++pruned_dead;
				uid = u.parent;
			}
		}

		std::uint32_t expand(std::uint32_t pid, pw::TetrisEnv& env,
			const pw::TetrisEnv::Action& act, double amu, double p, int cache_slot = -1) noexcept {
			const auto pre_def = env.inspect_action(act);
			env.step(act);
			auto& arena = dyn.arena();
			const std::uint32_t cid = dyn.alloc();
			TreeNode& ch = arena[cid];
			ch.action = act;
			ch.parent = pid;
			ch.depth = arena[pid].depth + 1;
			ch.terminal = env.is_terminal();
			ch.dead = ch.terminal;
			ch.safe_vs_up = !ch.dead && pre_def.safe_vs_up;
			ch.step_clear = static_cast<std::uint8_t>((std::min)(255, pre_def.clear));
			ch.step_canceled = static_cast<std::uint8_t>((std::min)(255, pre_def.canceled));
			ch.step_attack = static_cast<std::uint8_t>((std::min)(255, pre_def.attack));
			ch.post_key = env.inherit_key();
			ch.edge_acc = env.last_step_acc();
			ch.belief.init_child(amu, static_ctx.schedule.n0_child(p, arena[pid].n), arena[pid].belief.var_scale());
			ch.next_sibling = arena[pid].first_child;
			arena[pid].first_child = cid;
			if (cache_slot >= 0) arena[pid].cached_cids[cache_slot] = cid;
			if (ch.dead) {
				++pruned_dead;
				propagate_dead(pid);
			}
			return cid;
		}

		std::uint32_t select(std::uint32_t rid, pw::TetrisEnv& env, double p, double tau) noexcept {
			auto& arena = dyn.arena();
			std::uint32_t cur_id = rid;
			while (!arena[cur_id].terminal && !arena[cur_id].dead) {
				if (env.is_terminal()) {
					arena[cur_id].terminal = true;
					arena[cur_id].dead = true;
					++pruned_dead;
					propagate_dead(arena[cur_id].parent);
					return cur_id;
				}
				TreeNode& u = arena[cur_id];
				const std::uint64_t key = env.cache_key();
				const int cur_up = env.pending_garbage();
				const bool under_up = (cur_up > 0);
				const bool up_threat = under_up && (env.max_height() + cur_up >= env.spawn_y() - 1);

				// 快速路径：命中节点动作缓存（或首次进入该节点时建立缓存）
				if (u.cached_key == 0ULL) {
					const int n = env.fill_legal_actions_buf(u.cached_acts.data(), nullptr, TreeNode::kMaxCached);
					if (n == 0) {
						u.terminal = true;
						u.dead = true;
						++pruned_dead;
						propagate_dead(u.parent);
						return cur_id;
					}
					u.cached_key = key;
					u.cached_count = static_cast<std::uint8_t>(n);
					u.next_untried = 0;
					for (int i = 0; i < n; ++i) u.cached_cids[i] = kInvalidNode;
				}

				const double amu = u.belief.mean();
				if (u.cached_key == key) {
					// 100% O(1) 缓存命中路径：自动跳过已剪枝死亡子节点，承受攻击时优先聚焦生存路线
					std::uint32_t act_cids[TreeNode::kMaxCached];
					int nc = 0, expanded_total = 0;
					bool any_safe = false;
					std::size_t lv = 0;
					for (int i = 0; i < u.cached_count; ++i) {
						const std::uint32_t cid = u.cached_cids[i];
						if (cid != kInvalidNode) {
							++expanded_total;
							lv += arena[cid].n;
							if (!arena[cid].dead) {
								act_cids[nc++] = cid;
								if (arena[cid].safe_vs_up) any_safe = true;
							}
						}
					}
					while (u.next_untried < u.cached_count && u.cached_cids[u.next_untried] != kInvalidNode)
						++u.next_untried;
					const bool has_untried = (u.next_untried < u.cached_count);

					// 所有已展开子节点均已证死：若有未尝试动作则立刻扩展求生，否则将本节点剪枝并向上传播！
					if (nc == 0) {
						if (has_untried) {
							const int slot = u.next_untried++;
							return expand(cur_id, env, u.cached_acts[slot], amu, p, slot);
						}
						u.dead = true;
						u.terminal = true;
						++pruned_dead;
						propagate_dead(u.parent);
						return cur_id;
					}
					// 承受攻击且存在可生存子路线时，过滤掉会顶死/不安全的分支，把搜索预算集中到活路上
					if (under_up && any_safe) {
						int safe_nc = 0;
						for (int i = 0; i < nc; ++i) {
							if (arena[act_cids[i]].safe_vs_up) act_cids[safe_nc++] = act_cids[i];
						}
						if (safe_nc > 0) nc = safe_nc;
					}

					// 动态高空危急区(critical_height - 2 及以上)自动收窄渐进加宽（根层最多 8 支、深层最多 4 支），集中下钻 6~10 层规划干净下挖链！
					const bool high_alt = (env.max_height() >= env.critical_height() - 2);
					const std::size_t base_pw = static_ctx.schedule.pw_limit(lv);
					const std::size_t eff_pw = high_alt
						? (std::max)(std::size_t{ 2 }, (std::min)(base_pw / 2 + 1, u.depth == 0 ? std::size_t{ 8 } : std::size_t{ 4 }))
						: base_pw;
					const bool can_exp = has_untried && static_cast<std::size_t>(expanded_total) < eff_pw;

					if (rng.u01() < static_ctx.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
						if (can_exp) {
							const int slot = u.next_untried++;
							return expand(cur_id, env, u.cached_acts[slot], amu, p, slot);
						}
						const std::uint32_t rc = act_cids[rng() % static_cast<unsigned>(nc)];
						env.step(arena[rc].action);
						cur_id = rc;
						continue;
					}

					const double kap = static_ctx.schedule.kappa(p, lv);
					std::uint32_t best = act_cids[0];
					double best_score = -1e30;
					for (int i = 0; i < nc; ++i) {
						const TreeNode& ch = arena[act_cids[i]];
						const double lam = double(ch.n) / (double(ch.n) + kap);
						double sc = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
						// 承受攻击且高度承压时：搜索偏好向消行阻断上涨 / 抵消攻击的求生路线倾斜
						if (up_threat) {
							if (ch.step_clear > 0) sc += 0.45;
							sc += 0.25 * static_cast<double>(ch.step_canceled);
						}
						if (sc > best_score) { best_score = sc; best = act_cids[i]; }
					}
					if (can_exp) {
						pw::Belief<true> meta;
						meta.init_child(amu, static_ctx.schedule.n0_meta(p), u.belief.var_scale());
						const double meta_score = (1.0 / (1.0 + kap)) * meta.sample(rng, 1.0) + (1.0 - 1.0 / (1.0 + kap)) * amu;
						if (meta_score > best_score) {
							const int slot = u.next_untried++;
							return expand(cur_id, env, u.cached_acts[slot], amu, p, slot);
						}
					}
					env.step(arena[best].action);
					cur_id = best;
					continue;
				}

				// 开放环随机路径（深层未知块 / 垃圾行导致状态漂移）
				pw::TetrisEnv::Action legal[20];
				const int nl = env.fill_legal_actions_buf(legal, nullptr, 20);
				if (nl == 0) return cur_id;
				std::uint32_t act_cids[20];
				int nc = 0, first_untried = -1;
				bool any_safe = false;
				std::size_t lv = 0;
				std::uint32_t seen_mask = 0;
				for (std::uint32_t cid = u.first_child; cid != kInvalidNode; cid = arena[cid].next_sibling) {
					const auto& ca = arena[cid].action;
					for (int k = 0; k < nl; ++k) {
						if (!(seen_mask & (1U << k)) && legal[k] == ca) {
							seen_mask |= (1U << k);
							lv += arena[cid].n;
							if (!arena[cid].dead) {
								act_cids[nc++] = cid;
								if (arena[cid].safe_vs_up) any_safe = true;
							}
							break;
						}
					}
				}
				for (int k = 0; k < nl; ++k) if (!(seen_mask & (1U << k))) { first_untried = k; break; }

				if (nc == 0) {
					if (first_untried >= 0) return expand(cur_id, env, legal[first_untried], amu, p);
					return cur_id;
				}
				if (under_up && any_safe) {
					int safe_nc = 0;
					for (int i = 0; i < nc; ++i) {
						if (arena[act_cids[i]].safe_vs_up) act_cids[safe_nc++] = act_cids[i];
					}
					if (safe_nc > 0) nc = safe_nc;
				}
				const bool high_alt = (env.max_height() >= env.critical_height() - 2);
				const std::size_t base_pw = static_ctx.schedule.pw_limit(lv);
				const std::size_t eff_pw = high_alt
					? (std::max)(std::size_t{ 2 }, (std::min)(base_pw / 2 + 1, u.depth == 0 ? std::size_t{ 8 } : std::size_t{ 4 }))
					: base_pw;
				const bool can_exp = (first_untried >= 0) && static_cast<std::size_t>(nc) < eff_pw;
				if (rng.u01() < static_ctx.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
					if (can_exp) return expand(cur_id, env, legal[first_untried], amu, p);
					const std::uint32_t rc = act_cids[rng() % static_cast<unsigned>(nc)];
					env.step(arena[rc].action);
					cur_id = rc;
					continue;
				}
				const double kap = static_ctx.schedule.kappa(p, lv);
				std::uint32_t best = act_cids[0];
				double best_score = -1e30;
				for (int i = 0; i < nc; ++i) {
					const TreeNode& ch = arena[act_cids[i]];
					const double lam = double(ch.n) / (double(ch.n) + kap);
					double sc = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
					if (up_threat) {
						if (ch.step_clear > 0) sc += 0.45;
						sc += 0.25 * static_cast<double>(ch.step_canceled);
					}
					if (sc > best_score) { best_score = sc; best = act_cids[i]; }
				}
				if (can_exp) {
					pw::Belief<true> meta;
					meta.init_child(amu, static_ctx.schedule.n0_meta(p), u.belief.var_scale());
					const double meta_score = (1.0 / (1.0 + kap)) * meta.sample(rng, 1.0) + (1.0 - 1.0 / (1.0 + kap)) * amu;
					if (meta_score > best_score) return expand(cur_id, env, legal[first_untried], amu, p);
				}
				env.step(arena[best].action);
				cur_id = best;
			}
			return cur_id;
		}

		static double estimate_root_prior(const pw::TetrisEnv& base_env, double root_board) noexcept {
			if (base_env.is_terminal()) return 0.0;
			pw::TetrisEnv::Action top_acts[TreeNode::kMaxCached];
			const int n = base_env.fill_legal_actions_buf(top_acts, nullptr, TreeNode::kMaxCached);
			const int k_eval = (std::min)(n, 4);
			if (k_eval <= 0) return 0.0;
			double sum = 0.0;
			int alive_cnt = 0;
			for (int i = 0; i < k_eval; ++i) {
				pw::TetrisEnv tmp = base_env;
				tmp.step(top_acts[i]);
				if (tmp.is_terminal()) continue;
				const double gain = tmp.path_acc_score() + (tmp.leaf_board_score() - root_board);
				sum += gain / (1.0 + pw::kDepthFairHorizon);
				++alive_cnt;
			}
			if (alive_cnt <= 0) return -1.5;
			return std::clamp(sum / static_cast<double>(alive_cnt), -2.0, 2.5);
		}

		void run(const pw::TetrisEnv& root_env, std::size_t budget, std::chrono::steady_clock::time_point deadline) {
			pw::TetrisEnv base_env = root_env;
			base_env.reset_search_path();
			const double root_board = base_env.leaf_board_score();
			const double root_prior = estimate_root_prior(base_env, root_board);
			last_root_board = root_board;
			last_root_prior_rate = root_prior;

			const auto [inh_n, inh_v, inh_md] = dyn.prepare_root(base_env, budget, root_prior);
			inherited_nodes = inh_n;
			inherited_visits = inh_v;
			max_depth = inh_md;
			root_expanded = 0;
			new_sims = 0;
			pruned_dead = 0;
			auto& arena = dyn.arena();
			constexpr std::uint32_t rid = 0;

			for (std::size_t t = 0; t < budget; ++t) {
				if (arena[rid].dead) break; // 根节点已证明全军覆没时提前停止，不浪费算力
				if (t > 0 && (t & 31U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
				const double p = (budget <= 1) ? 0.0 : std::clamp(double(t) / double(budget), 0.0, 1.0 - 1e-6);
				pw::TetrisEnv sim = base_env;
				sim.set_seed(rng());
				const std::uint32_t lid = select(rid, sim, p, static_ctx.schedule.tau(p));
				max_depth = (std::max)(max_depth, arena[lid].depth);
				for (std::size_t s = 0; !sim.is_terminal() && s < static_ctx.rollout_max_depth; ++s)
					sim.step(sim.rollout_action(rng));
				// 双轨分离 + 跨深度公平评价：仅由路径累计 acc 与最终叶节点地形分决定，零中间盘面干扰
				const double r0 = sim.evaluate_fair(root_board, root_prior);
				for (std::uint32_t cid = lid; cid != kInvalidNode; cid = arena[cid].parent) {
					arena[cid].belief.update(r0);
					arena[cid].n += 1;
				}
				++new_sims;
			}
			stats.clear();
			for (std::uint32_t cid = arena[rid].first_child; cid != kInvalidNode; cid = arena[cid].next_sibling) {
				const TreeNode& ch = arena[cid];
				++root_expanded;
				stats.push_back(ActionStats{ ch.action, ch.n, ch.belief.ci95(), ch.belief, ch.dead, {} });
			}
			pw::detail::flush_tt_stats();
		}
	};

	std::vector<Worker> workers_;
};

// ============================================================================
//  TetrisDelegator —— 对外调度器（保留全部 common::Property 与接口）
// ============================================================================
export class TetrisDelegator {
public:
	struct GameState {
		int dySpawn = 0;
		int upAtt = 0;
		type_all_t<std::vector<Piece>> bag{};
		type_all_t<TetrisNode> cur{};
		type_all_t<TetrisMap> field{};
		bool canHold = true;
		Piece hold = Piece::None;
		bool b2b = false;
		std::size_t combo = 0;
		bool path_sd = false;
	};

	struct OutInfo {
		std::optional<TetrisNode> migrate, landpoint;
		std::string info;
		std::size_t nodeCounts = 0;
		std::vector<std::tuple<TetrisNode, bool>> candidates;
		int pathCost = 0;
	};

	struct Config {
		unsigned int thread_num = 1;
		std::size_t search_budget = 1600;
		std::size_t rollout_depth = 0;
		unsigned int search_seed = 20250501u;
		double pw_coef = 2.4;
		double n0_max = 8.0;
		const NNUEEngine* nnue = nullptr;
	};

private:
	Config cfg;
	std::unique_ptr<async::thread_pool> thread_pool;
	TreeContext searcher;
	std::optional<TetrisNode> best_land_;
	bool best_is_hold_ = false;
	std::vector<std::pair<TetrisNode, bool>> root_actions_;
	std::string search_info_;
	std::size_t search_sims_ = 0, search_expanded_ = 0, search_root_ = 0;
	int search_depth_ = 0;

	void bind_properties() {
		thread_num = common::Property<unsigned int&>{
			[this] { return cfg.thread_num; },
			[this](const unsigned int& v) { cfg.thread_num = v ? v : 1u; thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num); }
		};
		search_budget = common::Property<std::size_t&>{ [this] { return cfg.search_budget; }, [this](const std::size_t& v) { cfg.search_budget = v ? v : 1u; } };
		rollout_depth = common::Property<std::size_t&>{ [this] { return cfg.rollout_depth; }, [this](const std::size_t& v) { cfg.rollout_depth = v; } };
		search_seed = common::Property<unsigned int&>{ [this] { return cfg.search_seed; }, [this](const unsigned int& v) { cfg.search_seed = v; } };
		pw_coef = common::Property<double&>{ [this] { return cfg.pw_coef; }, [this](const double& v) { cfg.pw_coef = v <= 0.0 ? 1.0 : v; } };
		n0_max = common::Property<double&>{ [this] { return cfg.n0_max; }, [this](const double& v) { cfg.n0_max = v < 1.0 ? 1.0 : v; } };
		nnue = common::Property<const NNUEEngine*&>{ [this]() -> const NNUEEngine*& { return cfg.nnue; }, [this](const NNUEEngine* const& v) { cfg.nnue = v; } };
	}

	template <class F>
	void parallel_for(std::size_t n, F&& body) {
		const std::size_t workers = (std::min)(static_cast<std::size_t>(cfg.thread_num), n);
		if (workers <= 1 || !thread_pool) { for (std::size_t i = 0; i < n; ++i) body(i); return; }
		std::vector<std::future<void>> pending;
		pending.reserve(workers);
		for (std::size_t w = 0; w < workers; ++w) {
			const std::size_t b = n * w / workers, e = n * (w + 1) / workers;
			pending.push_back(thread_pool->enqueue([&body, b, e]() { for (std::size_t i = b; i < e; ++i) body(i); }));
		}
		for (auto& f : pending) f.get();
	}

public:
	common::Property<unsigned int&> thread_num;
	common::Property<std::size_t&> search_budget, rollout_depth;
	common::Property<unsigned int&> search_seed;
	common::Property<double&> pw_coef, n0_max;
	common::Property<const NNUEEngine*&> nnue;

	explicit TetrisDelegator(const Config& _cfg) : cfg(_cfg) {
		if (!cfg.thread_num) cfg.thread_num = 1u;
		thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
		bind_properties();
	}
	TetrisDelegator() = delete;
	TetrisDelegator(const TetrisDelegator&) = delete;
	TetrisDelegator& operator=(const TetrisDelegator&) = delete;
	TetrisDelegator(TetrisDelegator&& p) noexcept
		: cfg(p.cfg), thread_pool(std::move(p.thread_pool)), searcher(std::move(p.searcher)),
		  best_land_(std::move(p.best_land_)), best_is_hold_(p.best_is_hold_), root_actions_(std::move(p.root_actions_)),
		  search_info_(std::move(p.search_info_)), search_sims_(p.search_sims_), search_expanded_(p.search_expanded_),
		  search_root_(p.search_root_), search_depth_(p.search_depth_) {
		if (!thread_pool) thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
		bind_properties();
	}
	TetrisDelegator& operator=(TetrisDelegator&& p) noexcept {
		if (this != &p) {
			cfg = p.cfg; thread_pool = std::move(p.thread_pool); searcher = std::move(p.searcher);
			best_land_ = std::move(p.best_land_); best_is_hold_ = p.best_is_hold_; root_actions_ = std::move(p.root_actions_);
			search_info_ = std::move(p.search_info_); search_sims_ = p.search_sims_; search_expanded_ = p.search_expanded_;
			search_root_ = p.search_root_; search_depth_ = p.search_depth_;
			if (!thread_pool) thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
			bind_properties();
		}
		return *this;
	}

	static TetrisDelegator launch(const Config& cfg = { .thread_num = 1u }) { return TetrisDelegator{ cfg }; }

	void run(const GameState& state, int limitTime, bool = false) {
		const TetrisMap& field = state.field();
		const TetrisNode& start = state.cur();
		std::vector<Piece> known(state.bag().begin(), state.bag().end());
		if (known.size() > 6) known.resize(6);
		pw::TetrisEnv env(field, start.type, state.hold, state.canHold, known,
			state.upAtt, state.b2b ? 1 : 0, static_cast<int>(state.combo), state.dySpawn, cfg.search_seed, cfg.nnue);

		TreeContext::Config sc{ cfg.search_budget, cfg.rollout_depth, cfg.search_seed, {} };
		sc.schedule.pw_coef = cfg.pw_coef;
		sc.schedule.n0_max = cfg.n0_max;
		const auto t0 = std::chrono::steady_clock::now();
		auto result = searcher.search(env, sc, [this](std::size_t n, auto&& fn) { parallel_for(n, fn); },
			cfg.thread_num, t0 + std::chrono::milliseconds((std::max)(0, limitTime)));
		const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

		best_land_.reset(); best_is_hold_ = false; root_actions_.clear();
		if (result.found) {
			best_land_ = result.best.land; best_is_hold_ = result.best.use_hold;
			root_actions_.reserve(result.roots.size());
			for (const auto& st : result.roots) root_actions_.emplace_back(st.action.land, st.action.use_hold);
		}
		search_sims_ = result.sims; search_expanded_ = result.expanded;
		search_root_ = result.root_expanded; search_depth_ = static_cast<int>(result.max_depth);
		search_info_ = std::format("hbts sims={} inh={}/{} expanded={} root={} depth={} t={}ms",
			result.sims, result.inherited_nodes, result.inherited_visits, result.expanded, result.root_expanded, result.max_depth, elapsed);
	}

	void reset_tree() noexcept { searcher.reset(); }

	[[nodiscard]] std::size_t last_root_actions() const noexcept { return root_actions_.size(); }
	[[nodiscard]] std::size_t last_sims() const noexcept { return search_sims_; }
	[[nodiscard]] std::size_t last_expanded() const noexcept { return search_expanded_; }

	std::optional<std::vector<Oper>> suggest(const GameState& state, OutInfo& out) {
		out.candidates.clear();
		out.nodeCounts = search_expanded_;
		out.info = search_info_;
		if (!best_land_) { out.landpoint.reset(); return std::nullopt; }
		out.candidates.reserve(root_actions_.size());
		for (const auto& [land, uh] : root_actions_) out.candidates.emplace_back(land, uh);

		const auto t0 = std::chrono::steady_clock::now();
		std::vector<Oper> path;
		if (!best_is_hold_) {
			out.migrate = state.cur();
			out.landpoint = *best_land_;
			path = Search::make_path(state.cur(), *best_land_, state.field(), state.path_sd);
		}
		else {
			const auto holdNode = TetrisNode::spawn(state.hold != Piece::None ? state.hold : state.bag()[0], &state.field(), state.dySpawn);
			out.migrate = holdNode;
			out.landpoint = *best_land_;
			path = Search::make_path(holdNode, *best_land_, state.field(), state.path_sd);
			path.insert(path.begin(), Oper::Hold);
		}
		out.pathCost = static_cast<int>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
		if (path.empty()) return std::nullopt;
		return path;
	}
};
