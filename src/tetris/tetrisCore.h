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
	static std::vector<TetrisNode> search(const TetrisNode& first, const TetrisMap& map, bool can180 = true) {
		TetrisNode buf[128];
		const int n = movegen::enumerate(map, first, buf, 128, can180);
		return std::vector<TetrisNode>(buf, buf + n);
	}

	static std::vector<Oper> make_path(const TetrisNode& startNode, const TetrisNode& landPoint,
		const TetrisMap& map, bool NoSoftToBottom = false, bool can180 = true) {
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
			if (can180) try_push(TetrisNode::rotate180(cur.node, map), Oper::Rot180, true, 1);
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
	double mu0 = 0.0, n0 = 0.0, var0 = 900.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;

	void init_root() noexcept { mu0 = Cont ? 0.0 : 0.5; n0 = Cont ? 0.0 : 2.0; var0 = Cont ? 900.0 : 1.0; obs_n = obs_sum = obs_m2 = 0.0; }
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
		const double emp = (var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + gap) / (std::max)(1.0, a - 1.0);
		return (std::max)(emp, 0.25 * var0);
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
	double omega = 0.65, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
	double n0_min = 1.0, n0_max = 4.0, child_n0_cap = 2.0, pw_coef = 2.0, pw_pow = 0.42;
	double anytime_eps_coef = 0.25;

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
	std::size_t pw_limit_for(std::size_t n, std::size_t depth) const noexcept {
		if (depth == 0) {
			return (std::min)(std::size_t{ 14 }, (std::max)(std::size_t{ 4 },
				static_cast<std::size_t>(std::ceil(1.55 * std::pow(n + 1.0, 0.36)))));
		}
		if (depth == 1) {
			return (std::min)(std::size_t{ 8 }, (std::max)(std::size_t{ 2 },
				static_cast<std::size_t>(std::ceil(1.25 * std::pow(n + 1.0, 0.33)))));
		}
		if (depth == 2) {
			return (std::min)(std::size_t{ 6 }, (std::max)(std::size_t{ 2 },
				static_cast<std::size_t>(std::ceil(1.10 * std::pow(n + 1.0, 0.30)))));
		}
		return (std::min)(std::size_t{ 4 }, (std::max)(std::size_t{ 2 },
			static_cast<std::size_t>(std::ceil(1.00 * std::pow(n + 1.0, 0.28)))));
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
//  双轨分离评分 + 跨深度公平化（Bellman 相对价值势能整形，严格解耦 acc 与叶盘面）
//    1) acc        : 路径累计动作分（仅记录消行/TSpin/Tetris/PC/Combo/B2B/攻击/消垃圾/浪费T&I）
//    2) leaf_board : 最终叶节点纯地形分（仅在叶节点评估一次，绝不累加中间盘面！）
//    3) 跨深度公平化: V_fair(d) = mu_ref + acc_d + (Phi(leaf) - Phi(root)) - d * mu_ref
//       - 根盘面零点无关：Phi(leaf) - Phi(root) 抵消所有中间盘面与绝对基线偏移
//       - 稳态深度严格不变：acc_d = d * mu_ref 且 Phi(leaf) == Phi(root) 时，d=1/3/5/7 严格相等
//       - 无 1/d 稀释效应：深层真实 TSD/TST/DT 兑现不再随深度被除小，浅层造洞失误也不会随深度被稀释！
// ============================================================================
export struct DualEval {
	double acc = 0.0;        // 类型 1：路径累计动作分（/100 尺度）
	double leaf_board = 0.0; // 类型 2：最终叶节点纯地形分（/100 尺度）
};

export inline constexpr double kDepthFairHorizon = 2.2;

export [[nodiscard]] inline double fair_node_score(
	double acc, double leaf_board, double root_board, int depth,
	double prior_rate = 0.0, double /*horizon_smooth*/ = kDepthFairHorizon) noexcept {
	const double d = static_cast<double>((std::max)(1, depth));
	return prior_rate + acc + (leaf_board - root_board) - d * prior_rate;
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
		int dy_spawn, std::uint64_t seed, const NNUEEngine* nnue = nullptr,
		bool messy_garbage = false, bool leaf_only_nnue = false, bool can180 = true) noexcept
		: map_(map), cur_(cur), hold_(hold), can_hold_(can_hold), messy_(messy_garbage),
		  leaf_only_nnue_(leaf_only_nnue), can180_(can180),
		  full_nnue_(nnue && nnue->is_ready() ? nnue : nullptr),
		  dy_spawn_(dy_spawn), weights_(Weights::for_board(map.height, dy_spawn)),
		  rng_(seed), up_att_((std::max)(0, up_att)), b2b_(b2b), combo_(combo) {
		known_len_ = static_cast<std::uint8_t>((std::min)(known_next.size(), std::size_t{ 8 }));
		for (std::uint8_t i = 0; i < known_len_; ++i) known_[i] = known_next[i];
		q_det_mask_ = 0U;
		for (int i = 0; i < 5; ++i) {
			const bool det = (known_i_ < known_len_);
			q_[i] = draw();
			if (det) q_det_mask_ |= static_cast<std::uint8_t>(1U << i);
		}
		check_top_out();
		nnue_refresh();
	}

	[[nodiscard]] bool is_terminal() const noexcept { return top_out_; }
	[[nodiscard]] int current_player() const noexcept { return 0; }
	void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
	void copy_sim_from(const TetrisEnv& src) noexcept {
		map_ = src.map_;
		cur_ = src.cur_;
		hold_ = src.hold_;
		can_hold_ = src.can_hold_;
		top_out_ = src.top_out_;
		dead_from_rise_ = src.dead_from_rise_;
		messy_ = src.messy_;
		prev_had_compound_ = src.prev_had_compound_;
		leaf_only_nnue_ = src.leaf_only_nnue_;
		can180_ = src.can180_;
		stochastic_path_ = src.stochastic_path_;
		virtual_garbage_ = src.virtual_garbage_;
		full_nnue_ = src.full_nnue_;
		nnue_dirty_ = (full_nnue_ != nullptr);
		nnue_meta_ = src.nnue_meta_;
		bag_mask_ = src.bag_mask_;
		known_len_ = src.known_len_;
		known_i_ = src.known_i_;
		q_det_mask_ = src.q_det_mask_;
		det_horizon_ = src.det_horizon_;
		dy_spawn_ = src.dy_spawn_;
		up_att_ = src.up_att_;
		risen_garb_ = src.risen_garb_;
		b2b_ = src.b2b_;
		combo_ = src.combo_;
		last_gcol_ = src.last_gcol_;
		weights_ = src.weights_;
		known_ = src.known_;
		q_ = src.q_;
		rng_ = src.rng_;
		acc_eval_ = src.acc_eval_;
		search_acc_ = src.search_acc_;
		last_step_acc_ = src.last_step_acc_;
		search_depth_ = src.search_depth_;
		dry_streak_ = src.dry_streak_;
		path_attack_ = src.path_attack_;
		path_start_holes_ = src.path_start_holes_;
		path_start_mh_ = src.path_start_mh_;
		pieces_ = src.pieces_;
		lines_ = src.lines_;
		total_attack_ = src.total_attack_;
		b2b_attack_ = src.b2b_attack_;
		total_sent_ = src.total_sent_;
		total_canceled_ = src.total_canceled_;
		single_ = src.single_;
		double_ = src.double_;
		triple_ = src.triple_;
		tetrises_ = src.tetrises_;
		t1_ = src.t1_;
		t2_ = src.t2_;
		t3_ = src.t3_;
		t_mini_ = src.t_mini_;
		waste_t_ = src.waste_t_;
		waste_i_ = src.waste_i_;
		compound_tslots_ = src.compound_tslots_;
		burned_cells_ = src.burned_cells_;
		last_burned_ = src.last_burned_;
		last_rise_ = src.last_rise_;
		pc_count_ = src.pc_count_;
		b2b_hits_ = src.b2b_hits_;
		mcmb_ = src.mcmb_;
		max_attack_ = src.max_attack_;
	}
	void enable_virtual_garbage() noexcept { virtual_garbage_ = true; }
	// 同步外部确定性 7-Bag 6 块预览队列（供 1v1 竞技场与 MisaMino 精确对齐 maxDepth=6）
	void sync_preview(std::span<const Piece> next_pieces) noexcept {
		known_len_ = 0;
		known_i_ = 0;
		q_det_mask_ = 0U;
		const std::size_t n = next_pieces.size();
		for (int i = 0; i < 5; ++i) {
			if (static_cast<std::size_t>(i) < n && next_pieces[static_cast<std::size_t>(i)] != Piece::None) {
				q_[i] = next_pieces[static_cast<std::size_t>(i)];
				q_det_mask_ |= static_cast<std::uint8_t>(1U << i);
			}
			else {
				q_[i] = draw();
			}
		}
		for (std::size_t i = 5; i < n && known_len_ < 8; ++i) {
			if (next_pieces[i] != Piece::None) known_[known_len_++] = next_pieces[i];
		}
		det_horizon_ = static_cast<std::uint8_t>((std::min)(7, 6 + static_cast<int>(known_len_)));
	}
	[[nodiscard]] const TetrisMap& board_map() const noexcept { return map_; }
	[[nodiscard]] int b2b_count() const noexcept { return b2b_; }
	[[nodiscard]] int combo_count() const noexcept { return combo_; }
	[[nodiscard]] bool can_hold_now() const noexcept { return can_hold_; }
	[[nodiscard]] std::array<Piece, 5> preview_pieces() const noexcept { return q_; }
	[[nodiscard]] Piece current_piece() const noexcept { return cur_; }
	[[nodiscard]] Piece hold_piece() const noexcept { return hold_; }
	[[nodiscard]] Piece next_piece() const noexcept { return q_[0]; }
	[[nodiscard]] bool has_nnue() const noexcept { return full_nnue_ != nullptr; }

	// 节点动作缓存校验键：仅锚定确定性可见物理上下文（绝不混入深层随机 q_[1] 导致缓存雪崩！）
	[[nodiscard]] std::uint64_t cache_key() const noexcept {
		const Piece q0_det = (q_det_mask_ & 1U) ? q_[0] : Piece::None;
		const std::uint64_t ctx = (static_cast<std::uint64_t>(static_cast<int>(cur_) + 2) << 0)
			| (static_cast<std::uint64_t>(static_cast<int>(hold_) + 2) << 4)
			| (static_cast<std::uint64_t>(static_cast<int>(q0_det) + 2) << 8)
			| (static_cast<std::uint64_t>(can_hold_ ? 1 : 0) << 12)
			| (static_cast<std::uint64_t>(b2b_ > 0 ? 1 : 0) << 13)
			| (static_cast<std::uint64_t>((std::min)(15, combo_)) << 14)
			| (static_cast<std::uint64_t>((std::min)(63, up_att_)) << 18)
			| (static_cast<std::uint64_t>((std::min)(31, risen_garb_)) << 24)
			| (static_cast<std::uint64_t>((std::min)(15, dry_streak_)) << 29);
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
			| (static_cast<std::uint64_t>((std::min)(15, dry_streak_)) << 28)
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

	// 零堆分配两阶段评估筛选：Stage A 纯启发初筛全部 ~60 落点 -> Stage B 深度感知 Residual NNUE 重排
	int fill_legal_actions_buf(Action* out, double* out_scores, int cap, std::uint32_t* out_meta = nullptr,
		bool force_heuristic = false, int node_depth = 0, float* out_pol_bonus = nullptr) const noexcept {
		g_legal_calls.fetch_add(1, std::memory_order_relaxed);
		if (top_out_ || cap <= 0) return 0;

		Action raw[160];
		int rn = 0;
		auto add_for = [&](Piece p, bool uh) {
			if (p == Piece::None) return;
			const auto first = TetrisNode::spawn(p, &map_, dy_spawn_);
			TetrisNode buf[80];
			const int n = movegen::enumerate(map_, first, buf, 80, can180_);
			for (int i = 0; i < n && rn < 160; ++i) raw[rn++] = Action{ buf[i], uh };
		};
		add_for(cur_, false);
		if (can_hold_) {
			const Piece sw = (hold_ == Piece::None) ? q_[0] : hold_;
			if (sw != Piece::None && sw != cur_) add_for(sw, true);
		}
		if (rn == 0) return 0;

		struct SA { Action a; double v; float pol_bonus; bool must_keep; bool soft_keep; bool quiet_setup; bool lethal; bool safe_up; int canceled; int clear; int attack; };
		auto pack_meta = [](const SA& s) noexcept -> std::uint32_t {
			return (s.safe_up ? 1U : 0U)
				| ((static_cast<std::uint32_t>(std::clamp(s.clear, 0, 255))) << 8)
				| ((static_cast<std::uint32_t>(std::clamp(s.canceled, 0, 255))) << 16)
				| ((static_cast<std::uint32_t>(std::clamp(s.attack, 0, 255))) << 24);
		};
		SA scored[160];
		const bool check_ts = (cur_ == Piece::T || hold_ == Piece::T || q_[0] == Piece::T || q_[1] == Piece::T);
		const bool check_pc = (map_.roof <= 4 && up_att_ == 0);
		const bool under_up = (up_att_ > 0);
		const int spawn_lim = spawn_y();
		const bool high_up_danger = under_up && (map_.roof + up_att_ >= spawn_lim - 1);
		const bool use_full_nn = (!force_heuristic && full_nnue_ != nullptr && !leaf_only_nnue_ && node_depth <= 4);
		const int max_ts_iters = (node_depth == 0) ? 2 : 1;
		const auto pre_hs = detail::compute_fast_hole_stats(map_);
		const int pre_roof_h = pre_hs.roof_holes, pre_raw_h = pre_hs.raw_holes, pre_top_blk = pre_hs.top_hole_blk;
		// 预先提取 uh=0/1 两种出块队列上下文，消除循环内 60× 重复调用 next_preview_after()
		Piece pre_nh_p[2]{}, pre_ncur_p[2]{};
		std::array<Piece, 5> pre_nq_p[2]{};
		for (int uh = 0; uh < 2; ++uh) pre_nq_p[uh] = next_preview_after(uh != 0, pre_nh_p[uh], pre_ncur_p[uh]);

		const bool use_eval_tt = (node_depth <= 1);
		// Stage A：全部 ~60 合法落点纯高速 2D 启发初筛（零 NNUE 开销！）
		int alive_cnt = 0;
		for (int i = 0; i < rn; ++i) {
			MoveDefenseInfo def{};
			const int uh = raw[i].use_hold ? 1 : 0;
			const auto [v, sp, is_tspin_clear] = eval_action_preview_ex(raw[i], check_ts, check_pc, &def, nullptr, false,
				pre_roof_h, pre_raw_h, max_ts_iters, pre_nh_p[uh], pre_ncur_p[uh], &pre_nq_p[uh], use_eval_tt, pre_top_blk);
			const bool survival_keep = is_tspin_clear
				|| (def.clear >= 4 && !def.lethal_now)
				|| (def.attack >= 4 && !def.lethal_now)
				|| (combo_ >= 1 && def.clear > 0 && !def.lethal_now)
				|| (check_pc && sp && !def.lethal_now)
				|| (high_up_danger && !def.lethal_now && (def.clear > 0 || def.canceled > 0));
			const bool quiet_setup = !def.lethal_now && def.clear == 0 && (raw[i].use_hold || sp);
			scored[i] = { raw[i], v, 0.0f, survival_keep, sp || (under_up && def.clear > 0), quiet_setup, def.lethal_now, def.safe_vs_up, def.canceled, def.clear, def.attack };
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

		// 选出 <= 32 决赛候选（root <= 32；depth 1..2 <= 14；depth >= 3 <= 10 以保留 ZZZ 多步构筑落点供 NNUE 精排！）
		const int max_pick = (node_depth == 0) ? 32 : ((node_depth <= 2) ? 14 : 10);
		SA picked[32];
		int keep_n = 0;
		if (eff_n <= max_pick) {
			for (int i = 0; i < eff_n; ++i) picked[keep_n++] = scored[i];
		}
		else {
			bool taken[160]{};
			int mk_idx[160], mk_n = 0;
			for (int i = 0; i < eff_n; ++i) if (scored[i].must_keep) mk_idx[mk_n++] = i;
			std::sort(mk_idx, mk_idx + mk_n, [&](int a, int b) { return sa_better(scored[a], scored[b]); });
			const int mk_cap = (node_depth >= 3) ? 4 : 8;
			for (int i = 0; i < mk_n && keep_n < mk_cap; ++i) {
				picked[keep_n++] = scored[mk_idx[i]];
				taken[mk_idx[i]] = true;
			}
			int rem_idx[160], rem_n = 0;
			for (int i = 0; i < eff_n; ++i) if (!taken[i]) rem_idx[rem_n++] = i;
			const int top_k = (std::min)((node_depth == 0) ? 20 : ((node_depth <= 2) ? 12 : 8), rem_n);
			std::partial_sort(rem_idx, rem_idx + top_k, rem_idx + rem_n,
				[&](int a, int b) { return sa_better(scored[a], scored[b]); });
			for (int i = 0; i < top_k && keep_n < max_pick; ++i) picked[keep_n++] = scored[rem_idx[i]];
			const int ex_cap = (node_depth <= 1) ? 6 : 4;
			for (int i = top_k, ex = 0; i < rem_n && ex < ex_cap && keep_n < max_pick; ++i) {
				if (scored[rem_idx[i]].soft_keep || (node_depth <= 1 && scored[rem_idx[i]].quiet_setup)) {
					picked[keep_n++] = scored[rem_idx[i]];
					++ex;
				}
			}
		}

		// Stage B：深度感知 NNUE 策略主导重排（root <= 28; d1 <= 14; d2 <= 10; d3 <= 8; d4 <= 6）
		if (use_full_nn && keep_n > 0) {
			const int stage_b_cap = (node_depth == 0) ? 28 : ((node_depth == 1) ? 14 : ((node_depth == 2) ? 10 : ((node_depth == 3) ? 8 : 6)));
			if (keep_n > stage_b_cap) {
				std::sort(picked, picked + keep_n, sa_better);
				keep_n = stage_b_cap;
			}
			ensure_nnue_acc();
			NNUEAcc pre_acc[2]{};
			std::uint8_t pre_ncur[2]{}, pre_nh[2]{}, pre_nq[2][5]{};
			bool pre_ready[2]{ false, false };
			double pols[32]{}, vals[32]{};
			int eff_mhs[32]{};
			double sum_pol = 0.0, sum_val = 0.0, sum_heur = 0.0;
			for (int i = 0; i < keep_n; ++i) {
				const int uh = picked[i].a.use_hold ? 1 : 0;
				if (!pre_ready[uh]) {
					pre_ncur[uh] = nnue_piece(pre_ncur_p[uh]);
					pre_nh[uh] = nnue_piece(pre_nh_p[uh]);
					for (int j = 0; j < 5; ++j) pre_nq[uh][j] = nnue_piece(pre_nq_p[uh][j]);
					full_nnue_->copy_acc(pre_acc[uh], nnue_acc_);
					full_nnue_->add_queue_ctx(pre_acc[uh], pre_ncur[uh], pre_nh[uh], pre_nq[uh]);
					pre_ready[uh] = true;
				}
				const auto out = eval_nnue_delta(picked[i].a, pre_acc[uh], pre_ncur[uh], pre_nh[uh], pre_nq[uh], eff_mhs[i]);
				pols[i] = static_cast<double>(out.policy_logit);
				vals[i] = static_cast<double>(out.value);
				sum_pol += pols[i];
				sum_val += vals[i];
				sum_heur += picked[i].v;
			}
			const double inv_k = 1.0 / static_cast<double>(keep_n);
			const double mean_pol = sum_pol * inv_k;
			const double mean_val = sum_val * inv_k;
			const double mean_heur = sum_heur * inv_k;
			for (int i = 0; i < keep_n; ++i) {
				const double rel_heur = std::clamp((picked[i].v - mean_heur) * 0.25, -4.0, 4.0);
				const double rel_pol = std::clamp(pols[i] - mean_pol, -4.5, 4.5);
				const double rel_val = std::clamp((vals[i] - mean_val) * 2.5, -3.0, 3.0);
				const double w_nn = (eff_mhs[i] >= weights_.critical_height + 1) ? 0.50 : 1.0;
				picked[i].v = (1.0 - 0.55 * w_nn) * rel_heur + w_nn * (1.65 * rel_pol + 0.50 * rel_val);
				picked[i].pol_bonus = static_cast<float>(w_nn * std::clamp(0.15 * rel_pol, -0.50, 0.50));
			}
		}

		std::sort(picked, picked + keep_n, sa_better);
		keep_n = (std::min)(keep_n, cap);
		for (int i = 0; i < keep_n; ++i) {
			out[i] = picked[i].a;
			if (out_scores) out_scores[i] = picked[i].v;
			if (out_meta) out_meta[i] = pack_meta(picked[i]);
			if (out_pol_bonus) out_pol_bonus[i] = picked[i].pol_bonus;
		}
		g_legal_actions.fetch_add(static_cast<std::uint64_t>(keep_n), std::memory_order_relaxed);
		return keep_n;
	}

	int fill_heuristic_actions_buf(Action* out, double* out_scores, int cap) const noexcept {
		return fill_legal_actions_buf(out, out_scores, cap, nullptr, true);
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

	int step_and_get_sent(const Action& act, bool track_compound = true) noexcept {
		if (top_out_) return 0;
		const int pre_b2b = b2b_, pre_combo = combo_, pre_pend = up_att_;

		if (act.use_hold) {
			if (hold_ == Piece::None) { hold_ = cur_; shift_q(); cur_ = q_[0]; shift_q(); }
			else { hold_ = cur_; cur_ = q_[0]; shift_q(); }
		}
		else {
			cur_ = q_[0]; shift_q();
		}

		// 记录落子影响行（仅真实对局非虚拟树步骤立即更新 NNUE，搜索树内惰性延迟至真正求值！）
		int touched[4]{ -1, -1, -1, -1 }, tn = 0;
		if (full_nnue_ && !virtual_garbage_) {
			for (const auto& pt : act.land.data().points) {
				const int gy = act.land.y + pt.y;
				if (static_cast<unsigned>(gy) < kVisibleH) {
					bool seen = false;
					for (int k = 0; k < tn; ++k) if (touched[k] == gy) seen = true;
					if (!seen) touched[tn++] = gy;
				}
			}
		}

		std::uint64_t pre_cols[kWidth];
		int pre_top[kWidth];
		for (int x = 0; x < kWidth; ++x) { pre_cols[x] = map_.data[x]; pre_top[x] = map_.top[x]; }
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

		// 上升沿检测复合 T-Slot 构筑（仅真实落子统计，绝不在 MCTS 内部模拟热路径白算 3 轮 scan_tslots！）
		if (track_compound) {
			const bool has_comp = (map_.roof < kVisibleH) && (scan_tslots(map_, 3).compound > 0);
			if (has_comp && !prev_had_compound_) ++compound_tslots_;
			prev_had_compound_ = has_comp;
		}

		bool rose = false;
		int rose_lines = 0;
		if (clear == 0 && up_att_ > 0) {
			const int rise = (std::min)(8, up_att_);
			up_att_ -= rise;
			rose = true;
			rose_lines = rise;
			if (virtual_garbage_) {
				// 搜索内虚拟垃圾高度模型：不伪造虚假随机洞列，保持 100% cache_key 确定性命中并精确叠加有效高度！
				risen_garb_ += rise;
			}
			else {
				apply_garbage(rise);
				stochastic_path_ = true;
			}
		}
		last_rise_ = rose_lines;

		nnue_meta_ = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
			| ((static_cast<unsigned>(spin) & 3U) << 3) | (act.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
		const int mh = map_.roof + risen_garb_;
		if (mh >= kVisibleH + 4 || (risen_garb_ > 0 && (mh >= kVisibleH + 1 || spawn_roof() + risen_garb_ >= spawn_y())))
			top_out_ = true;

		if (full_nnue_) {
			if (virtual_garbage_) {
				nnue_dirty_ = true;
			}
			else if (clear == 0 && !rose) {
				ensure_nnue_acc();
				for (int k = 0; k < tn; ++k) {
					const int r = touched[k];
					const std::uint16_t nm = static_cast<std::uint16_t>(map_.row(r) & 0x3FFU);
					full_nnue_->apply_row_delta(nnue_acc_, r, nnue_rows_[r], nm);
					nnue_rows_[r] = nm;
				}
			}
			else nnue_refresh();
		}

		int pre_roof_h = -1, pre_raw_h = -1, pre_top_blk = -1;
		int post_roof_h = 0, post_raw_h = 0, post_self_h = 0, post_top_blk = 0;
		if (clear > 0) {
			pre_roof_h = 0; pre_raw_h = 0; pre_top_blk = 0;
			int top_hy = -1;
			for (int x = 0; x < kWidth; ++x) {
				if (pre_top[x] <= 1) continue;
				const std::uint64_t col = pre_cols[x];
				const std::uint64_t empty = (~col) & ((1ULL << pre_top[x]) - 1ULL);
				if (!empty) continue;
				pre_raw_h += std::popcount(empty);
				const std::uint64_t rh = empty & (col >> 1);
				if (rh) {
					pre_roof_h += std::popcount(rh);
					const int hy = 63 - std::countl_zero(rh);
					const int blk = pre_top[x] - 1 - hy;
					if (hy > top_hy) { top_hy = hy; pre_top_blk = blk; }
					else if (hy == top_hy && blk < pre_top_blk) { pre_top_blk = blk; }
				}
			}
			const auto post_hs = detail::compute_fast_hole_stats(map_);
			post_roof_h = post_hs.roof_holes;
			post_raw_h = post_hs.raw_holes;
			post_self_h = post_hs.self_holes;
			post_top_blk = post_hs.top_hole_blk;
		}
		const int post_cd = ((sent >= 2 && mh >= 11) || (spin == 2 && clear >= 2))
			? compute_clear_dist_raw(map_.data, map_.top, map_.roof, nnue_piece(cur_), nnue_piece(hold_))
			: 1;
		double step_acc = evaluate_action(act.land, act.use_hold, clear,
			pre_b2b > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, pre_pend, mh, weights_, burned,
			post_roof_h, rose_lines, post_raw_h, post_self_h, pre_roof_h, pre_raw_h, pre_top_blk, post_top_blk, post_cd);
		// 轻微正收益时间折扣（连击续爆 >=2 豁免折扣，常规非连击保留快节奏压迫）
		if (step_acc > 0.0 && search_depth_ > 0 && st.combo < 2) {
			static constexpr double kDisc[10] = { 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
			step_acc *= kDisc[(std::min)(9, search_depth_)];
		}
		acc_eval_ += step_acc;
		last_step_acc_ = step_acc / 100.0;
		search_acc_ += last_step_acc_;
		path_attack_ += st.attack;
		dry_streak_ = (st.attack > 0) ? 0 : (dry_streak_ + 1);
		++search_depth_;
		if (search_depth_ > static_cast<int>(det_horizon_)) stochastic_path_ = true;
		b2b_ = st.b2b;
		combo_ = st.combo;
		mcmb_ = (std::max)(mcmb_, static_cast<std::size_t>(st.combo));
		max_attack_ = (std::max)(max_attack_, static_cast<std::size_t>(st.attack));
		++pieces_;
		check_top_out();
		if (top_out_ && rose) dead_from_rise_ = true;
		return sent;
	}

	void step(const Action& act) noexcept { (void)step_and_get_sent(act, false); }

	// 搜索开始前清零路径累计动作分与搜索深度（保留跨真实步的 dry_streak_ 以根治视界拖延！）
	void reset_search_path() noexcept {
		search_acc_ = 0.0;
		last_step_acc_ = 0.0;
		search_depth_ = 0;
		path_attack_ = 0;
		path_start_holes_ = holes();
		path_start_mh_ = map_.roof + risen_garb_;
		stochastic_path_ = false;
		q_det_mask_ = 0x1FU;
		const int rem_known = (known_len_ > known_i_) ? static_cast<int>(known_len_ - known_i_) : 0;
		det_horizon_ = static_cast<std::uint8_t>((std::min)(7, 6 + rem_known));
	}

	// 集中高爆发超线性激励 + 反空摆节奏护栏（保开局/中盘压迫力，绝不被动挨打）
	[[nodiscard]] double chain_tempo_penalty(int d, int chain_atk, int dry, int post_raw_holes,
		int eff_mh, int rem_garb, bool pc_runway) const noexcept {
		double pen = 0.0;
		// 1) 7-ply 真实高爆发 (>=10 攻击) 超线性奖励
		if (chain_atk >= 10) {
			const double ex = static_cast<double>((std::min)(chain_atk, 28) - 9);
			pen += 0.35 * ex + 0.03 * ex * ex;
		}
		// 2) 反空摆节奏护栏（保开局/中盘压迫力，绝不被动挨打）
		const int holes_cut = (std::max)(0, path_start_holes_ - post_raw_holes);
		const bool genuine_dig = (holes_cut >= 2 && eff_mh < path_start_mh_);
		const double relief = pc_runway ? 0.0 : (genuine_dig ? 0.45 : 1.0);
		const double pres = 1.0 + (eff_mh >= 10 ? 0.35 : 0.0) + (rem_garb > 0 ? 0.45 : 0.0);
		if (dry >= 5) {
			const double over = static_cast<double>(dry - 4);
			pen -= relief * pres * (1.80 * over + 0.55 * over * over);
		}
		if (d >= 5) {
			const double tgt = ((eff_mh >= 11 || rem_garb > 0) ? 4.5 : 3.5) * (static_cast<double>((std::min)(d, 7)) / 7.0);
			if (static_cast<double>(chain_atk) < tgt && holes_cut < 3) {
				pen -= relief * 1.60 * (tgt - static_cast<double>(chain_atk));
			}
		}
		return pen;
	}

	// 类型 1：从搜索根节点至今的路径累计动作分（严格不含任何盘面地形项）
	[[nodiscard]] double path_acc_score() const noexcept { return search_acc_; }
	[[nodiscard]] double last_step_acc() const noexcept { return last_step_acc_; }
	[[nodiscard]] int search_depth() const noexcept { return search_depth_; }
	[[nodiscard]] int dry_streak() const noexcept { return dry_streak_; }
	[[nodiscard]] int path_attack() const noexcept { return path_attack_; }
	[[nodiscard]] bool saw_stochastic() const noexcept { return stochastic_path_; }
	[[nodiscard]] bool is_leaf_only_nnue() const noexcept { return leaf_only_nnue_; }
	[[nodiscard]] int board_tier() const noexcept { return detail::tier_of(map_.roof + risen_garb_, up_att_, weights_); }
	[[nodiscard]] int max_det_depth() const noexcept { return (std::max)(2, static_cast<int>(det_horizon_)); }

	// 确定性视界终层（depth == max_det_depth - 1）单次精确 1-ply 极值求解：
	// 同时支持纯启发与 AVX2 Full-NNUE 增量前向，零排序零节点分配直接遍历终层全部 ~60 合法落点！
	[[nodiscard]] double best_1ply_horizon(double root_board, double prior_rate, bool* out_all_dead = nullptr) const noexcept {
		if (top_out_) {
			if (out_all_dead) *out_all_dead = true;
			return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(search_depth_));
		}
		const int next_d = search_depth_ + 1;
		const bool use_full_nn = (full_nnue_ != nullptr && !leaf_only_nnue_);
		const double base_v = fair_node_score(search_acc_, 0.0, root_board, next_d, prior_rate);
		const Piece q0_det = (q_det_mask_ & 1U) ? q_[0] : Piece::None;
		const Piece q1_det = (q_det_mask_ & 2U) ? q_[1] : Piece::None;
		const std::uint64_t hctx = (static_cast<std::uint64_t>(static_cast<int>(cur_) + 2) << 0)
			| (static_cast<std::uint64_t>(static_cast<int>(hold_) + 2) << 4)
			| (static_cast<std::uint64_t>(can_hold_ ? 1 : 0) << 8)
			| (static_cast<std::uint64_t>(b2b_ > 0 ? 1 : 0) << 9)
			| (static_cast<std::uint64_t>((std::min)(15, combo_)) << 10)
			| (static_cast<std::uint64_t>((std::min)(63, up_att_)) << 14)
			| (static_cast<std::uint64_t>((std::min)(31, risen_garb_)) << 20)
			| (static_cast<std::uint64_t>((std::min)(15, dry_streak_)) << 25)
			| (static_cast<std::uint64_t>((std::min)(6, path_attack_)) << 29)
			| (static_cast<std::uint64_t>((std::min)(15, search_depth_)) << 32)
			| (static_cast<std::uint64_t>((bag_mask_ >> 2) & 1U) << 36)
			| (static_cast<std::uint64_t>(q_det_mask_ & 3U) << 37)
			| (static_cast<std::uint64_t>(static_cast<int>(q0_det) + 2) << 39)
			| (static_cast<std::uint64_t>(static_cast<int>(q1_det) + 2) << 43)
			| (static_cast<std::uint64_t>(use_full_nn ? 1 : 0) << 47)
			| (0x73B1ULL << 48);
		const std::uint64_t hkey = map_.hash64(hctx)
			^ (static_cast<std::uint64_t>((std::min)(31, path_attack_)) * 0x9E3779B97F4A7C15ULL);
		double cached_delta = 0.0;
		bool cached_dead = false;
		if (detail::tls_horizon_tt.probe(hkey, cached_delta, cached_dead)) {
			if (out_all_dead) *out_all_dead = cached_dead;
			return cached_dead ? (-100.0 + (std::min)(10.0, 0.5 * static_cast<double>(next_d))) : (base_v + cached_delta);
		}
		Action raw[160];
		const int rn = enumerate_raw_actions(raw, 160);
		if (rn == 0) {
			if (out_all_dead) *out_all_dead = true;
			detail::tls_horizon_tt.store(hkey, 0.0, true);
			return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(search_depth_));
		}
		static constexpr double kDisc[10] = { 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
		const double disc = kDisc[(std::min)(9, search_depth_)];
		const bool under_up = (up_att_ > 0);

		// 预计算无 Hold / 有 Hold 两种分支的出块队列上下文（NNUE 累加器延迟至 Stage B 按需构建！）
		Piece pre_nh_p[2]{}, pre_ncur_p[2]{};
		std::array<Piece, 5> pre_nq_p[2]{};
		for (int uh = 0; uh < 2; ++uh) pre_nq_p[uh] = next_preview_after(uh != 0, pre_nh_p[uh], pre_ncur_p[uh]);

		// 统一 NNUE 叶节点缩放常量（v11/v12 实证最稳平衡：严格同步于 best_1ply_horizon 与 leaf_board_score）
		static constexpr double kHeurLeafScale = 0.72;
		static constexpr double kNnPolScale = 2.6;
		static constexpr double kNnValScale = 0.8;
		static constexpr double kNnLeafCap = 9.5;

		// Stage A：全部 ~60 终层合法落点纯高速 2D 启发极值筛选，保留 Top-10 safe / any 供 Stage B Residual NNUE 精排（缓存盘面消除二次拷贝/消行）
		struct HCand {
			int idx = 0;
			double heur_v = -1e30, acc_eff = 0.0, heur_leaf_b = 0.0;
			int eff_mh = 0, tot_risen = 0, clear = 0, spin = 0, b2b = 0, combo = 0, rem_after = 0;
			bool pc = false;
			TetrisMap nm{};
		};
		static constexpr int kHTop = 10;
		auto insert_top10 = [](HCand arr[kHTop], int& cnt, const HCand& c) noexcept {
			if (cnt == kHTop && c.heur_v <= arr[kHTop - 1].heur_v) return;
			int pos = (cnt < kHTop) ? cnt++ : (kHTop - 1);
			while (pos > 0 && c.heur_v > arr[pos - 1].heur_v) {
				arr[pos] = arr[pos - 1];
				--pos;
			}
			arr[pos] = c;
		};
		HCand top_safe[kHTop]{}, top_any[kHTop]{};
		int n_safe = 0, n_any = 0;
		double best_safe = -1e30, best_any = -1e30;
		bool any_safe = false, any_alive = false;
		const auto pre_hs_h = detail::count_hole_stats_ext(map_);
		const int pre_roof_h = pre_hs_h.roof, pre_raw_h = pre_hs_h.raw, pre_top_blk = pre_hs_h.top_blk;
		for (int i = 0; i < rn; ++i) {
			const Action& act = raw[i];
			TetrisMap nm = map_;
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
			const bool pc = nm.empty();
			const Status st = resolve_status(b2b_, combo_, clear, spin, pc);
			const int canceled = (std::min)(st.attack, up_att_);
			const int sent = st.attack - canceled;
			const int rem = up_att_ - canceled;
			const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
			const int rem_after = rem - imm_rise;
			const int tot_risen = risen_garb_ + imm_rise;
			const int eff_mh = nm.roof + tot_risen;
			int sroof = 0;
			for (int x = 3; x <= 6; ++x) if (nm.top[x] > sroof) sroof = nm.top[x];

			const int uh = act.use_hold ? 1 : 0;
			const Piece nh = pre_nh_p[uh];
			const Piece ncur = pre_ncur_p[uh];
			const auto& nq = pre_nq_p[uh];
			const bool spawn_blocked = (nm.roof >= spawn_y() - 2) && (ncur != Piece::None)
				&& !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm);
			const bool lethal_now = (eff_mh >= kVisibleH + 4) || spawn_blocked
				|| (tot_risen > 0 && (eff_mh >= kVisibleH + 1 || sroof + tot_risen >= spawn_y()));
			if (lethal_now) continue;

			any_alive = true;
			const bool safe_up = !under_up || (clear > 0 || (nm.roof + risen_garb_ + rem <= kVisibleH + 1 && sroof + risen_garb_ + rem <= spawn_y()));
			const auto hs = detail::compute_fast_hole_stats(nm);
			const bool need_post_cd = ((sent >= 2 && eff_mh >= 11) || (spin == 2 && clear >= 2));
			const int post_cd = need_post_cd
				? compute_clear_dist_raw(nm.data, nm.top, nm.roof, nnue_piece(ncur), nnue_piece(nh))
				: 1;
			double step_acc = evaluate_action(act.land, act.use_hold, clear,
				b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned,
				hs.roof_holes, imm_rise, hs.raw_holes, hs.self_holes, pre_roof_h, pre_raw_h, pre_top_blk, hs.top_hole_blk, post_cd);
			if (step_acc > 0.0 && st.combo < 2) step_acc *= disc;

			const int next_chain_atk = path_attack_ + st.attack;
			const int next_dry = (st.attack > 0) ? 0 : (dry_streak_ + 1);
			bool pc_run = (eff_mh <= 4 && rem == 0 && pc);
			if (!pc_run && eff_mh <= 4 && rem == 0 && hs.raw_holes == 0) {
				std::array<int, 5> nids{};
				for (int j = 0; j < 5; ++j) nids[j] = piece_id(nq[j]);
				pc_run = detail::compute_pc_need_raw(nm.data, nm.count, nm.top, 0, piece_id(ncur), nids, piece_id(nh)) > 0;
			}
			const double tempo_pen = chain_tempo_penalty(next_d, next_chain_atk, next_dry, hs.raw_holes, eff_mh, rem, pc_run);
			const double acc_eff = search_acc_ + step_acc / 100.0 + tempo_pen;
			const double heur_leaf_b = evaluate_board_map(nm, eff_mh, st.b2b > 0, st.combo, rem,
				nh, ncur, nq, bag_mask_, weights_, nullptr, 1, &hs, false, need_post_cd ? post_cd : -1) / 100.0;
			double leaf_b = use_full_nn ? (kHeurLeafScale * heur_leaf_b) : heur_leaf_b;
			if (tot_risen >= 3 && eff_mh >= 15 && leaf_b > 0.0) leaf_b /= (1.0 + 0.15 * double(tot_risen));
			const double v = fair_node_score(acc_eff, leaf_b, root_board, next_d, prior_rate);
			if (use_full_nn) {
				const bool in_any = (n_any < kHTop || v > top_any[kHTop - 1].heur_v);
				const bool in_safe = safe_up && (n_safe < kHTop || v > top_safe[kHTop - 1].heur_v);
				if (safe_up) any_safe = true;
				if (in_any || in_safe) {
					HCand cand{ i, v, acc_eff, heur_leaf_b, eff_mh, tot_risen, clear, spin, st.b2b > 0 ? 1 : 0, st.combo, rem_after, pc, nm };
					if (in_any) insert_top10(top_any, n_any, cand);
					if (in_safe) insert_top10(top_safe, n_safe, cand);
				}
			}
			else {
				if (safe_up) {
					any_safe = true;
					if (v > best_safe) best_safe = v;
				}
				if (v > best_any) best_any = v;
			}
		}
		if (!any_alive) {
			if (out_all_dead) *out_all_dead = true;
			detail::tls_horizon_tt.store(hkey, 0.0, true);
			return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(next_d));
		}
		if (out_all_dead) *out_all_dead = false;
		if (!use_full_nn) {
			const double res_v = any_safe ? best_safe : best_any;
			detail::tls_horizon_tt.store(hkey, res_v - base_v, false);
			return res_v;
		}

		// Stage B：仅对 Top-10 终层决赛候选运行 MaxEnt-IRL Residual NNUE 修正（复用 Stage A 盘面 + 惰性累加器 + 精确分支定界剪枝）
		NNUEAcc pre_acc[2]{};
		std::uint8_t pre_ncur[2]{}, pre_nh[2]{}, pre_nq[2][5]{};
		for (int uh = 0; uh < 2; ++uh) {
			pre_ncur[uh] = nnue_piece(pre_ncur_p[uh]);
			pre_nh[uh] = nnue_piece(pre_nh_p[uh]);
			for (int j = 0; j < 5; ++j) pre_nq[uh][j] = nnue_piece(pre_nq_p[uh][j]);
		}
		bool acc_ready = false;
		bool pre_ready[2]{ false, false };
		const HCand* arr = any_safe ? top_safe : top_any;
		const int cnt = any_safe ? n_safe : n_any;
		double best_nn = -1e30;
		for (int k = 0; k < cnt; ++k) {
			const HCand& c = arr[k];
			if (k > 0 && c.heur_v + kNnLeafCap <= best_nn) break;
			const Action& act = raw[c.idx];
			const int uh = act.use_hold ? 1 : 0;
			NNUEAcc tmp;
			const bool use_pre = (c.clear == 0);
			if (use_pre) {
				int touched[4]{ -1, -1, -1, -1 }, tn = 0;
				for (const auto& pt : act.land.data().points) {
					const int gy = act.land.y + pt.y;
					if (static_cast<unsigned>(gy) < kVisibleH) {
						bool seen = false;
						for (int j = 0; j < tn; ++j) if (touched[j] == gy) seen = true;
						if (!seen) touched[tn++] = gy;
					}
				}
				if (!acc_ready) { ensure_nnue_acc(); acc_ready = true; }
				if (!pre_ready[uh]) {
					full_nnue_->copy_acc(pre_acc[uh], nnue_acc_);
					full_nnue_->add_queue_ctx(pre_acc[uh], pre_ncur[uh], pre_nh[uh], pre_nq[uh]);
					pre_ready[uh] = true;
				}
				full_nnue_->copy_acc(tmp, pre_acc[uh]);
				for (int j = 0; j < tn; ++j) {
					const int r = touched[j];
					const std::uint16_t rowm = static_cast<std::uint16_t>(c.nm.row(r) & 0x3FFU);
					full_nnue_->apply_row_delta(tmp, r, nnue_rows_[r], rowm);
				}
			}
			else {
				std::uint16_t r20[20];
				c.nm.to_rows20(r20);
				full_nnue_->refresh_board(tmp, r20, c.nm.roof);
			}
			const std::uint8_t meta = static_cast<std::uint8_t>(((std::min)(4, c.clear) & 7)
				| ((static_cast<unsigned>(c.spin) & 3U) << 3) | (act.use_hold ? 32U : 0U) | (c.pc ? 64U : 0U));
			const auto out = full_nnue_->eval(tmp, c.nm.data, pre_ncur[uh], pre_nh[uh], pre_nq[uh],
				static_cast<std::uint8_t>(c.b2b), static_cast<std::uint8_t>((std::min)(7, c.combo)),
				static_cast<std::uint8_t>((std::min)(9, c.rem_after)),
				static_cast<std::uint8_t>((std::min)(19, c.eff_mh)), meta, use_pre);
			const double nn_val = std::clamp(double(out.policy_logit) * kNnPolScale + double(out.value) * kNnValScale, -kNnLeafCap, kNnLeafCap);
			const double w_nn = (nn_val <= 0.0 || c.eff_mh <= weights_.critical_height - 1) ? 1.0 : 0.45;
			double leaf_b = kHeurLeafScale * c.heur_leaf_b + w_nn * nn_val;
			if (c.tot_risen >= 3 && c.eff_mh >= 15 && leaf_b > 0.0) leaf_b /= (1.0 + 0.15 * double(c.tot_risen));
			const double v = fair_node_score(c.acc_eff, leaf_b, root_board, next_d, prior_rate);
			if (v > best_nn) best_nn = v;
		}
		detail::tls_horizon_tt.store(hkey, best_nn - base_v, false);
		return best_nn;
	}

	// 纯启发式 2D 盘面基座分（用于 Residual NNUE 目标构造与高空稳态兜底）
	[[nodiscard]] double heuristic_board_score() const noexcept {
		if (top_out_) return -100.0;
		const int eff_mh = map_.roof + risen_garb_;
		const std::array<Piece, 5> prev_q = virtual_garbage_ ? det_preview_q() : q_;
		double v = evaluate_board(Board::from(map_), eff_mh, b2b_ > 0, combo_, up_att_,
			hold_, cur_, prev_q, bag_mask_, weights_) / 100.0;
		if (risen_garb_ >= 3 && eff_mh >= 15 && v > 0.0) v /= (1.0 + 0.15 * double(risen_garb_));
		return v;
	}

	// 类型 2：纯最终叶节点地形分（Residual NNUE：精确 2D 启发式基座 + 校准后的 value 残差修正）
	[[nodiscard]] double leaf_board_score() const noexcept {
		if (top_out_) return -100.0;
		const int eff_mh = map_.roof + risen_garb_;
		const double heur_v = heuristic_board_score();
		if (full_nnue_) {
			static constexpr double kHeurLeafScale = 0.72;
			static constexpr double kNnPolScale = 2.6;
			static constexpr double kNnValScale = 0.8;
			static constexpr double kNnLeafCap = 9.5;
			ensure_nnue_acc();
			const auto nq = next_ids();
			const auto out = full_nnue_->eval(nnue_acc_, map_.data, nnue_piece(cur_), nnue_piece(hold_), nq.data(),
				b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
				static_cast<std::uint8_t>((std::min)(9, up_att_)),
				static_cast<std::uint8_t>((std::min)(19, eff_mh)), nnue_meta_);
			const double nn_val = std::clamp(double(out.policy_logit) * kNnPolScale + double(out.value) * kNnValScale, -kNnLeafCap, kNnLeafCap);
			const double w_nn = (nn_val <= 0.0 || eff_mh <= weights_.critical_height - 1) ? 1.0 : 0.45;
			return kHeurLeafScale * heur_v + w_nn * nn_val;
		}
		return heur_v;
	}

	[[nodiscard]] DualEval dual_eval() const noexcept {
		return DualEval{ search_acc_, leaf_board_score() };
	}

	// 跨深度公平节点评分：节点分 = fair_node_score(累计 acc + 无用链路惩罚, 最终叶节点地形分, 根盘面基线, depth)
	[[nodiscard]] double evaluate_fair(double root_board, double prior_rate = 0.0,
		double horizon_smooth = kDepthFairHorizon) const noexcept {
		if (top_out_) return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(search_depth_));
		const int eff_mh = map_.roof + risen_garb_;
		bool pc_run = false;
		if (eff_mh <= 4 && up_att_ == 0 && holes() == 0) {
			std::array<int, 5> nids{};
			for (int j = 0; j < 5; ++j) nids[j] = piece_id(q_[j]);
			pc_run = detail::compute_pc_need_raw(map_.data, map_.count, map_.top, 0, piece_id(cur_), nids, piece_id(hold_)) > 0;
		}
		const double tempo_pen = chain_tempo_penalty(search_depth_, path_attack_, dry_streak_, holes(), eff_mh, up_att_, pc_run);
		return fair_node_score(search_acc_ + tempo_pen, leaf_board_score(), root_board, search_depth_, prior_rate, horizon_smooth);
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
	[[nodiscard]] int max_height() const noexcept { return map_.roof + risen_garb_; }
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
				&& (d.clear > 0 || (nm.roof + d.rem_pending <= kVisibleH + 1 && sroof + d.rem_pending <= spawn_y()));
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
	[[nodiscard]] int last_rise() const noexcept { return last_rise_; }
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
			const int n = movegen::enumerate(map_, TetrisNode::spawn(p, &map_, dy_spawn_), buf, 80, can180_);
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

	[[nodiscard]] int clear_dist() const noexcept {
		return compute_clear_dist_raw(map_.data, map_.top, map_.roof, nnue_piece(cur_), nnue_piece(hold_));
	}

	// 自造洞统计：仅计入非 9/10 满行洁净 TOJ 垃圾的封闭空洞，用于区分自造洞与吃垃圾
	[[nodiscard]] int self_holes() const noexcept {
		std::uint64_t z1 = 0ULL, z2 = 0ULL;
		for (int x = 0; x < kWidth; ++x) {
			const std::uint64_t e = ~map_.data[x];
			z2 |= (z1 & e);
			z1 |= e;
		}
		const std::uint64_t clean9_rows = z1 & ~z2;
		int h = 0;
		for (int x = 0; x < kWidth; ++x) {
			if (map_.top[x] <= 1) continue;
			const std::uint64_t empty = (~map_.data[x]) & ((1ULL << map_.top[x]) - 1ULL);
			h += std::popcount(empty & ~clean9_rows);
		}
		return h;
	}

	// 纯启发 1-ply 动作评分（供 zzz_teacher_record 精确评估未进 Top-15 的 ZZZ 专家落点）
	[[nodiscard]] double eval_action_heuristic_1ply(const Action& act) const noexcept {
		return std::get<0>(eval_action_preview_ex(act, false, false, nullptr, nullptr, false));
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
		s.mh = static_cast<std::uint8_t>((std::min)(20, map_.roof + risen_garb_));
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
		const bool det = (known_i_ < known_len_);
		q_[0] = q_[1]; q_[1] = q_[2]; q_[2] = q_[3]; q_[3] = q_[4]; q_[4] = draw();
		q_det_mask_ = static_cast<std::uint8_t>((q_det_mask_ >> 1) | (det ? 16U : 0U));
	}
	[[nodiscard]] std::array<Piece, 5> det_preview_q() const noexcept {
		std::array<Piece, 5> out{};
		for (int i = 0; i < 5; ++i) out[i] = ((q_det_mask_ >> i) & 1U) ? q_[i] : Piece::None;
		return out;
	}
	// 计算落子后的确定性队列上下文（利用 known_[known_i_] 补全 nq[4]，消除 Stage B 与真实 step() 的特征错位）
	[[nodiscard]] std::array<Piece, 5> next_preview_after(bool use_hold, Piece& out_nh, Piece& out_ncur) const noexcept {
		const std::array<Piece, 5> src_q = virtual_garbage_ ? det_preview_q() : q_;
		const Piece extra0 = (known_i_ < known_len_) ? known_[known_i_] : Piece::None;
		const Piece extra1 = (known_i_ + 1 < known_len_) ? known_[known_i_ + 1] : Piece::None;
		out_nh = hold_;
		out_ncur = src_q[0];
		std::array<Piece, 5> nq{};
		if (use_hold) {
			if (out_nh == Piece::None) {
				out_nh = cur_;
				out_ncur = src_q[1];
				nq[0] = src_q[2]; nq[1] = src_q[3]; nq[2] = src_q[4];
				nq[3] = extra0; nq[4] = extra1;
			}
			else {
				out_nh = cur_;
				nq[0] = src_q[1]; nq[1] = src_q[2]; nq[2] = src_q[3]; nq[3] = src_q[4];
				nq[4] = extra0;
			}
		}
		else {
			nq[0] = src_q[1]; nq[1] = src_q[2]; nq[2] = src_q[3]; nq[3] = src_q[4];
			nq[4] = extra0;
		}
		return nq;
	}
	void ensure_nnue_acc() const noexcept {
		if (nnue_dirty_ && full_nnue_) {
			map_.to_rows20(nnue_rows_.data());
			full_nnue_->refresh_board(nnue_acc_, nnue_rows_.data(), map_.roof);
			nnue_dirty_ = false;
		}
	}
	void nnue_refresh() noexcept {
		if (!full_nnue_) return;
		map_.to_rows20(nnue_rows_.data());
		full_nnue_->refresh_board(nnue_acc_, nnue_rows_.data(), map_.roof);
		nnue_dirty_ = false;
	}
	void apply_garbage(int n) noexcept {
		const std::uint64_t full = (1ULL << map_.width) - 1ULL;
		if (!messy_ && n > 0 && (rng_() % 10ULL) < 7ULL) {
			// TOJ GarbageStyle=0：同一波攻击共享同一洁净垃圾井列，每波切换一次列位
			last_gcol_ = static_cast<int>(rng_() % 10ULL);
		}
		for (int g = 0; g < n; ++g) {
			if (messy_) {
				int nc = static_cast<int>(rng_() % 9ULL);
				if (nc >= last_gcol_) ++nc;
				last_gcol_ = nc;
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

	// 轻量 NNUE delta 推理（供 Stage B 重排复用，零重复 evaluate_board / scan_tslots_impl！）
	[[nodiscard]] NNUEOut eval_nnue_delta(const Action& act, const NNUEAcc& pre_q_acc,
		std::uint8_t pre_ncur, std::uint8_t pre_nh, const std::uint8_t pre_nq[5], int& out_eff_mh) const noexcept {
		TetrisMap nm = map_;
		int touched[4]{ -1, -1, -1, -1 }, tn = 0;
		for (const auto& pt : act.land.data().points) {
			const int gy = act.land.y + pt.y;
			if (static_cast<unsigned>(gy) < kVisibleH) {
				bool seen = false;
				for (int k = 0; k < tn; ++k) if (touched[k] == gy) seen = true;
				if (!seen) touched[tn++] = gy;
			}
		}
		(void)act.land.attach<false>(nm);
		const int clear = nm.clear_lines();
		const int spin = spin_of(act.land);
		const bool pc = nm.empty();
		const Status st = resolve_status(b2b_, combo_, clear, spin, pc);
		const int canceled = (std::min)(st.attack, up_att_);
		const int rem = up_att_ - canceled;
		const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
		const int rem_after = rem - imm_rise;
		out_eff_mh = nm.roof + risen_garb_ + imm_rise;

		NNUEAcc tmp;
		const bool use_pre = (clear == 0);
		if (use_pre) {
			full_nnue_->copy_acc(tmp, pre_q_acc);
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
		const std::uint8_t meta = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
			| ((static_cast<unsigned>(spin) & 3U) << 3) | (act.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
		return full_nnue_->eval(tmp, nm.data, pre_ncur, pre_nh, pre_nq,
			st.b2b > 0 ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, st.combo)),
			static_cast<std::uint8_t>((std::min)(9, rem_after)),
			static_cast<std::uint8_t>((std::min)(19, out_eff_mh)), meta, use_pre);
	}

	// 统一动作前瞻（精确对齐 NNUE 推理与训练特征，返回 {分数, 构造特殊位, 是否真实TSpin消行}，并可选输出生存/抵消诊断）
	std::tuple<double, bool, bool> eval_action_preview_ex(const Action& act, bool check_ts, bool check_pc,
		MoveDefenseInfo* out_def = nullptr, const NNUEAcc* pre_q_acc = nullptr, bool allow_nn = true,
		int pre_roof_holes = -1, int pre_raw_holes = -1, int max_ts_iters = 3,
		Piece pre_nh = Piece::None, Piece pre_ncur = Piece::None, const std::array<Piece, 5>* pre_nq = nullptr,
		bool use_tt = true, int pre_top_blk = -1) const noexcept {
		TetrisMap nm = map_;
		int touched[4]{ -1, -1, -1, -1 }, tn = 0;
		if (allow_nn && full_nnue_) {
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
		const int rem_after = rem - imm_rise;
		const int tot_risen = risen_garb_ + imm_rise;
		const int eff_mh = nm.roof + tot_risen;
		int sroof = 0;
		for (int x = 3; x <= 6; ++x) if (nm.top[x] > sroof) sroof = nm.top[x];

		Piece nh = pre_nh, ncur = pre_ncur;
		std::array<Piece, 5> nq_local{};
		if (!pre_nq) nq_local = next_preview_after(act.use_hold, nh, ncur);
		const auto& nq = pre_nq ? *pre_nq : nq_local;

		const bool spawn_blocked = (nm.roof >= spawn_y() - 2) && (ncur != Piece::None)
			&& !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm);
		const bool lethal_now = (eff_mh >= kVisibleH + 4) || spawn_blocked
			|| (tot_risen > 0 && (eff_mh >= kVisibleH + 1 || sroof + tot_risen >= spawn_y()));
		const bool safe_vs_up = (up_att_ == 0)
			? !lethal_now
			: (!lethal_now && (clear > 0 || (nm.roof + risen_garb_ + rem <= kVisibleH + 1 && sroof + risen_garb_ + rem <= spawn_y())));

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

		const auto hs = detail::compute_fast_hole_stats(nm);
		bool has_sp = false;
		const bool need_post_cd = ((sent >= 2 && eff_mh >= 11) || (spin == 2 && clear >= 2));
		const int post_cd = need_post_cd
			? compute_clear_dist_raw(nm.data, nm.top, nm.roof, nnue_piece(ncur), nnue_piece(nh))
			: 1;
		// 1-ply 候选排序：零拷贝 2D 几何/TSlot 启发式基座 +（若加载）Residual NNUE 策略/价值残差修正
		const double step_acc = evaluate_action(act.land, act.use_hold, clear,
			b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned,
			hs.roof_holes, imm_rise, hs.raw_holes, hs.self_holes, pre_roof_holes, pre_raw_holes, pre_top_blk, hs.top_hole_blk, post_cd);
		double leaf_b = evaluate_board_map(nm, eff_mh, st.b2b > 0, st.combo, rem, nh, ncur, nq, bag_mask_, weights_, &has_sp, max_ts_iters, &hs, use_tt, need_post_cd ? post_cd : -1);
		if (tot_risen >= 3 && eff_mh >= 15 && leaf_b > 0.0) leaf_b /= (1.0 + 0.15 * double(tot_risen));
		const double heur_1ply = (step_acc + leaf_b) / 100.0;

		if (allow_nn && full_nnue_ && !leaf_only_nnue_) {
			ensure_nnue_acc();
			NNUEAcc tmp;
			const bool use_pre = (clear == 0 && pre_q_acc != nullptr);
			if (clear == 0) {
				full_nnue_->copy_acc(tmp, use_pre ? *pre_q_acc : nnue_acc_);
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
				static_cast<std::uint8_t>((std::min)(9, rem_after)),
				static_cast<std::uint8_t>((std::min)(19, eff_mh)), meta, use_pre);
			const double nn_val_res = std::clamp(double(out.value) * 2.0, -2.8, 2.8);
			const double nn_pol = std::clamp(double(out.policy_logit), -3.5, 3.5);
			const double w_nn = (eff_mh >= weights_.critical_height - 1) ? 0.30
				: ((eff_mh >= weights_.critical_height - 3) ? 0.60 : 1.0);
			double pv = heur_1ply + w_nn * (0.50 * nn_pol + 0.30 * nn_val_res);
			if (up_att_ > 0 && nm.roof + up_att_ >= spawn_y() - 1 && clear > 0)
				pv += 1.5 + 0.6 * double(canceled);
			bool is_pc_path = pc;
			if (!is_pc_path && check_pc && rem == 0 && nm.roof <= 4) {
				std::array<int, 5> nids{};
				for (int i = 0; i < 5; ++i) nids[i] = piece_id(nq[i]);
				is_pc_path = detail::compute_pc_need_raw(nm.data, nm.count, nm.top, 0, piece_id(ncur), nids, piece_id(nh)) > 0;
			}
			return { pv, has_sp || is_pc_path || (clear >= 4), is_tspin_clear };
		}

		return { heur_1ply, has_sp || pc || (clear >= 4), is_tspin_clear };
	}

	std::pair<double, bool> eval_action_preview(const Action& act, bool check_ts, bool check_pc) const noexcept {
		auto [v, sp, ts] = eval_action_preview_ex(act, check_ts, check_pc);
		return { v, sp || ts };
	}

	TetrisMap map_;
	Piece cur_ = Piece::None, hold_ = Piece::None;
	bool can_hold_ = true, top_out_ = false, dead_from_rise_ = false, messy_ = false, prev_had_compound_ = false, leaf_only_nnue_ = false, can180_ = true, stochastic_path_ = false, virtual_garbage_ = false;
	const NNUEEngine* full_nnue_ = nullptr;
	mutable NNUEAcc nnue_acc_{};
	mutable std::array<std::uint16_t, 20> nnue_rows_{};
	mutable bool nnue_dirty_ = false;
	std::uint8_t nnue_meta_ = 0, bag_mask_ = 0x7Fu, known_len_ = 0, known_i_ = 0, q_det_mask_ = 0U, det_horizon_ = 7;
	int dy_spawn_ = 0, up_att_ = 0, risen_garb_ = 0, b2b_ = 0, combo_ = 0, last_gcol_ = 4;
	Weights weights_{};
	std::array<Piece, 8> known_{};
	std::array<Piece, 5> q_{};
	FastRNG rng_;
	double acc_eval_ = 0.0;
	double search_acc_ = 0.0, last_step_acc_ = 0.0;
	int search_depth_ = 0;
	int dry_streak_ = 0;       // 连续 0 攻击步数（跨真实步继承进搜索根，根治视界拖延！）
	int path_attack_ = 0;      // 本次搜索链累计真实攻击 (sent + canceled)
	int path_start_holes_ = 0; // 搜索根原始空洞数（用于区分真实下挖与无用空摆）
	int path_start_mh_ = 0;    // 搜索根有效高度
	std::size_t pieces_ = 0, lines_ = 0, total_attack_ = 0, b2b_attack_ = 0, total_sent_ = 0, total_canceled_ = 0;
	std::size_t single_ = 0, double_ = 0, triple_ = 0, tetrises_ = 0;
	std::size_t t1_ = 0, t2_ = 0, t3_ = 0, t_mini_ = 0, waste_t_ = 0, waste_i_ = 0, compound_tslots_ = 0, burned_cells_ = 0;
	int last_burned_ = 0;
	int last_rise_ = 0;
	std::size_t pc_count_ = 0, b2b_hits_ = 0, mcmb_ = 0, max_attack_ = 0;
};

}  // namespace pw

// ============================================================================
//  StaticSearchContext + DynamicTree + TreeContext
//  参考 main 分支动静分离架构：
//    - StaticSearchContext: 只读不可变静态配置（预算、调度参数、种子），多线程零竞争共享
//    - DynamicTree:         每 Worker 独享的双 Arena 持久化搜索树，按需扩容 + 跨步 BFS 压缩继承
//    - Bellman-Thompson:    确定性前缀追踪最优连续线 + 随机分叉保持贝叶斯期望，彻底消除均值污染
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
	double best_v = -1e30;     // 确定性子树最优 Bellman 价值（避免探索坏兄弟拉低顶尖战术线）
	bool has_best = false;
	bool solved = false;       // 确定性视界已求解标记（避免对已穷举/终层求解叶节点空转重复采样）
	bool terminal = false;
	bool dead = false;         // 死亡节点剪枝标记（自身顶死，或全部合法子节点均被证死）
	bool safe_vs_up = true;    // 面对 incoming 垃圾攻击（upAtt > 0）是否确保生存
	std::uint8_t step_clear = 0, step_canceled = 0, step_attack = 0;

	// 树继承状态指纹 + 本边纯动作分（用于跨步子树匹配与精确 Bellman 基线平移）
	std::uint64_t post_key = 0;
	double edge_acc = 0.0;
	float root_pol_bonus = 0.0f;

	// 节点动作缓存：在确定性前缀与重复访问时 100% 跳过枚举与重排序（同时缓存先验偏置与单步防御元数据）
	std::uint64_t cached_key = 0;
	std::uint8_t cached_count = 0, next_untried = 0;
	std::array<Action, kMaxCached> cached_acts{};
	std::array<float, kMaxCached> cached_priors{};
	std::array<float, kMaxCached> cached_pol_bonus{};
	std::array<std::uint32_t, kMaxCached> cached_meta{};
	std::array<std::uint32_t, kMaxCached> cached_cids{};

	void reset() noexcept {
		action = Action{};
		parent = first_child = next_sibling = kInvalidNode;
		depth = n = 0;
		best_v = -1e30;
		has_best = false;
		solved = false;
		terminal = false;
		dead = false;
		safe_vs_up = true;
		step_clear = step_canceled = step_attack = 0;
		post_key = 0;
		edge_acc = 0.0;
		root_pol_bonus = 0.0f;
		cached_key = 0;
		cached_count = next_untried = 0;
		cached_pol_bonus.fill(0.0f);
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
		double best_v = -1e30;
		bool has_best = false;
		float root_pol_bonus = 0.0f;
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
					if (st.has_best && (!it->has_best || st.best_v > it->best_v)) {
						it->best_v = st.best_v;
						it->has_best = true;
					}
					if (std::abs(st.root_pol_bonus) > std::abs(it->root_pol_bonus)) {
						it->root_pol_bonus = st.root_pol_bonus;
					}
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
		//    2) 严格分层排序：!lethal_now > !all_dead > safe_vs_up > 危急态主动消行抵消 > Bellman-Thompson 融合分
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
				rescue.best_v = ev;
				rescue.has_best = !tmp.saw_stochastic() && !rescue.all_dead;
				result.roots.push_back(rescue);
			}
		}

		if (!result.roots.empty()) {
			const std::size_t min_rel = (std::max)(std::size_t{ 4 }, sum_visits / 20);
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
				// 5) 同等生存保障下：确定性前缀的 best_v 为物理可复现的满 7 层下界证明，直接按最优线择优；
				//    仅在随机分支（无确定性证明）时按可靠访问量 + 置信下界防噪
				if (a.has_best && b.has_best) {
					const double la = 0.65 * a.best_v + 0.35 * a.ci.mean + static_cast<double>(a.root_pol_bonus);
					const double lb = 0.65 * b.best_v + 0.35 * b.ci.mean + static_cast<double>(b.root_pol_bonus);
					if (std::abs(la - lb) > 1e-9) return la > lb;
					return a.visits > b.visits;
				}
				const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
				if (ra != rb) return ra;
				if (ra && rb) {
					const double la = (a.has_best ? (0.65 * a.best_v + 0.35 * a.ci.mean) : (a.ci.mean - 0.15 * a.ci.std_dev)) + static_cast<double>(a.root_pol_bonus);
					const double lb = (b.has_best ? (0.65 * b.best_v + 0.35 * b.ci.mean) : (b.ci.mean - 0.15 * b.ci.std_dev)) + static_cast<double>(b.root_pol_bonus);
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
	// 非静态动态树状态：双 Arena 按需扩容（避免大预算冷分配撑爆 L3 缓存）+ 跨步 BFS 压缩继承
	struct DynamicTree {
		std::array<std::vector<TreeNode>, 2> arenas;
		std::vector<std::uint32_t> remap, bfs_old;
		int active = 0;
		std::size_t used = 0;
		bool has_tree = false;
		double prev_prior_rate = 0.0;
		double prev_root_board = 0.0;

		std::vector<TreeNode>& arena() noexcept { return arenas[active]; }
		const std::vector<TreeNode>& arena() const noexcept { return arenas[active]; }

		void clear() noexcept {
			used = 0;
			has_tree = false;
			prev_prior_rate = 0.0;
			prev_root_board = 0.0;
		}

		std::uint32_t alloc() noexcept {
			auto& a = arena();
			if (used >= a.size()) a.resize((std::max)(a.size() * 2 + 64, used + 64));
			const auto id = static_cast<std::uint32_t>(used++);
			a[id].reset();
			return id;
		}

		// 返回 {inherited_nodes, inherited_visits, inherited_max_depth}
		std::tuple<std::size_t, std::size_t, std::size_t> prepare_root(
			const pw::TetrisEnv& root_env, std::size_t extra_budget, double new_root_board, double new_prior_rate) {
			const std::uint64_t target_key = root_env.inherit_key();
			const std::size_t init_extra = (std::min)(extra_budget + 2, std::size_t{ 4096 });

			if (has_tree && used > 0) {
				auto& src = arenas[active];
				// 情况 1：与上一步根节点完全一致（例如连续增量加时搜索）
				if (src[0].post_key == target_key) {
					if (src.size() < used + init_extra) src.resize(used + init_extra);
					const bool tier_changed = (std::abs(new_prior_rate - prev_prior_rate) > 1e-6);
					const double board_shift = -(new_root_board - prev_root_board);
					std::size_t md = 0;
					for (std::size_t i = 0; i < used; ++i) {
						if (tier_changed) {
							src[i].belief.damp_obs(2.0);
							src[i].has_best = false;
							src[i].best_v = -1e30;
						}
						else if (std::abs(board_shift) > 1e-9) {
							src[i].belief.shift_mean(board_shift);
							if (src[i].has_best) src[i].best_v += board_shift;
						}
						md = (std::max)(md, src[i].depth);
					}
					src[0].terminal = root_env.is_terminal();
					prev_prior_rate = new_prior_rate;
					prev_root_board = new_root_board;
					return { used, src[0].n, md };
				}

				// 情况 2：在上一步根节点的直接子节点中命中本步状态 -> BFS 紧凑迁移子树到备用 Arena
				std::uint32_t match = kInvalidNode;
				for (std::uint32_t cid = src[0].first_child; cid != kInvalidNode; cid = src[cid].next_sibling) {
					if (src[cid].post_key == target_key) { match = cid; break; }
				}
				if (match != kInvalidNode) {
					const std::size_t max_keep = (std::min)(std::size_t{ 8192 }, (std::max)(extra_budget * 2, std::size_t{ 2048 }));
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
					if (dst.size() < kept + init_extra) dst.resize(kept + init_extra);

					const std::size_t base_depth = src[match].depth;
					const std::size_t inh_v = src[match].n;
					// 精确 Bellman 相对价值平移：V_new = V_old - edge_acc - (Phi_new - Phi_old) + rho_old
					const bool tier_changed = (std::abs(new_prior_rate - prev_prior_rate) > 1e-6);
					const double delta = -src[match].edge_acc - (new_root_board - prev_root_board) + prev_prior_rate;
					std::size_t md = 0;
					for (std::size_t ni = 0; ni < kept; ++ni) {
						const std::uint32_t oi = bfs_old[ni];
						TreeNode& out = dst[ni];
						out = src[oi];
						out.depth = (ni == 0) ? 0 : (src[oi].depth - base_depth);
						out.parent = (ni == 0) ? kInvalidNode : remap[src[oi].parent];
						out.first_child = kInvalidNode;
						out.next_sibling = kInvalidNode;
						// 跨步平移后新增 1 块已知预览，保留全部动作缓存（零重算）并清空旧视界 solved/best_v 避免跨视界错位
						out.solved = false;
						out.has_best = false;
						out.best_v = -1e30;
						// 同步衰减访问计数 n（避免旧步 n=500+ 饿死新子节点与提前撑爆 eff_pw）
						out.n = (std::min)(out.n, std::size_t{ 4 });
						if (tier_changed) {
							out.belief.damp_obs(2.0);
						}
						else {
							out.belief.damp_obs(3.0);
							if (std::abs(delta) > 1e-9) out.belief.shift_mean(delta);
						}
						// 重映射 cached_cids，保留已访问槽位、被截断槽位置空并归零 next_untried
						for (int k = 0; k < out.cached_count; ++k) {
							const std::uint32_t oc = out.cached_cids[k];
							out.cached_cids[k] = (oc != kInvalidNode && oc < used) ? remap[oc] : kInvalidNode;
						}
						out.next_untried = 0;
						// 仅对根节点 (ni == 0, 1 节点/步, <0.02% 开销) 刷新全量 6 块预览 NNUE 候选并无损重连既有子树，
						// 彻底杜绝深层继承根丢失 nnRk=0/1 走法（绝不刷新 d1..d4 以保持全速继承）！
						if (ni == 0) {
							out.cached_key = 0ULL;
							out.cached_count = 0;
						}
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
					dst[0].root_pol_bonus = 0.0f;
					dst[0].terminal = root_env.is_terminal();

					active ^= 1;
					used = kept;
					has_tree = true;
					prev_prior_rate = new_prior_rate;
					prev_root_board = new_root_board;
					return { kept, inh_v, md };
				}
			}

			// 情况 3：未命中（新对局 / 收到外部垃圾行 / 跳步）-> 全新根节点
			auto& a = arenas[active];
			if (a.size() < init_extra) a.resize(init_extra);
			used = 0;
			const std::uint32_t rid = alloc();
			a[rid].belief.init_root();
			a[rid].terminal = root_env.is_terminal();
			a[rid].post_key = target_key;
			a[rid].edge_acc = 0.0;
			has_tree = true;
			prev_prior_rate = new_prior_rate;
			prev_root_board = new_root_board;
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
				u.solved = true;
				u.has_best = false;
				u.best_v = -1e30;
				++pruned_dead;
				uid = u.parent;
			}
		}

		// 确定性视界已求解向上传播：当节点所有缓存候选均已展开且全部 solved/dead 时标记为 solved，
		// 自动将后续模拟预算 100% 引导至尚未穷举的兄弟分支，避免空转！
		void propagate_solved(std::uint32_t uid) noexcept {
			auto& arena = dyn.arena();
			while (uid != kInvalidNode) {
				TreeNode& u = arena[uid];
				if (u.solved || u.dead) break;
				if (u.cached_key == 0ULL) break;
				bool any_open = false;
				for (int i = 0; i < u.cached_count; ++i) {
					const std::uint32_t c = u.cached_cids[i];
					if (c == kInvalidNode || (!arena[c].dead && !arena[c].solved)) {
						any_open = true;
						break;
					}
				}
				if (any_open) break;
				u.solved = true;
				uid = u.parent;
			}
		}

		// 按值接收 act，避免 dyn.alloc() 动态扩容 arena 时悬空引用；命中缓存元数据时 0 重复调用 inspect_action！
		std::uint32_t expand(std::uint32_t pid, pw::TetrisEnv& env,
			pw::TetrisEnv::Action act, double amu, double p,
			int cache_slot = -1, double prior_delta = 0.0, std::uint32_t packed_meta = 0xFFFFFFFFU) noexcept {
			bool safe_up = true;
			std::uint8_t sc = 0, scan = 0, satk = 0;
			if (packed_meta != 0xFFFFFFFFU) {
				safe_up = (packed_meta & 1U) != 0U;
				sc = static_cast<std::uint8_t>((packed_meta >> 8) & 0xFFU);
				scan = static_cast<std::uint8_t>((packed_meta >> 16) & 0xFFU);
				satk = static_cast<std::uint8_t>((packed_meta >> 24) & 0xFFU);
			}
			else {
				const auto pre_def = env.inspect_action(act);
				safe_up = pre_def.safe_vs_up;
				sc = static_cast<std::uint8_t>((std::min)(255, pre_def.clear));
				scan = static_cast<std::uint8_t>((std::min)(255, pre_def.canceled));
				satk = static_cast<std::uint8_t>((std::min)(255, pre_def.attack));
			}
			env.step(act);
			const std::uint32_t cid = dyn.alloc();
			auto& arena = dyn.arena();
			TreeNode& ch = arena[cid];
			ch.action = act;
			ch.parent = pid;
			ch.depth = arena[pid].depth + 1;
			ch.terminal = env.is_terminal();
			ch.dead = ch.terminal;
			ch.safe_vs_up = !ch.dead && safe_up;
			ch.step_clear = sc;
			ch.step_canceled = scan;
			ch.step_attack = satk;
			ch.post_key = env.inherit_key();
			ch.edge_acc = env.last_step_acc();
			ch.root_pol_bonus = (arena[pid].depth <= 1 && cache_slot >= 0) ? arena[pid].cached_pol_bonus[cache_slot] : 0.0f;
			ch.belief.init_child(amu + prior_delta, static_ctx.schedule.n0_child(p, arena[pid].n), arena[pid].belief.var_scale());
			ch.next_sibling = arena[pid].first_child;
			arena[pid].first_child = cid;
			if (cache_slot >= 0) arena[pid].cached_cids[cache_slot] = cid;
			if (ch.dead) {
				++pruned_dead;
				propagate_dead(pid);
			}
			return cid;
		}

		// PV-Plunge 展开：新展开节点沿 top-1 先验主线直接下潜至确定性视界终层，
		// 使树中所有节点无论访问 1 次还是 1000 次都在严格相同的满 7 层视界下公平比较，零丢弃中间缓存！
		std::uint32_t expand_and_plunge(std::uint32_t pid, pw::TetrisEnv& env,
			pw::TetrisEnv::Action act, double amu, double p, std::size_t horizon_depth, bool do_plunge,
			int cache_slot = -1, double prior_delta = 0.0, std::uint32_t packed_meta = 0xFFFFFFFFU) noexcept {
			std::uint32_t cid = expand(pid, env, act, amu, p, cache_slot, prior_delta, packed_meta);
			if (!do_plunge) return cid;
			while (!dyn.arena()[cid].dead && !dyn.arena()[cid].terminal && !dyn.arena()[cid].solved
				&& dyn.arena()[cid].depth < horizon_depth && !env.is_terminal()) {
				const std::uint64_t key = env.cache_key();
				if (dyn.arena()[cid].cached_key == 0ULL) {
					double raw_sc[TreeNode::kMaxCached]{};
					TreeNode& u = dyn.arena()[cid];
					float* pol_ptr = (u.depth <= 1) ? u.cached_pol_bonus.data() : nullptr;
					if (pol_ptr == nullptr) u.cached_pol_bonus.fill(0.0f);
					const int n = env.fill_legal_actions_buf(u.cached_acts.data(), raw_sc, TreeNode::kMaxCached, u.cached_meta.data(), false, static_cast<int>(u.depth), pol_ptr);
					if (n == 0) {
						u.terminal = true;
						u.dead = true;
						u.solved = true;
						u.has_best = false;
						u.best_v = -1e30;
						++pruned_dead;
						propagate_dead(u.parent);
						return cid;
					}
					u.cached_key = key;
					u.cached_count = static_cast<std::uint8_t>(n);
					u.next_untried = 0;
					const double top_sc = raw_sc[0];
					for (int i = 0; i < n; ++i) {
						u.cached_cids[i] = kInvalidNode;
						u.cached_priors[i] = static_cast<float>(std::clamp((raw_sc[i] - top_sc) * 0.25, -4.0, 0.0));
					}
				}
				// 按值拷贝 slot 0 动作再调用 expand，防止 arena 扩容时引用失效
				const TreeNode& u_ref = dyn.arena()[cid];
				if (u_ref.cached_key != key || u_ref.cached_count == 0) break;
				const auto next_act = u_ref.cached_acts[0];
				const double next_prior = u_ref.cached_priors[0];
				const std::uint32_t next_meta = u_ref.cached_meta[0];
				const double next_amu = u_ref.belief.mean();
				dyn.arena()[cid].next_untried = 1;
				cid = expand(cid, env, next_act, next_amu, p, 0, next_prior, next_meta);
			}
			return cid;
		}

		std::uint32_t select(std::uint32_t rid, pw::TetrisEnv& env, double p, double tau,
			std::size_t horizon_depth, bool do_plunge) noexcept {
			auto& arena = dyn.arena();
			std::uint32_t cur_id = rid;
			const double det_blend = 0.55 * p * p;
			while (!arena[cur_id].terminal && !arena[cur_id].dead && !arena[cur_id].solved) {
				if (arena[cur_id].depth >= horizon_depth) return cur_id;
				if (env.is_terminal()) {
					arena[cur_id].terminal = true;
					arena[cur_id].dead = true;
					arena[cur_id].solved = true;
					arena[cur_id].has_best = false;
					arena[cur_id].best_v = -1e30;
					++pruned_dead;
					propagate_dead(arena[cur_id].parent);
					return cur_id;
				}
				TreeNode& u = arena[cur_id];
				const std::uint64_t key = env.cache_key();
				const int cur_up = env.pending_garbage();
				const bool under_up = (cur_up > 0);
				const bool up_threat = under_up && (env.max_height() + cur_up >= env.spawn_y() - 1);

				// 快速路径：命中节点动作缓存（或首次进入该节点时建立缓存并保留相对先验分与防御元数据）
				if (u.cached_key == 0ULL) {
					double raw_sc[TreeNode::kMaxCached]{};
					float* pol_ptr = (u.depth <= 1) ? u.cached_pol_bonus.data() : nullptr;
					if (pol_ptr == nullptr) u.cached_pol_bonus.fill(0.0f);
					const int n = env.fill_legal_actions_buf(u.cached_acts.data(), raw_sc, TreeNode::kMaxCached, u.cached_meta.data(), false, static_cast<int>(u.depth), pol_ptr);
					if (n == 0) {
						u.terminal = true;
						u.dead = true;
						u.solved = true;
						u.has_best = false;
						u.best_v = -1e30;
						++pruned_dead;
						propagate_dead(u.parent);
						return cur_id;
					}
					u.cached_key = key;
					u.cached_count = static_cast<std::uint8_t>(n);
					u.next_untried = 0;
					const double top_sc = raw_sc[0];
					for (int i = 0; i < n; ++i) {
						u.cached_cids[i] = kInvalidNode;
						u.cached_priors[i] = static_cast<float>(std::clamp((raw_sc[i] - top_sc) * 0.25, -4.0, 0.0));
					}
					for (std::uint32_t existing = u.first_child; existing != kInvalidNode; existing = arena[existing].next_sibling) {
						const auto& ea = arena[existing].action;
						for (int i = 0; i < n; ++i) {
							if (u.cached_cids[i] == kInvalidNode && u.cached_acts[i] == ea) {
								u.cached_cids[i] = existing;
								if (u.depth == 0) arena[existing].root_pol_bonus = u.cached_pol_bonus[i];
								break;
							}
						}
					}
				}

				const double amu = u.has_best ? (0.50 * u.best_v + 0.50 * u.belief.mean()) : u.belief.mean();
				if (u.cached_key == key) {
					// 100% O(1) 缓存命中路径：自动跳过已剪枝死亡与已求解子树，把全部算力投入未穷举活路！
					std::uint32_t act_cids[TreeNode::kMaxCached];
					int nc = 0, alive_total = 0, expanded_total = 0;
					bool any_safe = false;
					std::size_t lv = 0;
					for (int i = 0; i < u.cached_count; ++i) {
						const std::uint32_t cid = u.cached_cids[i];
						if (cid != kInvalidNode) {
							++expanded_total;
							lv += arena[cid].n;
							if (!arena[cid].dead) {
								++alive_total;
								if (!arena[cid].solved) {
									act_cids[nc++] = cid;
									if (arena[cid].safe_vs_up) any_safe = true;
								}
							}
						}
					}
					while (u.next_untried < u.cached_count && u.cached_cids[u.next_untried] != kInvalidNode)
						++u.next_untried;
					const bool has_untried = (u.next_untried < u.cached_count);

					// 无未求解活子节点：若有未尝试动作立刻展开；否则按是否全死分别向上传播 dead / solved！
					if (nc == 0) {
						if (has_untried) {
							const int slot = u.next_untried++;
							return expand_and_plunge(cur_id, env, u.cached_acts[slot], amu, p, horizon_depth, do_plunge,
								slot, u.cached_priors[slot], u.cached_meta[slot]);
						}
						if (alive_total == 0) {
							u.dead = true;
							u.terminal = true;
							u.solved = true;
							u.has_best = false;
							u.best_v = -1e30;
							++pruned_dead;
							propagate_dead(u.parent);
						}
						else {
							u.solved = true;
							propagate_solved(u.parent);
						}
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

					// 渐进加宽（PW-HBTS 核心）：达到当前访问量允许宽度时立即按先验序展开下一候选
					const bool high_alt = (env.max_height() >= env.critical_height() - 2);
					const std::size_t base_pw = static_ctx.schedule.pw_limit_for(lv, u.depth);
					const std::size_t eff_pw = high_alt
						? (std::max)(std::size_t{ 2 }, (std::min)(base_pw / 2 + 1, u.depth == 0 ? std::size_t{ 8 } : std::size_t{ 4 }))
						: base_pw;
					if (has_untried && static_cast<std::size_t>(expanded_total) < eff_pw) {
						const int slot = u.next_untried++;
						return expand_and_plunge(cur_id, env, u.cached_acts[slot], amu, p, horizon_depth, do_plunge,
							slot, u.cached_priors[slot], u.cached_meta[slot]);
					}

					// 分层先验防饿死保护：d0 Top-6 (<=24) + d1 Top-4 (<=8) + d2 Top-3 (<=4)，根治多步 TSD/TST/PC 构筑被浅层 PV-Plunge 饿死
					if (u.depth <= 2 && p < 0.70
						&& (u.depth == 0 || (u.depth == 1 && lv >= 12) || (u.depth == 2 && lv >= 8))) {
						const std::size_t min_top_v = (u.depth == 0)
							? (std::min)(std::size_t{ 24 }, lv / 12 + 4)
							: ((u.depth == 1)
								? (std::min)(std::size_t{ 8 }, lv / 10 + 2)
								: (std::min)(std::size_t{ 4 }, lv / 8 + 2));
						std::uint32_t starved = kInvalidNode;
						std::size_t starved_n = min_top_v;
						const int check_lim = (std::min)(u.depth == 0 ? 6 : (u.depth == 1 ? 4 : 3), static_cast<int>(u.cached_count));
						for (int i = 0; i < check_lim; ++i) {
							const std::uint32_t cid = u.cached_cids[i];
							if (cid != kInvalidNode && !arena[cid].dead && !arena[cid].solved
								&& (!under_up || !any_safe || arena[cid].safe_vs_up)
								&& arena[cid].n < starved_n) {
								starved = cid;
								starved_n = arena[cid].n;
							}
						}
						if (starved != kInvalidNode) {
							env.step(arena[starved].action);
							cur_id = starved;
							continue;
						}
					}

					if (rng.u01() < static_ctx.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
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
						const double ch_m = ch.belief.mean();
						const double ts = ch.belief.sample(rng, tau);
						// 分层贝叶斯收缩仅作用于后验均值，完整保留未充分访问子节点的汤普森探索方差，根治单分支劫持 99% 预算！
						const double shrunk_ts = lam * ch_m + (1.0 - lam) * amu + (ts - ch_m);
						double sc = ch.has_best ? (det_blend * ch.best_v + (1.0 - det_blend) * shrunk_ts) : shrunk_ts;
						// 承受攻击且高度承压时：搜索偏好向消行阻断上涨 / 抵消攻击的求生路线倾斜
						if (up_threat) {
							if (ch.step_clear > 0) sc += 2.2;
							sc += 1.2 * static_cast<double>(ch.step_canceled);
						}
						if (sc > best_score) { best_score = sc; best = act_cids[i]; }
					}
					env.step(arena[best].action);
					cur_id = best;
					continue;
				}

				// 开放环随机路径
				pw::TetrisEnv::Action legal[20];
				std::uint32_t legal_meta[20]{};
				const int nl = env.fill_legal_actions_buf(legal, nullptr, 20, legal_meta, false, static_cast<int>(u.depth));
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
							if (!arena[cid].dead && !arena[cid].solved) {
								act_cids[nc++] = cid;
								if (arena[cid].safe_vs_up) any_safe = true;
							}
							break;
						}
					}
				}
				for (int k = 0; k < nl; ++k) if (!(seen_mask & (1U << k))) { first_untried = k; break; }

				if (nc == 0) {
					if (first_untried >= 0)
						return expand_and_plunge(cur_id, env, legal[first_untried], amu, p, horizon_depth, do_plunge, -1, 0.0, legal_meta[first_untried]);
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
				const std::size_t base_pw = static_ctx.schedule.pw_limit_for(lv, u.depth);
				const std::size_t eff_pw = high_alt
					? (std::max)(std::size_t{ 2 }, (std::min)(base_pw / 2 + 1, u.depth == 0 ? std::size_t{ 8 } : std::size_t{ 4 }))
					: base_pw;
				if (first_untried >= 0 && static_cast<std::size_t>(nc) < eff_pw) {
					return expand_and_plunge(cur_id, env, legal[first_untried], amu, p, horizon_depth, do_plunge, -1, 0.0, legal_meta[first_untried]);
				}
				if (rng.u01() < static_ctx.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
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
					const double ch_m = ch.belief.mean();
					const double ts = ch.belief.sample(rng, tau);
					const double shrunk_ts = lam * ch_m + (1.0 - lam) * amu + (ts - ch_m);
					double sc = ch.has_best ? (det_blend * ch.best_v + (1.0 - det_blend) * shrunk_ts) : shrunk_ts;
					if (up_threat) {
						if (ch.step_clear > 0) sc += 2.2;
						sc += 1.2 * static_cast<double>(ch.step_canceled);
					}
					if (sc > best_score) { best_score = sc; best = act_cids[i]; }
				}
				env.step(arena[best].action);
				cur_id = best;
			}
			return cur_id;
		}

		// 满视界等深度模式下（纯启发与 Full-NNUE 统一）所有路径均对齐至 det_horizon，零人为每步扣分
		static double estimate_root_prior(const pw::TetrisEnv& /*base_env*/) noexcept {
			return 0.0;
		}

		void run(const pw::TetrisEnv& root_env, std::size_t budget, std::chrono::steady_clock::time_point deadline) {
			pw::TetrisEnv base_env = root_env;
			base_env.reset_search_path();
			base_env.enable_virtual_garbage();
			pw::detail::tls_horizon_tt.next_gen();
			const double root_board = base_env.leaf_board_score();
			const double root_prior = estimate_root_prior(base_env);
			last_root_board = root_board;
			last_root_prior_rate = root_prior;

			const auto [inh_n, inh_v, inh_md] = dyn.prepare_root(base_env, budget, root_board, root_prior);
			inherited_nodes = inh_n;
			inherited_visits = inh_v;
			max_depth = inh_md;
			root_expanded = 0;
			new_sims = 0;
			pruned_dead = 0;
			auto& arena = dyn.arena();
			constexpr std::uint32_t rid = 0;

			const auto t_start = std::chrono::steady_clock::now();
			const auto total_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - t_start).count();
			const bool use_horizon_solver = true;
			const std::size_t det_horizon = static_cast<std::size_t>(base_env.max_det_depth());
			const std::size_t tree_cap_depth = det_horizon - 1;
			double time_p = 0.0;
			pw::TetrisEnv sim = base_env;

			for (std::size_t t = 0; t < budget; ++t) {
				if (arena[rid].dead || arena[rid].solved) break; // 根节点已证死或确定性视界已完全求解时提前结束
				if (t > 0 && (t & 31U) == 0U) {
					const auto now = std::chrono::steady_clock::now();
					if (now >= deadline) break;
					if (total_us > 500) {
						const auto el_us = std::chrono::duration_cast<std::chrono::microseconds>(now - t_start).count();
						time_p = double(el_us) / double(total_us);
					}
				}
				const double sim_p = (budget <= 1) ? 0.0 : (double(t) / double(budget));
				const double p = std::clamp((std::max)(sim_p, time_p), 0.0, 1.0 - 1e-6);
				sim.copy_sim_from(base_env);
				sim.set_seed(rng());
				const std::uint32_t lid = select(rid, sim, p, static_ctx.schedule.tau(p), tree_cap_depth, use_horizon_solver);
				max_depth = (std::max)(max_depth, arena[lid].depth);
				for (std::size_t s = 0; !sim.is_terminal() && s < static_ctx.rollout_max_depth; ++s)
					sim.step(sim.rollout_action(rng));

				// 确定性视界终层（depth == det_horizon - 1）单次精确 1-ply 极值求解（等价满 7 层无遗漏战术前瞻！）
				double r0 = 0.0;
				bool det_leaf = !sim.saw_stochastic();
				if (use_horizon_solver && !arena[lid].dead && !arena[lid].solved
					&& arena[lid].depth >= tree_cap_depth) {
					bool all_dead_next = false;
					r0 = sim.best_1ply_horizon(root_board, root_prior, &all_dead_next);
					max_depth = (std::max)(max_depth, det_horizon);
					if (all_dead_next) {
						arena[lid].dead = true;
						arena[lid].terminal = true;
						arena[lid].solved = true;
						arena[lid].has_best = false;
						arena[lid].best_v = -1e30;
						++pruned_dead;
						propagate_dead(arena[lid].parent);
					}
					else {
						if (det_leaf) {
							arena[lid].best_v = r0;
							arena[lid].has_best = true;
						}
						arena[lid].solved = true;
						propagate_solved(arena[lid].parent);
					}
				}
				else {
					r0 = sim.evaluate_fair(root_board, root_prior);
					if (!arena[lid].dead && det_leaf) {
						if (!arena[lid].has_best || r0 > arena[lid].best_v) {
							arena[lid].best_v = r0;
							arena[lid].has_best = true;
						}
					}
					else if (arena[lid].dead) {
						arena[lid].has_best = false;
						arena[lid].best_v = -1e30;
					}
				}
				arena[lid].belief.update(r0);
				arena[lid].n += 1;

				for (std::uint32_t cid = arena[lid].parent; cid != kInvalidNode; cid = arena[cid].parent) {
					TreeNode& u = arena[cid];
					double best_ch = -1e30;
					bool found_ch = false;
					for (std::uint32_t ch_id = u.first_child; ch_id != kInvalidNode; ch_id = arena[ch_id].next_sibling) {
						const TreeNode& ch = arena[ch_id];
						if (!ch.dead && ch.has_best && ch.best_v > best_ch) {
							best_ch = ch.best_v;
							found_ch = true;
						}
					}
					if (found_ch) { u.best_v = best_ch; u.has_best = true; }
					else { u.has_best = false; u.best_v = -1e30; }
					const double v_back = (det_leaf && u.has_best) ? (0.70 * u.best_v + 0.30 * r0) : r0;
					u.belief.update(v_back);
					u.n += 1;
				}
				++new_sims;
			}
			stats.clear();
			for (std::uint32_t cid = arena[rid].first_child; cid != kInvalidNode; cid = arena[cid].next_sibling) {
				const TreeNode& ch = arena[cid];
				++root_expanded;
				stats.push_back(ActionStats{ ch.action, ch.n, ch.belief.ci95(), ch.belief, ch.dead, {}, ch.best_v, ch.has_best, ch.root_pol_bonus });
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
		bool can180 = true;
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
		double pw_coef = 2.0;
		double n0_max = 4.0;
		const NNUEEngine* nnue = nullptr;
		bool leaf_only_nnue = false;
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
			state.upAtt, state.b2b ? 1 : 0, static_cast<int>(state.combo), state.dySpawn,
			cfg.search_seed, cfg.nnue, false, cfg.leaf_only_nnue, state.can180);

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
			path = Search::make_path(state.cur(), *best_land_, state.field(), state.path_sd, state.can180);
		}
		else {
			const auto holdNode = TetrisNode::spawn(state.hold != Piece::None ? state.hold : state.bag()[0], &state.field(), state.dySpawn);
			out.migrate = holdNode;
			out.landpoint = *best_land_;
			path = Search::make_path(holdNode, *best_land_, state.field(), state.path_sd, state.can180);
			path.insert(path.begin(), Oper::Hold);
		}
		out.pathCost = static_cast<int>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
		if (path.empty()) return std::nullopt;
		return path;
	}
};
