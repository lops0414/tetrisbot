// ============================================================================
//  Tetris:Core —— 位并行搜索 / 路径规划 / 缓存加速 PW-HBTS / Env / 调度器
// ============================================================================
export module Tetris:Core;

export import std;
import traits;
import :Base;
import :NNUE;
export import :Eval;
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
	// 对齐 ref/pw-hbts-mcts.hpp:135：校准先验尺度 var0=64 (sigma0=8) 并移除永久 0.25*var0 噪声地板，
	// 消除 15 分永久噪声地板的同时保持充分早期探索，不因过度贪心触发早期暴毙！
	double mu0 = 0.0, n0 = 0.0, var0 = 64.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;

	void init_root() noexcept { mu0 = Cont ? 0.0 : 0.5; n0 = Cont ? 0.0 : 2.0; var0 = Cont ? 64.0 : 1.0; obs_n = obs_sum = obs_m2 = 0.0; }
	void init_child(double m, double s, double pv) noexcept {
		mu0 = Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4);
		n0 = (std::max)(1.0, s); var0 = (std::max)(1e-4, pv); obs_n = obs_sum = obs_m2 = 0.0;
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
		return (std::max)(emp, 1e-4);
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

struct SearchParams {
	// 1) 爆发超线性激励与节奏护栏（保留 7-ply 反空摆单测底线，CMA-ES 可按胜率自由调节）
	double burst_lin = 0.28, burst_quad = 0.03;
	int tempo_dry_start = 5;
	double tempo_dry_lin = 1.20, tempo_dry_quad = 0.35;
	double tempo_atk_pen = 0.95;

	// 2) NNUE 融合门控（固化 Wave-1 冠军无泄漏残差配比：175k sims/s，APP+0.035 / APL+0.083）
	double nn_heur_leaf_scale = 0.92;
	double nn_leaf_pol_scale = 0.00;
	double nn_leaf_val_scale = 1.24;
	double nn_leaf_cap = 3.18;
	double nn_prior_heur_w = 0.53;
	double nn_prior_pol_w = 1.82;
	double nn_prior_val_w = 0.50;
	double nn_root_pol_scale = 0.20;
	double nn_root_pol_cap = 0.80;
	int nn_max_depth = 2;
	bool nn_horizon_enable = false;

	// 3) 纯 PW-HBTS 搜索超参（对齐 ref 校准后保持充分探索防早毙，严守 RULE-12 / RULE-15）
	double spread_c = 0.18;
	double bv_w_base = 0.49, bv_w_prog = 0.20;
	double getbest_bv_w = 0.81;
	int d0_min_top_cap = 29, d0_check_lim = 6;
	int d1_min_top_cap = 8, d1_check_lim = 4;
	int d2_min_top_cap = 4, d2_check_lim = 3;
	int inherit_n_cap = 10;
};

struct Schedule {
	double omega = 0.68, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
	double n0_min = 1.0, n0_max = 4.0, child_n0_cap = 2.0, pw_coef = 2.0, pw_pow = 0.42;
	double anytime_eps_coef = 0.12; // 严格 >= 0.03 守住 C10 无限时间完备性，将 5 层复合随机脱轨率从 36.2% 降至 ~14% 且防贪心早毙！
	// 分层无上界幂律渐进加宽系数（pw_d*_pow 强约束 >= 0.16，严守 RULE-15 C7/C10 完备性）
	double pw_d0_c = 1.52, pw_d0_pow = 0.35;
	double pw_d1_c = 1.25, pw_d1_pow = 0.31;
	double pw_d2_c = 1.08, pw_d2_pow = 0.28;
	double pw_d3_c = 1.00, pw_d3_pow = 0.26;

	double tau(double p) const noexcept { return (std::min)(tau_max, std::pow(1.0 - p, -omega)); }
	double kappa(double p, std::size_t n) const noexcept {
		return (std::min)(kappa_max, kappa0 * (std::min)(std::pow(1.0 - p, -eta), std::sqrt(n + 1.0)));
	}
	double n0_meta(double p) const noexcept { return n0_min + (n0_max - n0_min) * p; }
	double n0_child(double p, std::size_t pn) const noexcept {
		return (std::min)(n0_min + (child_n0_cap - n0_min) * p, (std::max)(1.0, 0.25 * pn));
	}
	std::size_t pw_limit(std::size_t n) const noexcept {
		const double pc = (std::max)(0.70, pw_coef);
		const double pp = (std::max)(0.16, pw_pow);
		return (std::max)(std::size_t{ 1 }, static_cast<std::size_t>(std::ceil(pc * std::pow(n + 1.0, pp))));
	}
	std::size_t pw_limit_for(std::size_t n, std::size_t depth) const noexcept {
		// C7/C10 无限时间渐近完备：严格无上界幂律渐进加宽（禁止 std::min 硬封顶），
		// 100ms 常用预算下宽度收敛在 ~17/11/8/6 保障深搜聚焦，n -> ∞ 时严格发散确保全节点无遗漏展开！
		if (depth == 0) {
			return (std::max)(std::size_t{ 5 },
				static_cast<std::size_t>(std::ceil((std::max)(0.70, pw_d0_c) * std::pow(n + 1.0, (std::max)(0.16, pw_d0_pow)))));
		}
		if (depth == 1) {
			return (std::max)(std::size_t{ 3 },
				static_cast<std::size_t>(std::ceil((std::max)(0.70, pw_d1_c) * std::pow(n + 1.0, (std::max)(0.16, pw_d1_pow)))));
		}
		if (depth == 2) {
			return (std::max)(std::size_t{ 2 },
				static_cast<std::size_t>(std::ceil((std::max)(0.70, pw_d2_c) * std::pow(n + 1.0, (std::max)(0.16, pw_d2_pow)))));
		}
		return (std::max)(std::size_t{ 2 },
			static_cast<std::size_t>(std::ceil((std::max)(0.70, pw_d3_c) * std::pow(n + 1.0, (std::max)(0.16, pw_d3_pow)))));
	}
};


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
	void set_search_params(const SearchParams& sp) noexcept { search_params_ = sp; }
	[[nodiscard]] const SearchParams& search_params() const noexcept { return search_params_; }
	// 极简高速重置（跳过每次模拟不变的 weights_/search_params_ 与 22 项对局统计计数器，拷贝量 ~1136B -> ~240B）
	void copy_sim_from(const TetrisEnv& src) noexcept {
		map_ = src.map_;
		cur_ = src.cur_;
		hold_ = src.hold_;
		can_hold_ = src.can_hold_;
		top_out_ = src.top_out_;
		dead_from_rise_ = src.dead_from_rise_;
		messy_ = src.messy_;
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
		cur_det_ = src.cur_det_;
		hold_det_ = src.hold_det_;
		det_horizon_ = src.det_horizon_;
		dy_spawn_ = src.dy_spawn_;
		up_att_ = src.up_att_;
		risen_garb_ = src.risen_garb_;
		b2b_ = src.b2b_;
		combo_ = src.combo_;
		last_gcol_ = src.last_gcol_;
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
		cur_det_ = true;
		hold_det_ = true;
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
	// 移除 dry_streak_ 以根治 TetrisDelegator::run 每次重建 env 导致静默步 0% 继承率 Bug！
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

	// 零堆分配两阶段评估筛选：Stage A 纯启发初筛全部 ~60 落点 -> Stage B 深度感知 Residual NNUE 重排
	// 通过 out_has_more 忠实回报是否存在热缓存外剩余合法落点，供 C7/C10 惰性溢出展开确保零遗漏！
	int fill_legal_actions_buf(Action* out, double* out_scores, int cap, std::uint32_t* out_meta = nullptr,
		bool force_heuristic = false, int node_depth = 0, float* out_pol_bonus = nullptr,
		bool* out_has_more = nullptr) const noexcept {
		g_legal_calls.fetch_add(1, std::memory_order_relaxed);
		if (out_has_more) *out_has_more = false;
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
		const bool use_full_nn = (!force_heuristic && full_nnue_ != nullptr && !leaf_only_nnue_ && node_depth <= search_params_.nn_max_depth);
		const int max_ts_iters = (node_depth == 0) ? 2 : 1;
		const auto pre_hs = detail::compute_fast_hole_stats(map_);
		const int pre_roof_h = pre_hs.roof_holes, pre_raw_h = pre_hs.raw_holes, pre_top_blk = pre_hs.top_hole_blk;
		// 预先提取 uh=0/1 两种出块队列上下文，消除循环内 60× 重复调用 next_preview_after()
		Piece pre_nh_p[2]{}, pre_ncur_p[2]{};
		std::array<Piece, 5> pre_nq_p[2]{};
		for (int uh = 0; uh < 2; ++uh) pre_nq_p[uh] = next_preview_after(uh != 0, pre_nh_p[uh], pre_ncur_p[uh]);

		const bool use_eval_tt = true;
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

		// 选出 <= 32 决赛候选（root <= 32；depth 1..2 <= 16；depth >= 3 <= 12 以保留深层多步构筑落点）
		const int max_pick = (node_depth == 0) ? 32 : ((node_depth <= 2) ? 16 : 12);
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
				const double hw = std::clamp(search_params_.nn_prior_heur_w, 0.05, 1.0);
				picked[i].v = (1.0 - (1.0 - hw) * w_nn) * rel_heur
					+ w_nn * (search_params_.nn_prior_pol_w * rel_pol + search_params_.nn_prior_val_w * rel_val);
				picked[i].pol_bonus = static_cast<float>(w_nn * std::clamp(
					search_params_.nn_root_pol_scale * rel_pol,
					-search_params_.nn_root_pol_cap, search_params_.nn_root_pol_cap));
			}
		}

		std::sort(picked, picked + keep_n, sa_better);
		keep_n = (std::min)(keep_n, cap);
		if (out_has_more) *out_has_more = (rn > keep_n);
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
			if (hold_ == Piece::None) {
				// 空 Hold 实际打出 q_[0] 并把 cur_ 存入 Hold，再抽 q_[1] 成为下一块 cur_：精确追踪两步确定性，防止地平线泄漏！
				if ((q_det_mask_ & 1U) == 0U) stochastic_path_ = true;
				hold_ = cur_;
				hold_det_ = cur_det_;
				shift_q();
				cur_det_ = (q_det_mask_ & 1U) != 0U;
				cur_ = q_[0];
				shift_q();
			}
			else {
				if (!hold_det_) stochastic_path_ = true;
				hold_ = cur_;
				hold_det_ = cur_det_;
				cur_det_ = (q_det_mask_ & 1U) != 0U;
				cur_ = q_[0];
				shift_q();
			}
		}
		else {
			if (!cur_det_) stochastic_path_ = true;
			cur_det_ = (q_det_mask_ & 1U) != 0U;
			cur_ = q_[0];
			shift_q();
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
		// 严格 waste-T 定义：未打出 T-Spin Double(2) / Triple(3) 且非 PC 的 T 块记为浪费
		if (act.land.type == Piece::T && !pc && !(spin == 2 && clear >= 2)) ++waste_t_;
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

		int pre_roof_h = -1, pre_raw_h = -1;
		int post_roof_h = 0, post_raw_h = 0, post_self_h = 0;
		if (clear > 0) {
			pre_roof_h = 0; pre_raw_h = 0;
			for (int x = 0; x < kWidth; ++x) {
				if (pre_top[x] <= 1) continue;
				const std::uint64_t col = pre_cols[x];
				const std::uint64_t empty = (~col) & ((1ULL << pre_top[x]) - 1ULL);
				if (!empty) continue;
				pre_raw_h += std::popcount(empty);
				if (const std::uint64_t rh = empty & (col >> 1)) pre_roof_h += std::popcount(rh);
			}
			const auto post_hs = detail::compute_fast_hole_stats(map_);
			post_roof_h = post_hs.roof_holes;
			post_raw_h = post_hs.raw_holes;
			post_self_h = post_hs.self_holes;
		}
		double step_acc = evaluate_action(act.land, act.use_hold, clear,
			pre_b2b > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, pre_pend, mh, weights_, burned,
			post_roof_h, rose_lines, post_raw_h, post_self_h, pre_roof_h, pre_raw_h);
		// 平滑正收益时间折扣（消除 combo==2 的 +1000 断崖绕路激励，长连击 >=3 仅温和减半折扣）
		if (step_acc > 0.0 && search_depth_ > 0) {
			static constexpr double kDisc[10] = { 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
			const double d0 = kDisc[(std::min)(9, search_depth_)];
			step_acc *= (st.combo >= 3) ? (0.5 * (1.0 + d0)) : d0;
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

	// 搜索开始前清零路径累计动作分与搜索深度（保留跨真实步的 dry_streak_ 与精确 q_det_mask_）
	void reset_search_path() noexcept {
		search_acc_ = 0.0;
		last_step_acc_ = 0.0;
		search_depth_ = 0;
		path_attack_ = 0;
		path_start_holes_ = holes();
		path_start_mh_ = map_.roof + risen_garb_;
		stochastic_path_ = false;
		cur_det_ = true;
		hold_det_ = true;
		if (q_det_mask_ == 0U) q_det_mask_ = 0x1FU;
		const int rem_known = (known_len_ > known_i_) ? static_cast<int>(known_len_ - known_i_) : 0;
		det_horizon_ = static_cast<std::uint8_t>((std::min)(7, 6 + rem_known));
	}

	// 集中高爆发超线性激励 + 反空摆节奏护栏（全参数接入 SearchParams 闭环进化，杜绝硬编码逼碎单消）
	[[nodiscard]] double chain_tempo_penalty(int d, int chain_atk, int dry, int post_raw_holes,
		int eff_mh, int rem_garb, bool pc_runway) const noexcept {
		double pen = 0.0;
		// 1) 7-ply 真实高爆发 (>=10 攻击) 超线性奖励
		if (chain_atk >= 10) {
			const double ex = static_cast<double>((std::min)(chain_atk, 28) - 9);
			pen += search_params_.burst_lin * ex + search_params_.burst_quad * ex * ex;
		}
		// 2) 反空摆节奏护栏（保开局/中盘压迫力，绝不被动挨打）
		const int holes_cut = (std::max)(0, path_start_holes_ - post_raw_holes);
		const bool genuine_dig = (holes_cut >= 2 && eff_mh < path_start_mh_);
		const double relief = pc_runway ? 0.0 : (genuine_dig ? 0.45 : 1.0);
		const double pres = 1.0 + (eff_mh >= 10 ? 0.35 : 0.0) + (rem_garb > 0 ? 0.45 : 0.0);
		const int ds = (std::max)(3, search_params_.tempo_dry_start);
		if (dry >= ds && (search_params_.tempo_dry_lin > 0.0 || search_params_.tempo_dry_quad > 0.0)) {
			const double over = static_cast<double>(dry - (ds - 1));
			pen -= relief * pres * (search_params_.tempo_dry_lin * over + search_params_.tempo_dry_quad * over * over);
		}
		if (d >= 5 && search_params_.tempo_atk_pen > 0.0) {
			const double tgt = ((eff_mh >= 11 || rem_garb > 0) ? 4.5 : 3.5) * (static_cast<double>((std::min)(d, 7)) / 7.0);
			if (static_cast<double>(chain_atk) < tgt && holes_cut < 3) {
				pen -= relief * search_params_.tempo_atk_pen * (tgt - static_cast<double>(chain_atk));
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
		const bool use_full_nn = (full_nnue_ != nullptr && !leaf_only_nnue_ && search_params_.nn_horizon_enable);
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
		// 当启用终层 Residual NNUE 时转入独立栈帧，避免默认快路径零初始化 5KB HCand[20] 并触发 __chkstk
		if (use_full_nn) {
			return best_1ply_horizon_nn(root_board, prior_rate, base_v, hkey, raw, rn, out_all_dead);
		}
		static constexpr double kDisc[10] = { 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
		const double disc = kDisc[(std::min)(9, search_depth_)];
		const bool under_up = (up_att_ > 0);
		Piece pre_nh_p[2]{}, pre_ncur_p[2]{};
		std::array<Piece, 5> pre_nq_p[2]{};
		for (int uh = 0; uh < 2; ++uh) pre_nq_p[uh] = next_preview_after(uh != 0, pre_nh_p[uh], pre_ncur_p[uh]);

		double best_safe = -1e30, best_any = -1e30;
		bool any_safe = false, any_alive = false;
		const auto pre_hs_h = detail::count_hole_stats_ext(map_);
		const int pre_roof_h = pre_hs_h.roof, pre_raw_h = pre_hs_h.raw;
		const bool forbid_empty_hold = (hold_ == Piece::None && (q_det_mask_ & 1U) == 0U);
		for (int i = 0; i < rn; ++i) {
			const Action& act = raw[i];
			if (forbid_empty_hold && act.use_hold) continue;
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
			const int tot_risen = risen_garb_ + imm_rise;
			const int eff_mh = nm.roof + tot_risen;
			int sroof = 0;
			for (int x = 3; x <= 6; ++x) if (nm.top[x] > sroof) sroof = nm.top[x];

			const int uh = act.use_hold ? 1 : 0;
			const Piece nh = pre_nh_p[uh];
			const Piece ncur = pre_ncur_p[uh];
			const auto& nq = pre_nq_p[uh];
			const bool spawn_blocked = (nm.roof >= spawn_y() - 2)
				&& ((ncur != Piece::None)
					? !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm)
					: (sroof >= spawn_y() || !TetrisNode::spawn(Piece::T, &nm, dy_spawn_).check(nm)));
			const bool lethal_now = (eff_mh >= kVisibleH + 4) || spawn_blocked
				|| (tot_risen > 0 && (eff_mh >= kVisibleH + 1 || sroof + tot_risen >= spawn_y()));
			if (lethal_now) continue;

			any_alive = true;
			const bool safe_up = !under_up || (clear > 0 || (nm.roof + risen_garb_ + rem <= kVisibleH + 1 && sroof + risen_garb_ + rem <= spawn_y()));
			const auto hs = detail::compute_fast_hole_stats(nm);
			double step_acc = evaluate_action(act.land, act.use_hold, clear,
				b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned,
				hs.roof_holes, imm_rise, hs.raw_holes, hs.self_holes, pre_roof_h, pre_raw_h);
			if (step_acc > 0.0) step_acc *= (st.combo >= 3) ? (0.5 * (1.0 + disc)) : disc;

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
			double terrain = evaluate_board_map(nm, eff_mh, st.b2b > 0, st.combo, rem,
				nh, ncur, nq, bag_mask_, weights_, nullptr, 1, &hs, true) / 100.0;
			if (tot_risen >= 3 && eff_mh >= 15 && terrain > 0.0) terrain /= (1.0 + 0.15 * double(tot_risen));
			const double v = fair_node_score(acc_eff, terrain, root_board, next_d, prior_rate);
			if (safe_up) {
				any_safe = true;
				if (v > best_safe) best_safe = v;
			}
			if (v > best_any) best_any = v;
		}
		if (!any_alive) {
			if (out_all_dead) *out_all_dead = true;
			detail::tls_horizon_tt.store(hkey, 0.0, true);
			return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(next_d));
		}
		if (out_all_dead) *out_all_dead = false;
		const double res_v = any_safe ? best_safe : best_any;
		detail::tls_horizon_tt.store(hkey, res_v - base_v, false);
		return res_v;
	}

	// 独立栈帧的终层 Top-10 Residual NNUE 精排路径（仅 nn_horizon_enable=true 时调用）
	[[nodiscard]] double best_1ply_horizon_nn(double root_board, double prior_rate, double base_v,
		std::uint64_t hkey, const Action* raw, int rn, bool* out_all_dead) const noexcept {
		const int next_d = search_depth_ + 1;
		static constexpr double kDisc[10] = { 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
		const double disc = kDisc[(std::min)(9, search_depth_)];
		const bool under_up = (up_att_ > 0);
		Piece pre_nh_p[2]{}, pre_ncur_p[2]{};
		std::array<Piece, 5> pre_nq_p[2]{};
		for (int uh = 0; uh < 2; ++uh) pre_nq_p[uh] = next_preview_after(uh != 0, pre_nh_p[uh], pre_ncur_p[uh]);

		const double kHeurLeafScale = search_params_.nn_heur_leaf_scale;
		const double kNnPolScale = search_params_.nn_leaf_pol_scale;
		const double kNnValScale = search_params_.nn_leaf_val_scale;
		const double kNnLeafCap = (std::max)(0.0, search_params_.nn_leaf_cap);

		struct HCand {
			int idx = 0;
			double heur_v = -1e30, acc_eff = 0.0, heur_terrain = 0.0;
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
		bool any_safe = false, any_alive = false;
		const auto pre_hs_h = detail::count_hole_stats_ext(map_);
		const int pre_roof_h = pre_hs_h.roof, pre_raw_h = pre_hs_h.raw;
		const bool forbid_empty_hold = (hold_ == Piece::None && (q_det_mask_ & 1U) == 0U);
		for (int i = 0; i < rn; ++i) {
			const Action& act = raw[i];
			if (forbid_empty_hold && act.use_hold) continue;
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
			const bool spawn_blocked = (nm.roof >= spawn_y() - 2)
				&& ((ncur != Piece::None)
					? !TetrisNode::spawn(ncur, &nm, dy_spawn_).check(nm)
					: (sroof >= spawn_y() || !TetrisNode::spawn(Piece::T, &nm, dy_spawn_).check(nm)));
			const bool lethal_now = (eff_mh >= kVisibleH + 4) || spawn_blocked
				|| (tot_risen > 0 && (eff_mh >= kVisibleH + 1 || sroof + tot_risen >= spawn_y()));
			if (lethal_now) continue;

			any_alive = true;
			const bool safe_up = !under_up || (clear > 0 || (nm.roof + risen_garb_ + rem <= kVisibleH + 1 && sroof + risen_garb_ + rem <= spawn_y()));
			const auto hs = detail::compute_fast_hole_stats(nm);
			double step_acc = evaluate_action(act.land, act.use_hold, clear,
				b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned,
				hs.roof_holes, imm_rise, hs.raw_holes, hs.self_holes, pre_roof_h, pre_raw_h);
			if (step_acc > 0.0) step_acc *= (st.combo >= 3) ? (0.5 * (1.0 + disc)) : disc;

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
			const double heur_terrain = evaluate_board_map(nm, eff_mh, st.b2b > 0, st.combo, rem,
				nh, ncur, nq, bag_mask_, weights_, nullptr, 1, &hs, true) / 100.0;
			double terrain = kHeurLeafScale * heur_terrain;
			if (tot_risen >= 3 && eff_mh >= 15 && terrain > 0.0) terrain /= (1.0 + 0.15 * double(tot_risen));
			const double v = fair_node_score(acc_eff, terrain, root_board, next_d, prior_rate);
			const bool in_any = (n_any < kHTop || v > top_any[kHTop - 1].heur_v);
			const bool in_safe = safe_up && (n_safe < kHTop || v > top_safe[kHTop - 1].heur_v);
			if (safe_up) any_safe = true;
			if (in_any || in_safe) {
				HCand cand{ i, v, acc_eff, heur_terrain, eff_mh, tot_risen, clear, spin, st.b2b > 0 ? 1 : 0, st.combo, rem_after, pc, nm };
				if (in_any) insert_top10(top_any, n_any, cand);
				if (in_safe) insert_top10(top_safe, n_safe, cand);
			}
		}
		if (!any_alive) {
			if (out_all_dead) *out_all_dead = true;
			detail::tls_horizon_tt.store(hkey, 0.0, true);
			return -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(next_d));
		}
		if (out_all_dead) *out_all_dead = false;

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
			double w_nn = (nn_val <= 0.0 || c.eff_mh <= weights_.critical_height - 1) ? 1.0 : 0.45;
			if (c.tot_risen >= 4) w_nn = 0.0;
			else if (c.tot_risen >= 2) w_nn *= 0.25;
			double terrain = kHeurLeafScale * c.heur_terrain + w_nn * nn_val;
			if (c.tot_risen >= 3 && c.eff_mh >= 15 && terrain > 0.0) terrain /= (1.0 + 0.15 * double(c.tot_risen));
			const double v = fair_node_score(c.acc_eff, terrain, root_board, next_d, prior_rate);
			if (v > best_nn) best_nn = v;
		}
		detail::tls_horizon_tt.store(hkey, best_nn - base_v, false);
		return best_nn;
	}

	// 纯启发式 2D 盘面基座分（直连 evaluate_board_map，消除 Board::from 往返拷贝！）
	[[nodiscard]] double heuristic_board_score() const noexcept {
		if (top_out_) return -100.0;
		const int eff_mh = map_.roof + risen_garb_;
		const std::array<Piece, 5> prev_q = virtual_garbage_ ? det_preview_q() : q_;
		double v = evaluate_board_map(map_, eff_mh, b2b_ > 0, combo_, up_att_,
			hold_, cur_, prev_q, bag_mask_, weights_) / 100.0;
		if (risen_garb_ >= 3 && eff_mh >= 15 && v > 0.0) v /= (1.0 + 0.15 * double(risen_garb_));
		return v;
	}

	// 类型 2：纯最终叶节点地形分（Residual NNUE：精确 2D 启发式基座 + 校准后的 value 残差修正）
	[[nodiscard]] double terrain_score() const noexcept {
		if (top_out_) return -100.0;
		const int eff_mh = map_.roof + risen_garb_;
		const double heur_v = heuristic_board_score();
		if (full_nnue_ && (search_params_.nn_leaf_val_scale != 0.0 || search_params_.nn_leaf_pol_scale != 0.0)) {
			const double kHeurLeafScale = search_params_.nn_heur_leaf_scale;
			const double kNnPolScale = search_params_.nn_leaf_pol_scale;
			const double kNnValScale = search_params_.nn_leaf_val_scale;
			const double kNnLeafCap = (std::max)(0.0, search_params_.nn_leaf_cap);
			ensure_nnue_acc();
			const auto nq = next_ids();
			const auto out = full_nnue_->eval(nnue_acc_, map_.data, nnue_piece(cur_), nnue_piece(hold_), nq.data(),
				b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
				static_cast<std::uint8_t>((std::min)(9, up_att_)),
				static_cast<std::uint8_t>((std::min)(19, eff_mh)), nnue_meta_);
			const double nn_val = std::clamp(double(out.policy_logit) * kNnPolScale + double(out.value) * kNnValScale, -kNnLeafCap, kNnLeafCap);
			double w_nn = (nn_val <= 0.0 || eff_mh <= weights_.critical_height - 1) ? 1.0 : 0.45;
			if (risen_garb_ >= 4) w_nn = 0.0;
			else if (risen_garb_ >= 2) w_nn *= 0.25;
			return kHeurLeafScale * heur_v + w_nn * nn_val;
		}
		return heur_v;
	}

	[[nodiscard]] DualEval dual_eval() const noexcept {
		return DualEval{ search_acc_, terrain_score() };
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
		return fair_node_score(search_acc_ + tempo_pen, terrain_score(), root_board, search_depth_, prior_rate, horizon_smooth);
	}

	// 兼容入口：返回累计动作分 + 当前叶节点地形分
	[[nodiscard]] double evaluate_p0() const noexcept {
		if (top_out_) return -100.0;
		return search_acc_ + terrain_score();
	}

	void receive_garbage(int lines) noexcept { if (lines > 0) up_att_ += lines; }
	[[nodiscard]] std::size_t pieces() const noexcept { return pieces_; }
	[[nodiscard]] std::size_t lines() const noexcept { return lines_; }
	[[nodiscard]] std::size_t total_attack() const noexcept { return total_attack_; }
	[[nodiscard]] std::size_t total_sent() const noexcept { return total_sent_; }
	[[nodiscard]] std::size_t total_canceled() const noexcept { return total_canceled_; }
	[[nodiscard]] int pending_garbage() const noexcept { return up_att_; }
	[[nodiscard]] int max_height() const noexcept { return map_.roof + risen_garb_; }
	[[nodiscard]] const Weights& weights() const noexcept { return weights_; }
	void set_weights(const Weights& w) noexcept { weights_ = w; }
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
		else if (risen_garb_ > 0 && (map_.roof + risen_garb_ >= kVisibleH + 1 || spawn_roof() + risen_garb_ >= spawn_y()))
			top_out_ = true;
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
		// 1-ply 候选排序：零拷贝 2D 几何/TSlot 启发式基座 +（若加载）Residual NNUE 策略/价值残差修正
		const double step_acc = evaluate_action(act.land, act.use_hold, clear,
			b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh, weights_, burned,
			hs.roof_holes, imm_rise, hs.raw_holes, hs.self_holes, pre_roof_holes, pre_raw_holes);
		double terrain = evaluate_board_map(nm, eff_mh, st.b2b > 0, st.combo, rem, nh, ncur, nq, bag_mask_, weights_, &has_sp, max_ts_iters, &hs, use_tt);
		if (tot_risen >= 3 && eff_mh >= 15 && terrain > 0.0) terrain /= (1.0 + 0.15 * double(tot_risen));
		const double heur_1ply = (step_acc + terrain) / 100.0;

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
	bool cur_det_ = true, hold_det_ = true;
	int dy_spawn_ = 0, up_att_ = 0, risen_garb_ = 0, b2b_ = 0, combo_ = 0, last_gcol_ = 4;
	Weights weights_{};
	SearchParams search_params_{};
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
	pw::SearchParams params{};
};

// 4 字节无损紧凑动作编码（将 36B Action 压缩至 4B，100% 保真全部 SRS/T-Spin/SoftDrop/Hold 位）
struct CompactAction {
	std::uint32_t bits = 0U;

	static CompactAction pack(const pw::TetrisEnv::Action& a) noexcept {
		const std::uint32_t t = static_cast<std::uint32_t>(static_cast<int>(a.land.type) + 2) & 0xFU;
		const std::uint32_t x = static_cast<std::uint32_t>(a.land.x + 4) & 0xFU;
		const std::uint32_t y = static_cast<std::uint32_t>(a.land.y + 4) & 0x3FU;
		const std::uint32_t rs = static_cast<std::uint32_t>(a.land.rs) & 0x3U;
		const std::uint32_t st = static_cast<std::uint32_t>(std::clamp(a.land.step, 0, 63)) & 0x3FU;
		const std::uint32_t ts = static_cast<std::uint32_t>(static_cast<int>(a.land.typeTSpin) + 1) & 0x3U;
		const std::uint32_t fl = (a.use_hold ? 1U : 0U)
			| (a.land.mini ? 2U : 0U)
			| (a.land.spin ? 4U : 0U)
			| (a.land.lastRotate ? 8U : 0U)
			| (a.land.kick4 ? 16U : 0U);
		return CompactAction{ t | (x << 4) | (y << 8) | (rs << 14) | (st << 16) | (ts << 22) | (fl << 24) };
	}

	[[nodiscard]] pw::TetrisEnv::Action unpack() const noexcept {
		pw::TetrisEnv::Action a{};
		a.land.type = static_cast<Piece>(static_cast<int>(bits & 0xFU) - 2);
		a.land.x = static_cast<int>((bits >> 4) & 0xFU) - 4;
		a.land.y = static_cast<int>((bits >> 8) & 0x3FU) - 4;
		a.land.rs = static_cast<int>((bits >> 14) & 0x3U);
		a.land.step = static_cast<int>((bits >> 16) & 0x3FU);
		a.land.typeTSpin = static_cast<TSpinType>(static_cast<int>((bits >> 22) & 0x3U) - 1);
		a.use_hold = ((bits >> 24) & 1U) != 0U;
		a.land.mini = ((bits >> 25) & 1U) != 0U;
		a.land.spin = ((bits >> 26) & 1U) != 0U;
		a.land.lastRotate = ((bits >> 27) & 1U) != 0U;
		a.land.kick4 = ((bits >> 28) & 1U) != 0U;
		return a;
	}

	[[nodiscard]] bool matches(const pw::TetrisEnv::Action& a) const noexcept {
		const std::uint32_t k = (static_cast<std::uint32_t>(static_cast<int>(a.land.type) + 2) & 0xFU)
			| ((static_cast<std::uint32_t>(a.land.x + 4) & 0xFU) << 4)
			| ((static_cast<std::uint32_t>(a.land.y + 4) & 0x3FU) << 8)
			| ((static_cast<std::uint32_t>(a.land.rs) & 0x3U) << 14)
			| (a.use_hold ? (1U << 24) : 0U);
		return (bits & 0x0100FFFFU) == k;
	}
};

// 冷热分离动作缓存池：仅实际展开子节点的内节点按需分配（占全树 ~25-35%），65-75% 叶节点零缓存内存开销！
struct NodeCache {
	static constexpr int kMaxCached = 32;
	std::uint64_t cached_key = 0;
	std::array<CompactAction, kMaxCached> cached_acts{};
	std::array<float, kMaxCached> cached_priors{};
	std::array<float, kMaxCached> cached_pol_bonus{};
	std::array<std::uint32_t, kMaxCached> cached_meta{};
	std::array<std::uint32_t, kMaxCached> cached_cids{};

	void reset() noexcept {
		cached_key = 0;
		cached_pol_bonus.fill(0.0f);
	}
};

// 极紧凑热搜索树节点（120 字节，原 1840 字节缩小 15.3×，整棵 4000 节点活跃搜索树完整驻留 L2 缓存！）
struct TreeNode {
	using Action = pw::TetrisEnv::Action;
	static constexpr int kMaxCached = NodeCache::kMaxCached;

	pw::Belief<true> belief{};
	double best_v = -1e30;     // 确定性子树最优 Bellman 价值（避免探索坏兄弟拉低顶尖战术线）
	double edge_acc = 0.0;
	std::uint64_t post_key = 0;
	CompactAction action{};
	std::uint32_t parent = kInvalidNode;
	std::uint32_t first_child = kInvalidNode, next_sibling = kInvalidNode;
	std::uint32_t pv_child = kInvalidNode; // 显式追踪主变子节点，跨步继承不丢失既定战术路线！
	std::uint32_t cache_id = kInvalidNode; // 指向冷 NodeCache 池（叶节点保持 kInvalidNode 零开销）
	std::uint32_t n = 0;
	float root_pol_bonus = 0.0f;
	std::uint8_t depth = 0, cached_count = 0, next_untried = 0;
	std::uint8_t step_clear = 0, step_canceled = 0, step_attack = 0;
	bool has_best = false;
	bool solved = false;       // 确定性视界已求解标记（避免对已穷举/终层求解叶节点空转重复采样）
	bool terminal = false;
	bool dead = false;         // 死亡节点剪枝标记（自身顶死，或全部合法子节点均被证死）
	bool safe_vs_up = true;    // 面对 incoming 垃圾攻击（upAtt > 0）是否确保生存
	bool has_more_actions = false;

	void reset() noexcept {
		action = CompactAction{};
		parent = first_child = next_sibling = pv_child = cache_id = kInvalidNode;
		depth = cached_count = next_untried = 0;
		n = 0;
		best_v = -1e30;
		has_best = false;
		solved = false;
		terminal = false;
		dead = false;
		safe_vs_up = true;
		has_more_actions = false;
		step_clear = step_canceled = step_attack = 0;
		post_key = 0;
		edge_acc = 0.0;
		root_pol_bonus = 0.0f;
	}
};

export class TreeContext {
public:
	using Config = StaticSearchContext;
	static constexpr std::size_t kTreeNodeBytes = sizeof(TreeNode);

	struct ActionStats {
		pw::TetrisEnv::Action action;
		std::size_t visits = 0;
		pw::CredibleInterval ci{};
		pw::Belief<true> belief{};
		bool all_dead = false;
		pw::TetrisEnv::MoveDefenseInfo defense{};
		double best_v = -1e30;
		bool has_best = false;
		bool is_prev_pv = false;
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
					it->is_prev_pv = it->is_prev_pv || st.is_prev_pv;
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
			// C8 严格落实根节点访问次数置信度 (min_rel) + 贝叶斯置信下界 (LCB) + 跨步主变滞回（杜绝 1-visit 噪点翻盘与反复横跳！）
			const std::size_t min_rel = std::clamp(sum_visits / 24, std::size_t{ 4 }, std::size_t{ 64 });
			const double gbw = std::clamp(static_ctx.params.getbest_bv_w, 0.30, 0.95);
			auto score_root = [&](const ActionStats& s) noexcept -> double {
				const double conf = double(s.visits) / (double(s.visits) + 12.0);
				const double gbw_eff = gbw * conf;
				const double base = s.has_best ? (gbw_eff * s.best_v + (1.0 - gbw_eff) * s.ci.mean) : s.ci.mean;
				const double lcb = 0.15 * s.ci.std_dev;
				const double pol = static_cast<double>(s.root_pol_bonus) / (1.0 + double(s.visits) / 25.0);
				const double pv_hyst = s.is_prev_pv ? 0.20 : 0.0;
				return base - lcb + pol + pv_hyst;
			};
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
				// 5) 严格先验访问置信门控：未达 min_rel 的低访试探分支绝不可凭单次 best_v 抢劫高访主力分支！
				const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
				if (ra != rb) return ra;
				if (ra && rb) {
					const double la = score_root(a);
					const double lb = score_root(b);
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
	// 非静态动态树状态：双 Arena + 冷热分离 NodeCache 池（按需扩容 + 跨步 BFS 压缩继承）
	struct DynamicTree {
		std::array<std::vector<TreeNode>, 2> arenas;
		std::array<std::vector<NodeCache>, 2> cache_pools;
		std::vector<std::uint32_t> remap, bfs_old;
		int active = 0;
		std::size_t used = 0;
		std::size_t cache_used = 0;
		bool has_tree = false;
		double prev_prior_rate = 0.0;
		double prev_root_board = 0.0;

		std::vector<TreeNode>& arena() noexcept { return arenas[active]; }
		const std::vector<TreeNode>& arena() const noexcept { return arenas[active]; }
		NodeCache& cache(std::uint32_t cid) noexcept { return cache_pools[active][cid]; }
		const NodeCache& cache(std::uint32_t cid) const noexcept { return cache_pools[active][cid]; }

		void clear() noexcept {
			used = 0;
			cache_used = 0;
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

		std::uint32_t alloc_cache() noexcept {
			auto& cp = cache_pools[active];
			if (cache_used >= cp.size()) cp.resize((std::max)(cp.size() * 2 + 32, cache_used + 32));
			const auto id = static_cast<std::uint32_t>(cache_used++);
			cp[id].reset();
			return id;
		}

		// 返回 {inherited_nodes, inherited_visits, inherited_max_depth}
		std::tuple<std::size_t, std::size_t, std::size_t> prepare_root(
			const pw::TetrisEnv& root_env, std::size_t extra_budget, double new_root_board, double new_prior_rate,
			std::size_t inherit_n_cap = 8) {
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
						md = (std::max)(md, static_cast<std::size_t>(src[i].depth));
					}
					src[0].terminal = root_env.is_terminal();
					prev_prior_rate = new_prior_rate;
					prev_root_board = new_root_board;
					return { used, static_cast<std::size_t>(src[0].n), md };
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
					const auto& src_cp = cache_pools[active];
					auto& dst_cp = cache_pools[active ^ 1];
					std::size_t dst_cache_used = 0;

					const std::uint8_t base_depth = src[match].depth;
					const std::size_t inh_v = static_cast<std::size_t>(src[match].n);
					// 精确 Bellman 相对价值平移：V_new = V_old - edge_acc - (Phi_new - Phi_old) + rho_old
					const bool tier_changed = (std::abs(new_prior_rate - prev_prior_rate) > 1e-6);
					const double delta = -src[match].edge_acc - (new_root_board - prev_root_board) + prev_prior_rate;
					std::size_t md = 0;
					for (std::size_t ni = 0; ni < kept; ++ni) {
						const std::uint32_t oi = bfs_old[ni];
						TreeNode& out = dst[ni];
						out = src[oi];
						out.depth = (ni == 0) ? std::uint8_t{ 0 } : static_cast<std::uint8_t>(src[oi].depth - base_depth);
						out.parent = (ni == 0) ? kInvalidNode : remap[src[oi].parent];
						out.first_child = kInvalidNode;
						out.next_sibling = kInvalidNode;
						// 跨步平移后新增 1 块已知预览，保留全部动作缓存并重映射 pv_child，确保下回合优先复核既定主变！
						out.solved = false;
						out.has_best = false;
						out.best_v = -1e30;
						const std::uint32_t opv = src[oi].pv_child;
						out.pv_child = (opv != kInvalidNode && opv < used) ? remap[opv] : kInvalidNode;
						// 同步衰减访问计数 n（避免旧步 n=500+ 饿死新子节点与提前撑爆 eff_pw）
						const std::uint32_t n_cap = static_cast<std::uint32_t>((std::max)(std::size_t{ 2 }, inherit_n_cap));
						out.n = (std::min)(out.n, n_cap);
						if (tier_changed) {
							out.belief.damp_obs(2.0);
						}
						else {
							out.belief.damp_obs(static_cast<double>(n_cap));
							if (std::abs(delta) > 1e-9) out.belief.shift_mean(delta);
						}
						out.next_untried = 0;
						// 仅对根节点 (ni == 0) 丢弃旧缓存以便刷新全量 6 块预览 NNUE 候选并无损重连既有子树；
						// d1..d4 仅迁移已有 NodeCache 并重映射 cached_cids
						if (ni == 0) {
							out.cache_id = kInvalidNode;
							out.cached_count = 0;
							out.has_more_actions = false;
						}
						else if (src[oi].cache_id != kInvalidNode) {
							if (dst_cache_used >= dst_cp.size()) dst_cp.resize((std::max)(dst_cp.size() * 2 + 32, dst_cache_used + 32));
							const auto ncid = static_cast<std::uint32_t>(dst_cache_used++);
							dst_cp[ncid] = src_cp[src[oi].cache_id];
							for (int k = 0; k < out.cached_count; ++k) {
								const std::uint32_t oc = dst_cp[ncid].cached_cids[k];
								dst_cp[ncid].cached_cids[k] = (oc != kInvalidNode && oc < used) ? remap[oc] : kInvalidNode;
							}
							out.cache_id = ncid;
						}
						md = (std::max)(md, static_cast<std::size_t>(out.depth));
					}
					// 按 BFS 顺序重建兄弟链表（保证所有保留父子链接 100% 有效）
					for (std::size_t ni = 1; ni < kept; ++ni) {
						const std::uint32_t p = dst[ni].parent;
						dst[ni].next_sibling = dst[p].first_child;
						dst[p].first_child = static_cast<std::uint32_t>(ni);
					}
					dst[0].action = CompactAction{};
					dst[0].edge_acc = 0.0;
					dst[0].root_pol_bonus = 0.0f;
					dst[0].terminal = root_env.is_terminal();

					active ^= 1;
					used = kept;
					cache_used = dst_cache_used;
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
			cache_used = 0;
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

		// 按需为内节点构建冷动作缓存，返回合法动作数（0 表示无合法落点）
		int populate_node_cache(std::uint32_t uid, const pw::TetrisEnv& env, std::uint64_t key, bool relink_children) noexcept {
			auto& arena = dyn.arena();
			const std::uint8_t udepth = arena[uid].depth;
			pw::TetrisEnv::Action tmp_acts[NodeCache::kMaxCached]{};
			double raw_sc[NodeCache::kMaxCached]{};
			std::uint32_t tmp_meta[NodeCache::kMaxCached]{};
			float tmp_pol[NodeCache::kMaxCached]{};
			float* pol_ptr = (udepth <= 1) ? tmp_pol : nullptr;
			bool has_more = false;
			const int n = env.fill_legal_actions_buf(tmp_acts, raw_sc, NodeCache::kMaxCached, tmp_meta, false, static_cast<int>(udepth), pol_ptr, &has_more);
			if (n == 0) return 0;

			std::uint32_t cid = arena[uid].cache_id;
			if (cid == kInvalidNode) {
				cid = dyn.alloc_cache();
				arena[uid].cache_id = cid;
			}
			NodeCache& nc = dyn.cache(cid);
			nc.cached_key = key;
			arena[uid].cached_count = static_cast<std::uint8_t>(n);
			arena[uid].next_untried = 0;
			arena[uid].has_more_actions = has_more;
			const double top_sc = raw_sc[0];
			for (int i = 0; i < n; ++i) {
				nc.cached_acts[i] = CompactAction::pack(tmp_acts[i]);
				nc.cached_meta[i] = tmp_meta[i];
				nc.cached_cids[i] = kInvalidNode;
				nc.cached_priors[i] = static_cast<float>(std::clamp((raw_sc[i] - top_sc) * 0.25, -4.0, 0.0));
				nc.cached_pol_bonus[i] = pol_ptr ? tmp_pol[i] : 0.0f;
			}
			if (relink_children) {
				for (std::uint32_t existing = arena[uid].first_child; existing != kInvalidNode; existing = arena[existing].next_sibling) {
					const auto ea = arena[existing].action.unpack();
					for (int i = 0; i < n; ++i) {
						if (nc.cached_cids[i] == kInvalidNode && nc.cached_acts[i].matches(ea)) {
							nc.cached_cids[i] = existing;
							if (udepth == 0) arena[existing].root_pol_bonus = nc.cached_pol_bonus[i];
							break;
						}
					}
				}
			}
			return n;
		}

		// 死亡节点向上剪枝（参考 main 分支 prune_death_path）：
		// 当某父节点的全部候选动作均已展开且均为死亡节点时，将该父节点标记为必死并继续向上回溯剪枝
		void propagate_dead(std::uint32_t uid) noexcept {
			auto& arena = dyn.arena();
			while (uid != kInvalidNode) {
				TreeNode& u = arena[uid];
				if (u.dead) break;
				if (u.cache_id != kInvalidNode && dyn.cache(u.cache_id).cached_key != 0ULL) {
					if (u.has_more_actions) break;
					const NodeCache& nc = dyn.cache(u.cache_id);
					bool any_alive_or_untried = false;
					for (int i = 0; i < u.cached_count; ++i) {
						if (nc.cached_cids[i] == kInvalidNode) { any_alive_or_untried = true; break; }
					}
					if (!any_alive_or_untried) {
						for (std::uint32_t c = u.first_child; c != kInvalidNode; c = arena[c].next_sibling) {
							if (!arena[c].dead) { any_alive_or_untried = true; break; }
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

		void propagate_solved(std::uint32_t uid, bool exhaustive_overflow) noexcept {
			auto& arena = dyn.arena();
			while (uid != kInvalidNode) {
				TreeNode& u = arena[uid];
				if (u.solved || u.dead) break;
				if (u.cache_id == kInvalidNode || dyn.cache(u.cache_id).cached_key == 0ULL) break;
				if (exhaustive_overflow && u.has_more_actions) break;
				const NodeCache& nc = dyn.cache(u.cache_id);
				bool any_open = false;
				for (int i = 0; i < u.cached_count; ++i) {
					if (nc.cached_cids[i] == kInvalidNode) { any_open = true; break; }
				}
				if (!any_open) {
					for (std::uint32_t c = u.first_child; c != kInvalidNode; c = arena[c].next_sibling) {
						if (!arena[c].dead && !arena[c].solved) { any_open = true; break; }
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
			ch.action = CompactAction::pack(act);
			ch.parent = pid;
			ch.depth = static_cast<std::uint8_t>(arena[pid].depth + 1);
			ch.terminal = env.is_terminal();
			ch.dead = ch.terminal;
			ch.safe_vs_up = !ch.dead && safe_up;
			ch.step_clear = sc;
			ch.step_canceled = scan;
			ch.step_attack = satk;
			// 仅 d<=4 计算跨步继承指纹（叶层/极深层无需耗费 hash64，且保留多步完整继承链）
			ch.post_key = (ch.depth <= 4) ? env.inherit_key() : 0ULL;
			ch.edge_acc = env.last_step_acc();
			const std::uint32_t pcache = arena[pid].cache_id;
			ch.root_pol_bonus = (arena[pid].depth <= 1 && cache_slot >= 0 && pcache != kInvalidNode)
				? dyn.cache(pcache).cached_pol_bonus[cache_slot] : 0.0f;
			const double child_var0 = (arena[pid].n >= 4)
				? std::clamp(arena[pid].belief.var_scale(), 9.0, 64.0)
				: 64.0;
			ch.belief.init_child(amu + prior_delta, static_ctx.schedule.n0_child(p, arena[pid].n), child_var0);
			ch.next_sibling = arena[pid].first_child;
			arena[pid].first_child = cid;
			if (cache_slot >= 0 && pcache != kInvalidNode) dyn.cache(pcache).cached_cids[cache_slot] = cid;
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
				&& static_cast<std::size_t>(dyn.arena()[cid].depth) < horizon_depth && !env.is_terminal() && !env.saw_stochastic()) {
				const std::uint64_t key = env.cache_key();
				if (dyn.arena()[cid].cache_id == kInvalidNode) {
					const int n = populate_node_cache(cid, env, key, false);
					if (n == 0) {
						TreeNode& u = dyn.arena()[cid];
						u.terminal = true;
						u.dead = true;
						u.solved = true;
						u.has_best = false;
						u.best_v = -1e30;
						++pruned_dead;
						propagate_dead(u.parent);
						return cid;
					}
				}
				const TreeNode& u_ref = dyn.arena()[cid];
				if (u_ref.cache_id == kInvalidNode || u_ref.cached_count == 0) break;
				const NodeCache& nc = dyn.cache(u_ref.cache_id);
				if (nc.cached_key != key) break;
				const auto next_act = nc.cached_acts[0].unpack();
				const double next_prior = nc.cached_priors[0];
				const std::uint32_t next_meta = nc.cached_meta[0];
				const double next_amu = u_ref.belief.mean();
				dyn.arena()[cid].next_untried = 1;
				cid = expand(cid, env, next_act, next_amu, p, 0, next_prior, next_meta);
			}
			return cid;
		}

		// C7/C10 无遗漏展开：优先 O(1) 取热缓存下一未展开动作；热缓存耗尽且 has_more_actions=true 时惰性枚举剩余合法落点
		std::uint32_t expand_next_untried(std::uint32_t cur_id, pw::TetrisEnv& env, double amu, double p,
			std::size_t horizon_depth, bool do_plunge) noexcept {
			auto& u = dyn.arena()[cur_id];
			if (u.cache_id != kInvalidNode) {
				const NodeCache& nc = dyn.cache(u.cache_id);
				while (u.next_untried < u.cached_count && nc.cached_cids[u.next_untried] != kInvalidNode)
					++u.next_untried;
				if (u.next_untried < u.cached_count) {
					const int slot = u.next_untried++;
					const auto act = nc.cached_acts[slot].unpack();
					const double prior = nc.cached_priors[slot];
					const std::uint32_t meta = nc.cached_meta[slot];
					return expand_and_plunge(cur_id, env, act, amu, p, horizon_depth, do_plunge, slot, prior, meta);
				}
			}
			if (!u.has_more_actions) return kInvalidNode;
			pw::TetrisEnv::Action raw[160];
			const int rn = env.enumerate_raw_actions(raw, 160);
			int best_alive = -1, first_any = -1;
			for (int i = 0; i < rn; ++i) {
				bool exists = false;
				for (std::uint32_t c = dyn.arena()[cur_id].first_child; c != kInvalidNode; c = dyn.arena()[c].next_sibling) {
					if (dyn.arena()[c].action.matches(raw[i])) { exists = true; break; }
				}
				if (exists) continue;
				if (first_any < 0) first_any = i;
				if (!env.inspect_action(raw[i]).lethal_now) { best_alive = i; break; }
			}
			const int pick_idx = (best_alive >= 0) ? best_alive : first_any;
			if (pick_idx < 0) {
				dyn.arena()[cur_id].has_more_actions = false;
				return kInvalidNode;
			}
			return expand_and_plunge(cur_id, env, raw[pick_idx], amu, p, horizon_depth, do_plunge, -1, -2.0, 0xFFFFFFFFU);
		}

		std::uint32_t select(std::uint32_t rid, pw::TetrisEnv& env, double p, double tau,
			std::size_t horizon_depth, bool do_plunge, bool exhaustive_overflow = false) noexcept {
			auto& arena = dyn.arena();
			std::uint32_t cur_id = rid;
			const double det_blend = 0.55 * p * p;
			while (!arena[cur_id].terminal && !arena[cur_id].dead && !arena[cur_id].solved) {
				if (static_cast<std::size_t>(arena[cur_id].depth) >= horizon_depth) return cur_id;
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
				const std::uint64_t key = env.cache_key();
				const int cur_up = env.pending_garbage();
				const bool under_up = (cur_up > 0);
				const bool up_threat = under_up && (env.max_height() + cur_up >= env.spawn_y() - 1);

				// 快速路径：命中节点动作缓存（或首次进入该节点时按需分配 NodeCache 并记录 has_more_actions）
				if (arena[cur_id].cache_id == kInvalidNode) {
					const int n = populate_node_cache(cur_id, env, key, true);
					if (n == 0) {
						TreeNode& u = arena[cur_id];
						u.terminal = true;
						u.dead = true;
						u.solved = true;
						u.has_best = false;
						u.best_v = -1e30;
						++pruned_dead;
						propagate_dead(u.parent);
						return cur_id;
					}
				}

				TreeNode& u = arena[cur_id];
				const double amu = u.has_best ? (0.50 * u.best_v + 0.50 * u.belief.mean()) : u.belief.mean();
				if (u.cache_id != kInvalidNode && dyn.cache(u.cache_id).cached_key == key) {
					const NodeCache& u_nc = dyn.cache(u.cache_id);
					// O(已展开子节点数) 遍历全部子节点（无缝覆盖热缓存与惰性溢出子节点）
					std::uint32_t act_cids[160];
					int nc = 0, alive_total = 0, expanded_total = 0;
					bool any_safe = false;
					std::size_t lv = 0;
					for (std::uint32_t cid = u.first_child; cid != kInvalidNode; cid = arena[cid].next_sibling) {
						++expanded_total;
						lv += arena[cid].n;
						if (!arena[cid].dead) {
							++alive_total;
							if (!arena[cid].solved && nc < 160) {
								act_cids[nc++] = cid;
								if (arena[cid].safe_vs_up) any_safe = true;
							}
						}
					}
					while (u.next_untried < u.cached_count && u_nc.cached_cids[u.next_untried] != kInvalidNode)
						++u.next_untried;
					const bool has_cached_untried = (u.next_untried < u.cached_count);
					const bool has_untried = has_cached_untried || u.has_more_actions;

					// C7 无上界渐进加宽（高空温和收窄但同样无硬封顶，确保 lv -> ∞ 时 eff_pw -> ∞）
					const bool high_alt = (env.max_height() >= env.critical_height() - 2);
					const std::size_t base_pw = static_ctx.schedule.pw_limit_for(lv, u.depth);
					const std::size_t eff_pw = high_alt
						? (std::max)(std::size_t{ 2 }, base_pw / 2 + 1)
						: base_pw;

					// 无未求解活子节点：优先展开热缓存剩余动作；超出热缓存的惰性溢出动作仅在
					// (1) 全灭求生 alive_total==0、(2) 访问量已达无上界 eff_pw、或 (3) 无限时间穷举阶段 exhaustive_overflow 时展开，
					// 既 100% 保证 C7/C10 无遗漏完备性，又杜绝浅层低访深节点被 48 个劣质溢出动作拖死！
					if (nc == 0) {
						const bool allow_overflow_now = (alive_total == 0)
							|| exhaustive_overflow
							|| (static_cast<std::size_t>(expanded_total) < eff_pw);
						if (has_cached_untried || (u.has_more_actions && allow_overflow_now)) {
							if (const std::uint32_t nid = expand_next_untried(cur_id, env, amu, p, horizon_depth, do_plunge); nid != kInvalidNode)
								return nid;
						}
						if (alive_total == 0) {
							arena[cur_id].dead = true;
							arena[cur_id].terminal = true;
							arena[cur_id].solved = true;
							arena[cur_id].has_best = false;
							arena[cur_id].best_v = -1e30;
							++pruned_dead;
							propagate_dead(arena[cur_id].parent);
						}
						else {
							arena[cur_id].solved = true;
							propagate_solved(arena[cur_id].parent, exhaustive_overflow);
						}
						return cur_id;
					}
					if (under_up && any_safe) {
						int safe_nc = 0;
						for (int i = 0; i < nc; ++i) {
							if (arena[act_cids[i]].safe_vs_up) act_cids[safe_nc++] = act_cids[i];
						}
						if (safe_nc > 0) nc = safe_nc;
					}

					const bool can_expand = has_untried && static_cast<std::size_t>(expanded_total) < eff_pw;

					// 按无上界渐进加宽直接沿先验序展开下一动作（含超过 32 槽位的惰性溢出动作），避免高先验战术线被过度延后
					if (can_expand) {
						if (const std::uint32_t nid = expand_next_untried(cur_id, env, amu, p, horizon_depth, do_plunge); nid != kInvalidNode)
							return nid;
					}

					// 优先沿 d<=2 逐层复核上一步继承的主变子节点 pv_child（确保本步先在新 7 层视界下完整验证既定主变链！）
					if (u.depth <= 2 && p < 0.35 && u.pv_child != kInvalidNode) {
						const TreeNode& pvc = arena[u.pv_child];
						if (!pvc.dead && !pvc.solved && (!under_up || !any_safe || pvc.safe_vs_up)
							&& !pvc.has_best) {
							env.step(pvc.action.unpack());
							cur_id = u.pv_child;
							continue;
						}
					}

					// 有限预算冷启动最小样本均衡（仅作用于有限前序采样，不设上限阻断且与永不关闭的 C10 anytime_eps 互补，
					// 防止 100ms 有限预算下浅层单分支劫持 90% 算力而漏算多步 TSD/PC，对 n -> ∞ 渐近完备性零影响）
					if (u.depth <= 2 && p < 0.72
						&& (u.depth == 0 || (u.depth == 1 && lv >= 12) || (u.depth == 2 && lv >= 8))) {
						const auto& sp = static_ctx.params;
						const std::size_t min_top_v = (u.depth == 0)
							? (std::min)(static_cast<std::size_t>((std::max)(2, sp.d0_min_top_cap)), lv / 10 + 5)
							: ((u.depth == 1)
								? (std::min)(static_cast<std::size_t>((std::max)(2, sp.d1_min_top_cap)), lv / 8 + 2)
								: (std::min)(static_cast<std::size_t>((std::max)(1, sp.d2_min_top_cap)), lv / 6 + 2));
						std::uint32_t starved = kInvalidNode;
						std::size_t starved_n = min_top_v;
						const int lim_cfg = (u.depth == 0) ? sp.d0_check_lim : ((u.depth == 1) ? sp.d1_check_lim : sp.d2_check_lim);
						const int check_lim = (std::min)((std::max)(1, lim_cfg), static_cast<int>(u.cached_count));
						for (int i = 0; i < check_lim; ++i) {
							const std::uint32_t cid = u_nc.cached_cids[i];
							if (cid != kInvalidNode && !arena[cid].dead && !arena[cid].solved
								&& (!under_up || !any_safe || arena[cid].safe_vs_up)
								&& static_cast<std::size_t>(arena[cid].n) < starved_n) {
								starved = cid;
								starved_n = arena[cid].n;
							}
						}
						if (starved != kInvalidNode) {
							env.step(arena[starved].action.unpack());
							cur_id = starved;
							continue;
						}
					}

					// C10 Borel-Cantelli 渐近完备底线：ε(lv) = c / sqrt(lv + 1) 永不关闭（强约束 c >= 0.03），
					// 在全部活子节点间均匀探索，配合无上界 eff_pw(lv)->∞ 数学保证零遗漏、零饿死！
					const double eps_c = (std::max)(0.03, static_ctx.schedule.anytime_eps_coef);
					if (rng.u01() < eps_c / std::sqrt(double(lv) + 1.0)) {
						const std::uint32_t rc = act_cids[rng() % static_cast<unsigned>(nc)];
						env.step(arena[rc].action.unpack());
						cur_id = rc;
						continue;
					}

					// 鲁棒同层兄弟值域自适应 Bellman-Thompson 采样（采用上半区中位差抑制单个烂分支拉爆探索噪声）
					double ref_vals[160];
					double sib_hi = -1e30;
					for (int i = 0; i < nc; ++i) {
						const TreeNode& ch = arena[act_cids[i]];
						const double rv = ch.has_best ? ch.best_v : ch.belief.mean();
						ref_vals[i] = rv;
						if (rv > sib_hi) sib_hi = rv;
					}
					double sib_spread = 10.0;
					if (nc >= 2) {
						const int mid_idx = nc / 2;
						std::nth_element(ref_vals, ref_vals + mid_idx, ref_vals + nc);
						const double sib_med = ref_vals[mid_idx];
						sib_spread = std::clamp((sib_hi - sib_med) * 1.5, 3.0, 45.0);
					}
					const double log_lv = std::log(static_cast<double>(lv) + 2.0);
					const double bv_w = std::clamp(static_ctx.params.bv_w_base + static_ctx.params.bv_w_prog * p, 0.25, 0.98);
					const double sp_c = (std::max)(0.0, static_ctx.params.spread_c);

					const double kap = static_ctx.schedule.kappa(p, lv);
					std::uint32_t best = act_cids[0];
					double best_score = -1e30;
					for (int i = 0; i < nc; ++i) {
						const TreeNode& ch = arena[act_cids[i]];
						const double lam = double(ch.n) / (double(ch.n) + kap);
						const double ts = ch.belief.sample(rng, tau);
						// 严格对齐 ref:189 C5 层次贝叶斯收缩：同步收缩采样方差，修复 n=1 时 9× SNR 退化！
						const double shrunk_ts = lam * ts + (1.0 - lam) * amu;
						double sc = ch.has_best ? (bv_w * ch.best_v + (1.0 - bv_w) * shrunk_ts) : shrunk_ts;
						if (sp_c > 0.0) {
							sc += (sp_c * sib_spread * std::sqrt(log_lv / ((double(ch.n) + 1.0) * tau))) * std::abs(rng.normal());
						}
						if (up_threat) {
							if (ch.step_clear > 0) sc += 2.2;
							sc += 1.2 * static_cast<double>(ch.step_canceled);
						}
						if (sc > best_score) { best_score = sc; best = act_cids[i]; }
					}
					env.step(arena[best].action.unpack());
					cur_id = best;
					continue;
				}

				// 开放环随机路径（优先高先验序 + 溢出惰性全量枚举 + 无上界 PW + Virtual Meta-Arm + anytime_eps）
				pw::TetrisEnv::Action legal[32];
				std::uint32_t legal_meta[32]{};
				bool ol_has_more = false;
				const int nl = env.fill_legal_actions_buf(legal, nullptr, 32, legal_meta, false, static_cast<int>(u.depth), nullptr, &ol_has_more);
				if (nl == 0) return cur_id;
				std::uint32_t act_cids[160];
				int nc = 0, expanded_ol = 0, first_untried = -1;
				bool any_safe = false;
				std::size_t lv = 0;
				std::uint32_t seen_mask = 0;
				for (std::uint32_t cid = u.first_child; cid != kInvalidNode; cid = arena[cid].next_sibling) {
					bool matched = false;
					for (int k = 0; k < nl; ++k) {
						if (!(seen_mask & (1U << k)) && arena[cid].action.matches(legal[k])) {
							seen_mask |= (1U << k);
							matched = true;
							break;
						}
					}
					if (!matched) continue;
					++expanded_ol;
					lv += arena[cid].n;
					if (!arena[cid].dead && !arena[cid].solved && nc < 160) {
						act_cids[nc++] = cid;
						if (arena[cid].safe_vs_up) any_safe = true;
					}
				}
				for (int k = 0; k < nl; ++k) if (!(seen_mask & (1U << k))) { first_untried = k; break; }

				auto expand_ol_next = [&]() noexcept -> std::uint32_t {
					if (first_untried >= 0) {
						return expand_and_plunge(cur_id, env, legal[first_untried], amu, p, horizon_depth, do_plunge, -1, 0.0, legal_meta[first_untried]);
					}
					if (!ol_has_more) return kInvalidNode;
					pw::TetrisEnv::Action raw[160];
					const int rn = env.enumerate_raw_actions(raw, 160);
					for (int k = 0; k < rn; ++k) {
						bool exists = false;
						for (std::uint32_t c = dyn.arena()[cur_id].first_child; c != kInvalidNode; c = dyn.arena()[c].next_sibling) {
							if (dyn.arena()[c].action.matches(raw[k])) { exists = true; break; }
						}
						if (!exists)
							return expand_and_plunge(cur_id, env, raw[k], amu, p, horizon_depth, do_plunge, -1, -2.0, 0xFFFFFFFFU);
					}
					return kInvalidNode;
				};
				const bool ol_untried = (first_untried >= 0) || ol_has_more;

				if (nc == 0) {
					if (ol_untried) {
						if (const std::uint32_t nid = expand_ol_next(); nid != kInvalidNode) return nid;
					}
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
					? (std::max)(std::size_t{ 2 }, base_pw / 2 + 1)
					: base_pw;
				if (ol_untried && static_cast<std::size_t>(expanded_ol) < eff_pw) {
					if (const std::uint32_t nid = expand_ol_next(); nid != kInvalidNode) return nid;
				}
				if (rng.u01() < static_ctx.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
					const std::uint32_t rc = act_cids[rng() % static_cast<unsigned>(nc)];
					env.step(arena[rc].action.unpack());
					cur_id = rc;
					continue;
				}
				const double kap = static_ctx.schedule.kappa(p, lv);
				std::uint32_t best = act_cids[0];
				double best_score = -1e30;
				for (int i = 0; i < nc; ++i) {
					const TreeNode& ch = arena[act_cids[i]];
					const double lam = double(ch.n) / (double(ch.n) + kap);
					const double ts = ch.belief.sample(rng, tau);
					const double shrunk_ts = lam * ts + (1.0 - lam) * amu;
					double sc = ch.has_best ? (det_blend * ch.best_v + (1.0 - det_blend) * shrunk_ts) : shrunk_ts;
					if (up_threat) {
						if (ch.step_clear > 0) sc += 2.2;
						sc += 1.2 * static_cast<double>(ch.step_canceled);
					}
					if (sc > best_score) { best_score = sc; best = act_cids[i]; }
				}
				env.step(arena[best].action.unpack());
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
			const double root_board = base_env.terrain_score();
			const double root_prior = estimate_root_prior(base_env);
			last_root_board = root_board;
			last_root_prior_rate = root_prior;

			const auto [inh_n, inh_v, inh_md] = dyn.prepare_root(base_env, budget, root_board, root_prior,
				static_cast<std::size_t>((std::max)(2, static_ctx.params.inherit_n_cap)));
			const std::uint32_t inherited_pv_cid = (dyn.used > 0) ? dyn.arena()[0].pv_child : kInvalidNode;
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
			std::size_t tree_cap_depth = det_horizon - 1;
			bool exhaustive_overflow = false;
			double time_p = 0.0;
			pw::TetrisEnv sim = base_env;

			for (std::size_t t = 0; t < budget; ++t) {
				if (arena[rid].dead) break; // 根节点已证死才提前终止
				if (arena[rid].solved) {
					// C10 无限时间渐近完备两阶段延展：
					// 阶段 1：若树内仍有热缓存外溢出动作未展开，先解锁 exhaustive_overflow 穷举全部合法落点；
					// 阶段 2：当前深度全部合法落点穷举完毕后，递增 tree_cap_depth 向更深开放环延展！
					bool any_more = false;
					for (std::size_t idx = 0; idx < dyn.used; ++idx) {
						if (!arena[idx].dead && !arena[idx].terminal && arena[idx].has_more_actions) {
							any_more = true;
							break;
						}
					}
					if (!exhaustive_overflow && any_more) {
						exhaustive_overflow = true;
						for (std::size_t idx = 0; idx < dyn.used; ++idx) {
							if (!arena[idx].dead && !arena[idx].terminal) arena[idx].solved = false;
						}
					}
					else {
						++tree_cap_depth;
						exhaustive_overflow = false;
						for (std::size_t idx = 0; idx < dyn.used; ++idx) {
							if (!arena[idx].dead && !arena[idx].terminal) {
								arena[idx].solved = false;
								arena[idx].has_best = false;
								arena[idx].best_v = -1e30;
							}
						}
					}
				}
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
				const std::uint32_t lid = select(rid, sim, p, static_ctx.schedule.tau(p), tree_cap_depth, use_horizon_solver, exhaustive_overflow);
				max_depth = (std::max)(max_depth, static_cast<std::size_t>(arena[lid].depth));
				for (std::size_t s = 0; !sim.is_terminal() && s < static_ctx.rollout_max_depth; ++s)
					sim.step(sim.rollout_action(rng));

				// 确定性视界终层（depth == det_horizon - 1 且处于确定性前缀）单次精确 1-ply 极值求解；
				// 修复 B1：已证死内节点强制返回致死负分，已求解内节点直接沿用精准深层 best_v（严禁浅层评估覆写！）
				double r0 = 0.0;
				const bool det_leaf = !sim.saw_stochastic();
				if (arena[lid].dead) {
					r0 = -100.0 + (std::min)(10.0, 0.5 * static_cast<double>(arena[lid].depth));
					arena[lid].has_best = false;
					arena[lid].best_v = -1e30;
				}
				else if (arena[lid].solved && arena[lid].has_best) {
					r0 = arena[lid].best_v;
				}
				else if (use_horizon_solver && det_leaf && !arena[lid].solved
					&& static_cast<std::size_t>(arena[lid].depth) >= tree_cap_depth) {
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
						arena[lid].best_v = r0;
						arena[lid].has_best = true;
						arena[lid].solved = true;
						propagate_solved(arena[lid].parent, exhaustive_overflow);
					}
				}
				else {
					r0 = sim.evaluate_fair(root_board, root_prior);
					if (det_leaf) {
						if (!arena[lid].has_best || r0 > arena[lid].best_v) {
							arena[lid].best_v = r0;
							arena[lid].has_best = true;
						}
					}
				}
				arena[lid].belief.update(r0);
				arena[lid].n += 1;

				for (std::uint32_t cid = arena[lid].parent; cid != kInvalidNode; cid = arena[cid].parent) {
					TreeNode& u = arena[cid];
					double best_ch = -1e30;
					std::uint32_t best_cid = kInvalidNode;
					for (std::uint32_t ch_id = u.first_child; ch_id != kInvalidNode; ch_id = arena[ch_id].next_sibling) {
						const TreeNode& ch = arena[ch_id];
						if (!ch.dead && ch.has_best && ch.best_v > best_ch) {
							best_ch = ch.best_v;
							best_cid = ch_id;
						}
					}
					if (best_cid != kInvalidNode) { u.best_v = best_ch; u.has_best = true; u.pv_child = best_cid; }
					else { u.has_best = false; u.best_v = -1e30; u.pv_child = kInvalidNode; }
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
				stats.push_back(ActionStats{ ch.action.unpack(), static_cast<std::size_t>(ch.n), ch.belief.ci95(), ch.belief, ch.dead, {}, ch.best_v, ch.has_best, (cid == inherited_pv_cid), ch.root_pol_bonus });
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
