/// @file tetrisCore.h
/// @brief Tetris:Core 模块 —— 解耦式 PW-HBTS 策略层 + MCTS 四阶段引擎 + 任意长度预览环境 + 异步调度器
/// @details 严守 RULE-12（纯 PW-HBTS）、RULE-13（C++23 ranges 惰性管道）、RULE-15（C7/C10 无限时间渐近完备）与 RULE-17（双基类解耦、任意预览长度与 @brief 规范）。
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

namespace rg = std::ranges;
namespace vw = std::views;

/// @brief 编译期位域描述符（零运行时开销，取代散落位运算）
template <std::uint8_t Shift, std::uint8_t Bits>
struct BF {
	std::uint64_t v;
	static constexpr std::uint64_t kMask = (Bits >= 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
	[[nodiscard]] constexpr std::uint64_t enc() const noexcept { return (v & kMask) << Shift; }                  ///< @brief 按位宽掩码并左移编码
	[[nodiscard]] static constexpr std::uint64_t dec(std::uint64_t raw) noexcept { return (raw >> Shift) & kMask; } ///< @brief 从压缩字右移解码该位域
};

/// @brief 将任意数量的编译期位域折叠打包为单个 64 位整数
constexpr std::uint64_t pack_bf(auto... fs) noexcept { return (std::uint64_t{ 0 } | ... | fs.enc()); }

/// @brief 位并行落点枚举与最短操作序列 BFS 规划器（支持 SoftDrop / 180° / T-Spin）
export struct Search {
	/// @brief 枚举方块从初始姿态出发在棋盘上的全部可达合法落点
	static std::vector<TetrisNode> search(const TetrisNode& first, const TetrisMap& map, bool can180 = true) {
		TetrisNode buf[128];
		return { buf, buf + movegen::enumerate(map, first, buf, 128, can180) };
	}

	/// @brief 使用带权 BFS 搜索从起始姿态到目标落点的最短合法操作序列
	static std::vector<Oper> make_path(const TetrisNode& start, const TetrisNode& target,
		const TetrisMap& map, bool no_soft_to_bottom = false, bool can180 = true) {
		struct Step { int parent; TetrisNode node; Oper op; int cost; };
		constexpr int kXB = 2, kYB = 2, kH = 44;
		std::array<std::uint8_t, 4 * 12 * kH> vis{};
		auto in_box = [](int x, int y) noexcept { return unsigned(x + kXB) < 12U && unsigned(y + kYB) < unsigned(kH); };
		auto at = [&](int r, int x, int y) noexcept -> std::uint8_t& { return vis[(std::size_t(r) * 12 + (x + kXB)) * kH + (y + kYB)]; };
		const bool need_rot = (target.type == Piece::T) && (target.typeTSpin != TSpinType::None || (target.lastRotate && target.spin));
		const bool need_k4 = need_rot && target.kick4;

		std::vector<Step> q; q.reserve(512);
		q.push_back({ -1, start, Oper::None, 0 });
		if (in_box(start.x, start.y)) at(start.rs, start.x, start.y) |= 1U;
		int best_idx = -1, best_cost = (std::numeric_limits<int>::max)();

		for (std::size_t i = 0; i < q.size(); ++i) {
			const Step cur = q[i];
			if (cur.cost >= best_cost) continue;
			auto push = [&](std::optional<TetrisNode> nxt, Oper op, bool rot, int dc) {
				if (!nxt || !in_box(nxt->x, nxt->y)) return;
				const int nc = cur.cost + dc;
				if (*nxt == target && (!need_rot || rot) && (!need_k4 || nxt->kick4)) {
					if (nc < best_cost) { best_cost = nc; best_idx = int(q.size()); q.push_back({ int(i), *nxt, op, nc }); }
					return;
				}
				const std::uint8_t bit = (need_k4 && nxt->kick4) ? 4U : ((need_rot && rot) ? 2U : 1U);
				if (auto& v = at(nxt->rs, nxt->x, nxt->y); (v & bit) == 0U) { v |= bit; q.push_back({ int(i), *nxt, op, nc }); }
			};
			push(TetrisNode::shift(cur.node, map, -1, 0), Oper::Left, false, 1);
			push(TetrisNode::shift(cur.node, map,  1, 0), Oper::Right, false, 1);
			push(TetrisNode::rotate<true>(cur.node, map),  Oper::Cw, true, 1);
			push(TetrisNode::rotate<false>(cur.node, map), Oper::Ccw, true, 1);
			if (can180) push(TetrisNode::rotate180(cur.node, map), Oper::Rot180, true, 1);
			if (const int d = cur.node.getDrop(map); d > 0) {
				if (d > 1) { TetrisNode b = cur.node; b.y -= d; push(b, Oper::DropToBottom, false, 2); }
				push(TetrisNode::shift(cur.node, map, 0, -1), Oper::SoftDrop, false, 3);
			}
		}
		if (best_idx < 0) return {};
		std::vector<Oper> ops;
		for (int c = best_idx; c > 0; c = q[c].parent) {
			if (q[c].op == Oper::DropToBottom && no_soft_to_bottom)
				ops.insert(ops.end(), std::size_t(q[q[c].parent].node.y - q[c].node.y), Oper::SoftDrop);
			else if (q[c].op != Oper::None) ops.push_back(q[c].op);
		}
		rg::reverse(ops);
		while (!ops.empty() && !need_rot && (ops.back() == Oper::SoftDrop || ops.back() == Oper::DropToBottom)) ops.pop_back();
		ops.push_back(Oper::HardDrop);
		return ops;
	}
};

/// @brief 第一部分：PW-HBTS 数学原语、共轭贝叶斯后验、退火调度、策略基类与任意预览对战环境
export namespace pw {

inline constexpr std::array<double, 10> kDepthDisc{ 1.0, 0.97, 0.94, 0.91, 0.88, 0.86, 0.83, 0.81, 0.78, 0.76 };
inline constexpr std::array<int, 5>     kTSpinAtk{ 0, 2, 4, 6, 6 }, kNormAtk{ 0, 0, 1, 2, 4 };
inline constexpr std::array<int, 12>    kComboAtk{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };

/// @brief 轻量级 xoroshiro128+ 随机数生成器（含标准正态与 Gamma 分布采样）
struct FastRNG {
	std::uint64_t s0 = 1, s1 = 2;
	bool has_spare = false;
	double spare = 0.0;

	explicit FastRNG(std::uint64_t seed = 42) noexcept { reseed(seed); }                                     ///< @brief 以指定种子初始化 RNG
	static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept { return TetrisMap::splitmix64(x); } ///< @brief SplitMix64 混合散列
	double u01() noexcept { return std::clamp(((*this)() >> 11) * (1.0 / 9007199254740992.0), 1e-12, 1.0 - 1e-12); } ///< @brief 生成开区间 (0, 1) 均匀随机数

	/// @brief 使用 SplitMix64 重置内部 128 位随机状态
	void reseed(std::uint64_t seed) noexcept {
		s0 = splitmix64(seed); s1 = splitmix64(seed + 0x9E3779B97F4A7C15ULL);
		if ((s0 | s1) == 0) s0 = 1;
		has_spare = false;
	}

	/// @brief 生成下一个 64 位无符号均匀随机整数
	std::uint64_t operator()() noexcept {
		const std::uint64_t r = s0 + s1, x = s1 ^ s0;
		s0 = std::rotl(s0, 24) ^ x ^ (x << 16); s1 = std::rotl(x, 37);
		return r;
	}

	/// @brief 使用 Marsaglia 极坐标法采样标准正态分布 N(0, 1)
	double normal() noexcept {
		if (has_spare) { has_spare = false; return spare; }
		double u, v, s;
		do { u = 2.0 * u01() - 1.0; v = 2.0 * u01() - 1.0; s = u * u + v * v; } while (s >= 1.0 || s <= 1e-15);
		const double m = std::sqrt(-2.0 * std::log(s) / s);
		spare = v * m; has_spare = true;
		return u * m;
	}

	/// @brief 使用 Marsaglia-Tsang 算法采样 Gamma(a, scale) 分布
	double gamma(double a, double scale) noexcept {
		a = (std::max)(a, 1e-6);
		if (a < 1.0) return gamma(a + 1.0, scale) * std::pow(u01(), 1.0 / a);
		const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
		for (;;) {
			const double z = normal(), v0 = 1.0 + c * z;
			if (v0 <= 0.0) continue;
			const double v = v0 * v0 * v0, u = u01(), z2 = z * z;
			if (u < 1.0 - 0.0331 * z2 * z2 || std::log(u) < 0.5 * z2 + d * (1.0 - v + std::log(v))) return d * v * scale;
		}
	}
};

/// @brief 95% 贝叶斯可信区间统计结果
struct CredibleInterval { double mean, std_dev, lower_95, upper_95; };

/// @brief 共轭正态-逆伽马 / Beta-二项层级贝叶斯后验信念（对应 C4/C5/C6）
template <bool Cont = true>
struct Belief {
	double mu0 = 0.0, n0 = 0.0, var0 = 64.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;

	void init_root() noexcept { *this = { Cont ? 0.0 : 0.5, Cont ? 0.0 : 2.0, Cont ? 64.0 : 1.0, 0.0, 0.0, 0.0 }; } ///< @brief 初始化根节点弱信息先验
	void shift_mean(double delta) noexcept { if constexpr (Cont) { mu0 += delta; if (obs_n > 0.0) obs_sum += delta; } } ///< @brief 整体平移先验与观测均值（跨步基线校准）
	void damp_obs(double cap) noexcept { if constexpr (Cont) if (obs_n > cap && cap > 0.0) { obs_m2 *= (cap / obs_n); obs_n = cap; } } ///< @brief 衰减历史观测样本权重以限制继承惯性

	/// @brief 使用父节点均值与方差尺度初始化子节点层级先验
	void init_child(double m, double s, double pv) noexcept {
		*this = { Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4), (std::max)(1.0, s), (std::max)(1e-4, pv), 0.0, 0.0, 0.0 };
	}

	/// @brief 以 Welford 在线算法吸收一次新回报观测
	void update(double r) noexcept {
		obs_n += 1.0;
		if constexpr (Cont) { const double d = r - obs_sum; obs_sum += d / obs_n; obs_m2 += d * (r - obs_sum); }
		else obs_sum += r;
	}

	/// @brief 合并另一工作线程的观测充分统计量（Chan 并行方差合并公式）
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

	/// @brief 计算当前后验期望均值
	[[nodiscard]] double mean() const noexcept {
		const double dn = n0 + obs_n;
		return dn <= 0.0 ? mu0 : (Cont ? (n0 * mu0 + obs_n * obs_sum) / dn : (n0 * mu0 + obs_sum) / dn);
	}

	/// @brief 计算后验方差尺度估计（逆伽马期望方差）
	[[nodiscard]] double var_scale() const noexcept {
		const double a = 2.0 + 0.5 * (n0 + obs_n);
		const double gap = (obs_n > 0.0 && n0 > 0.0) ? (n0 * obs_n * (obs_sum - mu0) * (obs_sum - mu0)) / (2.0 * (n0 + obs_n)) : 0.0;
		return (std::max)((var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + gap) / (std::max)(1.0, a - 1.0), 1e-4);
	}

	/// @brief 按温度精度 tau 执行 Thompson Sampling 后验采样
	[[nodiscard]] double sample(FastRNG& rng, double tau) const noexcept {
		const double eff = (std::max)(1.0, n0 + obs_n), vs = var_scale();
		if (obs_n >= 4.0) return mean() + std::sqrt(vs / (eff * tau)) * rng.normal();
		const double a = 2.0 + 0.5 * (n0 + obs_n), b = vs * (std::max)(1.0, a - 1.0);
		return mean() + std::sqrt(1.0 / ((std::max)(rng.gamma(a, 1.0 / (std::max)(b, 1e-9)), 1e-9) * eff * tau)) * rng.normal();
	}

	/// @brief 计算 95% 后验可信区间与标准误
	[[nodiscard]] CredibleInterval ci95() const noexcept {
		const double m = mean(), eff = (std::max)(1.0, n0 + obs_n), sd = std::sqrt(var_scale() / eff);
		const double tc = 1.96 + 2.37 / (std::max)(1.0, 2.5 + n0 + obs_n);
		return { m, sd, m - tc * sd, m + tc * sd };
	}
};

/// @brief 搜索节奏惩罚、NNUE 融合与防饿死可进化超参数表
struct SearchParams {
	double burst_lin = 0.28, burst_quad = 0.03;
	int tempo_dry_start = 5;
	double tempo_dry_lin = 1.20, tempo_dry_quad = 0.35, tempo_atk_pen = 0.95;
	double nn_heur_leaf_scale = 0.92, nn_leaf_pol_scale = 0.00, nn_leaf_val_scale = 1.24, nn_leaf_cap = 3.18;
	double nn_prior_heur_w = 0.53, nn_prior_pol_w = 1.82, nn_prior_val_w = 0.50;
	double nn_root_pol_scale = 0.20, nn_root_pol_cap = 0.80;
	int nn_max_depth = 2;
	bool nn_horizon_enable = false;
	double spread_c = 0.30, bv_w_base = 0.49, bv_w_prog = 0.20, getbest_bv_w = 0.81;
	int d0_min_top_cap = 36, d0_check_lim = 10, d1_min_top_cap = 10, d1_check_lim = 6, d2_min_top_cap = 5, d2_check_lim = 4, inherit_n_cap = 10;
};

/// @brief PW-HBTS 退火、层级收缩与无上界渐进加宽调度器（严格满足 RULE-15 C7/C10）
struct Schedule {
	double omega = 0.68, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
	double n0_min = 1.0, n0_max = 4.0, child_n0_cap = 2.0, pw_coef = 2.0, pw_pow = 0.42, anytime_eps_coef = 0.12;
	double pw_d0_c = 2.00, pw_d0_pow = 0.38, pw_d1_c = 1.50, pw_d1_pow = 0.33;
	double pw_d2_c = 1.20, pw_d2_pow = 0.29, pw_d3_c = 1.00, pw_d3_pow = 0.26;

	double tau(double p) const noexcept { return (std::min)(tau_max, std::pow(1.0 - p, -omega)); }                                     ///< @brief 进度 p 对应的后验采样精度 tau（有上界）
	double kappa(double p, std::size_t n) const noexcept { return (std::min)(kappa_max, kappa0 * (std::min)(std::pow(1.0 - p, -eta), std::sqrt(n + 1.0))); } ///< @brief 层级收缩强度 kappa（有上界）
	double n0_meta(double p) const noexcept { return n0_min + (n0_max - n0_min) * p; }                                               ///< @brief 元先验等效样本量
	double n0_child(double p, std::size_t pn) const noexcept { return (std::min)(n0_min + (child_n0_cap - n0_min) * p, (std::max)(1.0, 0.25 * pn)); } ///< @brief 子节点先验等效样本量（随父访问自适应）
	std::size_t pw_limit(std::size_t n) const noexcept { return pw_curve(n, pw_coef, pw_pow, 1); }                                   ///< @brief 通用渐进加宽上限

	/// @brief 无上界幂律渐进加宽曲线（保证 n -> inf 时展开上限趋于无穷）
	static std::size_t pw_curve(std::size_t n, double c, double pw, std::size_t fl) noexcept {
		return (std::max)(fl, std::size_t(std::ceil((std::max)(0.70, c) * std::pow(n + 1.0, (std::max)(0.16, pw)))));
	}

	/// @brief 按节点深度 d 与访问量 n 计算分层宽浅渐进加宽展开上限
	std::size_t pw_limit_for(std::size_t n, std::size_t d) const noexcept {
		switch (d) {
		case 0:  return pw_curve(n, pw_d0_c, pw_d0_pow, 8);
		case 1:  return pw_curve(n, pw_d1_c, pw_d1_pow, 4);
		case 2:  return pw_curve(n, pw_d2_c, pw_d2_pow, 3);
		default: return pw_curve(n, pw_d3_c, pw_d3_pow, 2);
		}
	}
};

/// @brief PW-HBTS 策略基类（解耦封装渐进加宽、分层贝叶斯先验、汤普森采样、C10 底线与根消偏排序，供 TreeContext 继承）
export class PwHbtsPolicy {
public:
	/// @brief 计算高空自适应收缩后的无上界渐进加宽展开额度（C7 + RULE-15）
	[[nodiscard]] static std::size_t pw_effective_limit(const Schedule& sch, std::size_t lv, std::uint8_t depth, int mh, int crit_h) noexcept {
		const auto b = sch.pw_limit_for(lv, depth);
		return (mh >= crit_h - 2) ? (std::max)(std::size_t{ 2 }, b / 2 + 1) : b;
	}

	/// @brief 判定本次下降是否触发 C10 Borel-Cantelli 无限时间完备探索底线
	[[nodiscard]] static bool pw_hit_anytime_eps(FastRNG& rng, const Schedule& sch, std::size_t lv) noexcept {
		const double eps_c = (std::max)(0.03, sch.anytime_eps_coef);
		return rng.u01() < (eps_c / std::sqrt(double(lv) + 1.0));
	}

	/// @brief 计算父节点锚定均值（确定性最优值与后验均值对半融合，对应 C4）
	[[nodiscard]] static double pw_anchor_mean(const Belief<true>& b, bool has_best, double best_v) noexcept {
		return has_best ? (0.50 * best_v + 0.50 * b.mean()) : b.mean();
	}

	/// @brief 使用父节点信念与先验偏移初始化新扩展子节点的层级贝叶斯后验（C4/C5）
	static void pw_init_child_belief(Belief<true>& ch_b, const Belief<true>& pa_b, std::size_t pa_n,
		double anchor_mu, double prior, const Schedule& sch, double p) noexcept {
		const double pv = (pa_n >= 4) ? std::clamp(pa_b.var_scale(), 9.0, 64.0) : 64.0;
		ch_b.init_child(anchor_mu + prior, sch.n0_child(p, pa_n), pv);
	}

	/// @brief 计算 Bellman-Thompson 回溯观测融合目标值（确定性分支向最优主干靠拢）
	[[nodiscard]] static double pw_backup_target(bool det_leaf, bool has_best, double best_v, double r0) noexcept {
		return (det_leaf && has_best) ? (0.70 * best_v + 0.30 * r0) : r0;
	}

	/// @brief 编译期特化闭环/开环分层贝叶斯汤普森采样子节点选择器（C3/C5）
	template <bool Closed, typename NodeT>
	[[msvc::forceinline]] static std::uint32_t pw_pick_thompson_child(const NodeT* ap, const std::uint32_t* cids, int nc,
		std::size_t lv, double amu, double p, double tau, bool up_threat,
		const Schedule& sch, const SearchParams& sp, FastRNG& rng) noexcept {
		double spread = 10.0;
		if constexpr (Closed) {
			if (nc >= 2) {
				double rv[160], hi = -1e30;
				for (int i = 0; i < nc; ++i) { const auto& c = ap[cids[i]]; rv[i] = c.has_best ? c.best_v : c.belief.mean(); hi = (std::max)(hi, rv[i]); }
				std::nth_element(rv, rv + nc / 2, rv + nc);
				spread = std::clamp((hi - rv[nc / 2]) * 1.5, 3.0, 80.0);
			}
		}
		const double kap = sch.kappa(p, lv);
		const double log_lv = Closed ? std::log(double(lv) + 2.0) : 0.0;
		const double bv_w = Closed
			? std::clamp(sp.bv_w_base * (0.55 + 0.45 * p) + sp.bv_w_prog * p, 0.18, 0.95)
			: (0.55 * p * p);
		const double sp_c = Closed ? (std::max)(0.0, sp.spread_c) : 0.0;
		std::uint32_t best = cids[0]; double best_sc = -1e30;
		for (int i = 0; i < nc; ++i) {
			const auto& ch = ap[cids[i]];
			const double lam = double(ch.n) / (double(ch.n) + kap);
			const double sts = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
			double sc = ch.has_best ? (bv_w * ch.best_v + (1.0 - bv_w) * sts) : sts;
			if constexpr (Closed) if (sp_c > 0.0) sc += (sp_c * spread * std::sqrt(log_lv / ((double(ch.n) + 1.0) * tau))) * std::abs(rng.normal());
			if (up_threat) sc += (ch.step_clear > 0 ? 2.2 : 0.0) + 1.2 * double(ch.step_canceled);
			if (sc > best_sc) { best_sc = sc; best = cids[i]; }
		}
		return best;
	}

	/// @brief 计算根动作的消偏综合评分（访问置信度加权 best_v + LCB + 根策略残差 + PV 延续奖，对应 C8）
	template <typename StatsT>
	[[nodiscard]] static double pw_score_root(const StatsT& s, double gbw) noexcept {
		const double ge = gbw * (double(s.visits) / (double(s.visits) + 12.0));
		return (s.has_best ? (ge * s.best_v + (1.0 - ge) * s.ci.mean) : s.ci.mean) - 0.15 * s.ci.std_dev
			+ double(s.root_pol_bonus) / (1.0 + double(s.visits) / 25.0) + (s.is_prev_pv ? 0.20 : 0.0);
	}

	/// @brief 按防顶死安全层级、最小访问置信门限与 PW-HBTS 消偏得分对根候选动作排序
	template <typename StatsT>
	static void pw_rank_roots(std::vector<StatsT>& roots, std::size_t sum_v, int up_att, const SearchParams& sp) noexcept {
		const std::size_t cap_rel = std::size_t((std::min)((std::max)(4, sp.d0_min_top_cap), std::clamp(sp.d0_min_top_cap - 4, 8, 28)));
		const std::size_t min_rel = std::clamp(sum_v / 48, std::size_t{ 4 }, cap_rel);
		const double gbw = std::clamp(sp.getbest_bv_w, 0.30, 0.95);
		rg::sort(roots, [&](const StatsT& a, const StatsT& b) {
			if (a.defense.lethal_now != b.defense.lethal_now) return !a.defense.lethal_now;
			if (a.all_dead != b.all_dead) return !a.all_dead;
			if (up_att > 0 && a.defense.safe_vs_up != b.defense.safe_vs_up) return a.defense.safe_vs_up;
			if (up_att > 0 && !a.defense.safe_vs_up && !b.defense.safe_vs_up) {
				const auto ta = std::tuple{ a.defense.canceled, a.defense.attack, a.defense.clear, -a.defense.post_roof };
				const auto tb = std::tuple{ b.defense.canceled, b.defense.attack, b.defense.clear, -b.defense.post_roof };
				if (ta != tb) return ta > tb;
			}
			const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
			if (ra != rb) return ra;
			if (ra) if (const double la = pw_score_root(a, gbw), lb = pw_score_root(b, gbw); std::abs(la - lb) > 1e-9) return la > lb;
			return a.visits > b.visits;
		});
	}
};

inline std::atomic<std::uint64_t> g_legal_calls{ 0 }, g_legal_actions{ 0 };
export inline void reset_legal_stats() noexcept { g_legal_calls.store(0); g_legal_actions.store(0); } ///< @brief 清零合法动作枚举全局计数器
export inline std::pair<std::uint64_t, std::uint64_t> legal_stats() noexcept { return { g_legal_calls.load(), g_legal_actions.load() }; } ///< @brief 读取（调用次数，返回动作总数）统计

/// @brief 俄罗斯方块对战与搜索推演环境（支持 0 到任意无穷预览队列、POD SimState 热拷贝与双轨评估）
export class TetrisEnv {
public:
	struct Action { TetrisNode land{}; bool use_hold = false; bool operator==(const Action&) const noexcept = default; };
	struct SampleSnap { std::uint16_t rows[20]{}; std::uint8_t cur = 0, hold = 7, nq[5]{}, b2b = 0, cmb = 0, pend = 0, mh = 0, meta = 0; float mcts_v = 0.0f, pol = 0.0f; };
	struct MoveDefenseInfo { int clear = 0, attack = 0, canceled = 0, rem_pending = 0, post_roof = 0, post_spawn_roof = 0, imm_rise = 0; bool lethal_now = false, safe_vs_up = true; };
	static constexpr bool kIsZeroSum = false, kContinuousReward = true, kIsStochastic = true;

	/// @brief 以指定棋盘、当前块、暂存块及任意长度已知预览序列（0..∞）构造搜索环境
	TetrisEnv(const TetrisMap& map, Piece cur, Piece hold, bool can_hold,
		std::span<const Piece> known_next, int up_att, int b2b, int combo,
		int dy_spawn, std::uint64_t seed, const NNUEEngine* nnue = nullptr,
		bool messy_garbage = false, bool leaf_only_nnue = false, bool can180 = true) noexcept
		: w_(Weights::for_board(map.height, dy_spawn)) {
		s_.map = map; s_.cur = cur; s_.hold = hold; s_.can_hold = can_hold;
		s_.messy = messy_garbage; s_.leaf_only_nnue = leaf_only_nnue; s_.can180 = can180;
		s_.full_nnue = (nnue && nnue->is_ready()) ? nnue : nullptr;
		s_.dy_spawn = dy_spawn; s_.up_att = (std::max)(0, up_att); s_.b2b = b2b; s_.combo = combo;
		s_.rng.reseed(seed);
		sync_preview(known_next);
		check_top_out(); nnue_refresh();
	}

	/// @brief 支持初始化列表直接构造已知预览队列的委托构造函数
	TetrisEnv(const TetrisMap& map, Piece cur, Piece hold, bool can_hold,
		std::initializer_list<Piece> known_next, int up_att, int b2b, int combo,
		int dy_spawn, std::uint64_t seed, const NNUEEngine* nnue = nullptr,
		bool messy_garbage = false, bool leaf_only_nnue = false, bool can180 = true) noexcept
		: TetrisEnv(map, cur, hold, can_hold, std::span<const Piece>(known_next.begin(), known_next.size()),
			up_att, b2b, combo, dy_spawn, seed, nnue, messy_garbage, leaf_only_nnue, can180) {}

	[[nodiscard]] bool is_terminal() const noexcept { return s_.top_out; }                                                 ///< @brief 是否已爆顶终局
	[[nodiscard]] int current_player() const noexcept { return 0; }                                                        ///< @brief 单人视角固定返回玩家 0
	void set_seed(std::uint64_t seed) noexcept { s_.rng.reseed(seed); }                                                    ///< @brief 重设环境内部随机数种子
	void set_search_params(const SearchParams& sp) noexcept { sp_ = sp; }                                                  ///< @brief 设置搜索超参数表
	[[nodiscard]] const SearchParams& search_params() const noexcept { return sp_; }                                       ///< @brief 获取当前搜索超参数表
	void copy_sim_from(const TetrisEnv& src) noexcept { if (s_.known_data != src.s_.known_data) known_owner_ = src.known_owner_; s_ = src.s_; nnue_dirty_ = (s_.full_nnue != nullptr); } ///< @brief 单行 POD 拷贝热搜索状态（零堆分配且保证任意长预览生命周期安全）
	void enable_virtual_garbage() noexcept { s_.virtual_garbage = true; }                                                  ///< @brief 开启虚拟垃圾行高度模拟（搜索树内避免随机洞噪）
	void receive_garbage(int lines) noexcept { if (lines > 0) s_.up_att += lines; }                                        ///< @brief 累加待上涨垃圾行数
	void set_weights(const Weights& w) noexcept { w_ = w; }                                                                ///< @brief 设置评估权重
	[[nodiscard]] const Weights& weights() const noexcept { return w_; }                                                   ///< @brief 获取当前评估权重
	[[nodiscard]] const TetrisMap& board_map() const noexcept { return s_.map; }                                           ///< @brief 获取棋盘位图只读引用
	[[nodiscard]] int b2b_count() const noexcept { return s_.b2b; }                                                        ///< @brief 当前 B2B 连击层数
	[[nodiscard]] int combo_count() const noexcept { return s_.combo; }                                                    ///< @brief 当前 REN 连击数
	[[nodiscard]] bool can_hold_now() const noexcept { return s_.can_hold; }                                               ///< @brief 当前是否允许 Hold
	[[nodiscard]] std::array<Piece, 5> preview_pieces() const noexcept { return s_.q; }                                    ///< @brief 返回供特征提取使用的 5 块滚动窗口
	[[nodiscard]] Piece current_piece() const noexcept { return s_.cur; }                                                  ///< @brief 当前操作块类型
	[[nodiscard]] Piece hold_piece() const noexcept { return s_.hold; }                                                    ///< @brief 当前暂存块类型
	[[nodiscard]] Piece next_piece() const noexcept { return s_.q[0]; }                                                    ///< @brief 下一块类型（0 预览下为 7-Bag 采样块）
	[[nodiscard]] bool cur_is_det() const noexcept { return s_.cur_det; }                                                  ///< @brief 当前操作块是否属于已知确定性预览
	[[nodiscard]] std::size_t known_preview_count() const noexcept { return std::size_t(std::popcount(s_.q_det_mask)) + (s_.known_len - s_.known_i); } ///< @brief 当前剩余确定性已知预览块数（0..∞）
	[[nodiscard]] bool has_nnue() const noexcept { return s_.full_nnue != nullptr; }                                       ///< @brief 是否已挂载就绪 NNUE 引擎
	[[nodiscard]] int pending_garbage() const noexcept { return s_.up_att; }                                               ///< @brief 待上涨垃圾行数
	[[nodiscard]] int max_height() const noexcept { return s_.map.roof + s_.risen_garb; }                                  ///< @brief 含虚拟垃圾的有效堆叠最高行
	[[nodiscard]] int spawn_y() const noexcept { return spawn_bottom_y(s_.map.height, s_.dy_spawn); }                      ///< @brief 出块区底行高度
	[[nodiscard]] int critical_height() const noexcept { return w_.critical_height; }                                      ///< @brief 当前板面危险高度阈值
	[[nodiscard]] bool b2b_active() const noexcept { return s_.b2b > 0; }                                                  ///< @brief B2B 是否处于激活态
	[[nodiscard]] int spawn_roof() const noexcept { return spawn_roof_of(s_.map.top); }                                    ///< @brief 中间 4 列（出块区）最高高度
	[[nodiscard]] double path_acc_score() const noexcept { return s_.search_acc; }                                         ///< @brief 当前搜索路径累计动作轨得分
	[[nodiscard]] double last_step_acc() const noexcept { return s_.last_step_acc; }                                       ///< @brief 上一步动作轨增量得分
	[[nodiscard]] int search_depth() const noexcept { return s_.search_depth; }                                            ///< @brief 当前搜索深度（步数）
	[[nodiscard]] int dry_streak() const noexcept { return s_.dry_streak; }                                                ///< @brief 连续无攻击干枯步数
	[[nodiscard]] int path_attack() const noexcept { return s_.path_attack; }                                              ///< @brief 当前搜索路径累计攻击行
	[[nodiscard]] bool saw_stochastic() const noexcept { return s_.stochastic_path; }                                      ///< @brief 路径中是否已触及随机未知块/真垃圾
	[[nodiscard]] bool is_leaf_only_nnue() const noexcept { return s_.leaf_only_nnue; }                                    ///< @brief NNUE 是否仅用于叶评估
	[[nodiscard]] int board_tier() const noexcept { return detail::tier_of(max_height(), s_.up_att, w_); }                 ///< @brief 当前局面安全/高压/危急档位
	[[nodiscard]] std::size_t max_det_depth() const noexcept { return (std::max)(std::size_t{ 1 }, s_.det_horizon); }      ///< @brief 精确确定性视界深度（等于 1 + 已知预览数，支持 0..∞）
	[[nodiscard]] bool died_from_garbage() const noexcept { return s_.dead_from_rise; }                                    ///< @brief 是否因垃圾上涨顶死
	[[nodiscard]] std::size_t pieces() const noexcept { return st_.pieces; }                                               ///< @brief 累计落块数
	[[nodiscard]] std::size_t lines() const noexcept { return st_.lines; }                                                 ///< @brief 累计消行数
	[[nodiscard]] std::size_t total_attack() const noexcept { return st_.total_attack; }                                   ///< @brief 累计总攻击行
	[[nodiscard]] std::size_t total_sent() const noexcept { return st_.total_sent; }                                       ///< @brief 累计净发出攻击行
	[[nodiscard]] std::size_t total_canceled() const noexcept { return st_.total_canceled; }                               ///< @brief 累计抵消垃圾行
	[[nodiscard]] std::size_t single() const noexcept { return st_.clears[0]; }                                            ///< @brief 普通单消次数
	[[nodiscard]] std::size_t double_clear() const noexcept { return st_.clears[1]; }                                      ///< @brief 普通双消次数
	[[nodiscard]] std::size_t triple() const noexcept { return st_.clears[2]; }                                            ///< @brief 普通三消次数
	[[nodiscard]] std::size_t tetrises() const noexcept { return st_.clears[3]; }                                          ///< @brief 四消（Tetris）次数
	[[nodiscard]] std::size_t t0() const noexcept { return st_.t_mini; }                                                   ///< @brief T-Spin Mini 次数
	[[nodiscard]] std::size_t t1() const noexcept { return st_.tspins[0]; }                                                ///< @brief T-Spin Single 次数
	[[nodiscard]] std::size_t t2() const noexcept { return st_.tspins[1]; }                                                ///< @brief T-Spin Double 次数
	[[nodiscard]] std::size_t t3() const noexcept { return st_.tspins[2]; }                                                ///< @brief T-Spin Triple 次数
	[[nodiscard]] std::size_t t_mini() const noexcept { return st_.t_mini; }                                               ///< @brief T-Spin Mini 次数别名
	[[nodiscard]] std::size_t waste_t() const noexcept { return st_.waste_t; }                                             ///< @brief 浪费 T 块次数（未打 T2/T3/PC）
	[[nodiscard]] std::size_t waste_i() const noexcept { return st_.waste_i; }                                             ///< @brief 浪费 I 块次数（未打四消）
	[[nodiscard]] std::size_t compound_tslots() const noexcept { return st_.compound_tslots; }                             ///< @brief 构筑复合 T 槽次数
	[[nodiscard]] std::size_t burned_cells() const noexcept { return st_.burned_cells; }                                   ///< @brief 消行烧毁的落块格数
	[[nodiscard]] int last_burned() const noexcept { return st_.last_burned; }                                             ///< @brief 上一步落块被消去的格数
	[[nodiscard]] int last_rise() const noexcept { return st_.last_rise; }                                                 ///< @brief 上一步上涨垃圾行数
	[[nodiscard]] std::size_t pc_count() const noexcept { return st_.pc_count; }                                           ///< @brief 全消（Perfect Clear）次数
	[[nodiscard]] std::size_t b2b_hits() const noexcept { return st_.b2b_hits; }                                           ///< @brief 触发 B2B 加成次数
	[[nodiscard]] std::size_t max_combo() const noexcept { return st_.mcmb; }                                              ///< @brief 单局最高连击数
	[[nodiscard]] std::size_t max_attack() const noexcept { return st_.max_attack; }                                       ///< @brief 单步最高攻击行
	[[nodiscard]] std::size_t net() const noexcept { return st_.total_sent + st_.total_canceled; }                         ///< @brief 净发出与抵消总和
	[[nodiscard]] double apl() const noexcept { return st_.lines ? double(st_.total_attack) / double(st_.lines) : 0.0; }   ///< @brief 平均每消行攻击（APL）
	[[nodiscard]] double apbc() const noexcept { return st_.burned_cells ? double(st_.total_attack) / double(st_.burned_cells) : 0.0; } ///< @brief 每烧毁块格攻击（APBC）
	[[nodiscard]] double cancel_rate() const noexcept { return st_.total_attack ? double(st_.total_canceled) / double(st_.total_attack) : 0.0; } ///< @brief 抵消占比
	[[nodiscard]] double app() const noexcept { return st_.pieces ? double(st_.total_attack) / double(st_.pieces) : 0.0; } ///< @brief 平均每块攻击（APP）
	[[nodiscard]] double b2b_pct() const noexcept { return st_.total_attack ? 100.0 * double(st_.b2b_attack) / double(st_.total_attack) : 0.0; } ///< @brief B2B 攻击占比（%）
	[[nodiscard]] double acc_base() const noexcept { return s_.full_nnue ? 0.0 : (s_.acc_eval / 100.0); }                  ///< @brief 纯启发模式累积动作轨基线

	/// @brief 按索引读取任意深度的已知预览块（超出已知范围返回 Piece::None，无长度硬编码上限）
	[[nodiscard]] Piece preview_at(std::size_t idx) const noexcept {
		if (idx < 5) return ((s_.q_det_mask >> idx) & 1U) ? s_.q[idx] : Piece::None;
		const std::size_t off = s_.known_i + (idx - 5);
		return (s_.known_data && off < s_.known_len) ? s_.known_data[off] : Piece::None;
	}

	/// @brief 导出当前全部剩余确定性已知预览序列（支持 0 到任意长度）
	[[nodiscard]] std::vector<Piece> known_preview() const {
		std::vector<Piece> out;
		out.reserve(known_preview_count());
		for (int i = 0; i < 5; ++i) if ((s_.q_det_mask >> i) & 1U) out.push_back(s_.q[i]);
		if (s_.known_data && s_.known_i < s_.known_len) out.insert(out.end(), s_.known_data + s_.known_i, s_.known_data + s_.known_len);
		return out;
	}

	/// @brief 用任意长度外部真实预览序列（0..∞）同步滚动窗口、共享尾巴缓冲与精确确定性视界
	void sync_preview(std::span<const Piece> next_pieces) noexcept {
		s_.known_data = nullptr; s_.known_len = s_.known_i = 0; s_.q_det_mask = 0U;
		known_owner_.reset();
		if (next_pieces.size() > 5) {
			auto tail = std::make_shared<std::vector<Piece>>();
			tail->reserve(next_pieces.size() - 5);
			for (std::size_t i = 5; i < next_pieces.size(); ++i)
				if (next_pieces[i] != Piece::None) tail->push_back(next_pieces[i]);
			if (!tail->empty()) { s_.known_data = tail->data(); s_.known_len = tail->size(); known_owner_ = std::move(tail); }
		}
		for (int i = 0; i < 5; ++i) {
			if (std::size_t(i) < next_pieces.size() && next_pieces[i] != Piece::None) {
				s_.q[i] = next_pieces[i]; s_.q_det_mask |= std::uint8_t(1U << i);
			}
			else s_.q[i] = draw_bag();
		}
		s_.cur_det = s_.hold_det = true;
		s_.det_horizon = 1 + known_preview_count();
	}

	/// @brief 计算节点动作热缓存的 64 位状态哈希键
	[[nodiscard]] std::uint64_t cache_key() const noexcept {
		const Piece q0 = (s_.q_det_mask & 1U) ? s_.q[0] : Piece::None;
		return s_.map.hash64(pack_bf(BF<0, 4>{ std::uint64_t(int(s_.cur) + 2) }, BF<4, 4>{ std::uint64_t(int(s_.hold) + 2) },
			BF<8, 4>{ std::uint64_t(int(q0) + 2) }, BF<12, 1>{ s_.can_hold }, BF<13, 1>{ s_.b2b > 0 },
			BF<14, 4>{ std::uint64_t((std::min)(15, s_.combo)) }, BF<18, 6>{ std::uint64_t((std::min)(63, s_.up_att)) },
			BF<24, 5>{ std::uint64_t((std::min)(31, s_.risen_garb)) }, BF<29, 4>{ std::uint64_t((std::min)(15, s_.dry_streak)) }));
	}

	/// @brief 计算跨步子树继承匹配用的 64 位后继状态哈希键（对 0/1 预览自动按确定性掩码屏蔽随机槽）
	[[nodiscard]] std::uint64_t inherit_key() const noexcept {
		const Piece k0 = (s_.q_det_mask & 1U) ? s_.q[0] : Piece::None;
		const Piece k1 = (s_.q_det_mask & 2U) ? s_.q[1] : Piece::None;
		return s_.map.hash64(pack_bf(BF<0, 4>{ std::uint64_t(int(s_.cur) + 2) }, BF<4, 4>{ std::uint64_t(int(s_.hold) + 2) },
			BF<8, 4>{ std::uint64_t(int(k0) + 2) }, BF<12, 4>{ std::uint64_t(int(k1) + 2) },
			BF<16, 1>{ s_.can_hold }, BF<17, 1>{ s_.b2b > 0 }, BF<18, 4>{ std::uint64_t((std::min)(15, s_.combo)) },
			BF<22, 6>{ std::uint64_t((std::min)(63, s_.up_att)) }, BF<32, 16>{ 0xA5A5ULL }));
	}

	[[nodiscard]] std::array<std::uint16_t, 20> rows20() const noexcept { std::array<std::uint16_t, 20> o{}; s_.map.to_rows20(o.data()); return o; } ///< @brief 导出底部 20 行 10-bit 行掩码
	[[nodiscard]] std::array<std::uint8_t, 5> next_ids() const noexcept { std::array<std::uint8_t, 5> o{}; rg::transform(s_.q, o.begin(), nnue_piece); return o; } ///< @brief 导出 5 槽窗口的 NNUE 编号
	[[nodiscard]] static constexpr std::uint8_t nnue_piece(Piece p) noexcept { const int id = piece_id(p); return id < 0 ? 7 : std::uint8_t(id); } ///< @brief 将方块枚举映射为 NNUE 编号（无块=7）
	[[nodiscard]] int self_holes() const noexcept { return detail::count_self_holes(s_.map); }                                                     ///< @brief 统计自产非垃圾空洞数
	[[nodiscard]] int clear_dist() const noexcept { return compute_clear_dist_raw(s_.map.data, s_.map.top, s_.map.roof, nnue_piece(s_.cur), nnue_piece(s_.hold)); } ///< @brief 估算距离下次消行的最短步数

	/// @brief 统计棋盘全部列中位于堆顶之下的总空洞格数
	[[nodiscard]] int holes() const noexcept {
		int h = 0;
		for (int x = 0; x < kWidth; ++x) if (s_.map.top[x] > 1) h += std::popcount((~s_.map.data[x]) & ((1ULL << s_.map.top[x]) - 1ULL));
		return h;
	}

	/// @brief 枚举当前块与 Hold 块的全部原始合法落点（未排序、无剪枝）
	int enumerate_raw_actions(Action* out, int cap) const noexcept {
		if (s_.top_out || cap <= 0) return 0;
		int rn = 0;
		auto emit = [&](Piece p, bool uh) noexcept {
			if (p == Piece::None) return;
			const auto first = TetrisNode::spawn(p, &s_.map, s_.dy_spawn);
			TetrisNode buf[80];
			const int n = movegen::enumerate(s_.map, first, buf, 80, s_.can180);
			for (int i = 0; i < n && rn < cap; ++i) out[rn++] = { buf[i], uh };
		};
		emit(s_.cur, false);
		if (s_.can_hold) if (const Piece hp = (s_.hold != Piece::None) ? s_.hold : s_.q[0]; hp != s_.cur) emit(hp, true);
		return rn;
	}

	/// @brief 检测指定方块在虚拟上涨 rise 行垃圾后的出生区是否与棋盘产生重叠（O(1) 高度快速剪枝）
	[[nodiscard]] static bool spawn_blocked(const TetrisMap& map, Piece p, int dy_spawn, int rise = 0) noexcept {
		if (map.roof + rise <= spawn_bottom_y(map.height, dy_spawn)) return false;
		const TetrisNode sp = TetrisNode::spawn(p, &map, dy_spawn);
		return !sp.check(map, sp.x, sp.y - rise, sp.rs);
	}

	/// @brief 检测下一块出生重叠：已知确定下一块仅测该块，未知块（Piece::None / 0 预览）穷举全部 7 种方块（对齐 main 语义）
	[[nodiscard]] static bool next_spawn_blocked(const TetrisMap& map, Piece known_next, int dy_spawn, int rise = 0) noexcept {
		if (map.roof + rise <= spawn_bottom_y(map.height, dy_spawn)) return false;
		if (known_next != Piece::None) return spawn_blocked(map, known_next, dy_spawn, rise);
		for (int i = 0; i < 7; ++i)
			if (spawn_blocked(map, piece_from_ref_id(i), dy_spawn, rise)) return true;
		return false;
	}

	/// @brief 返回执行或不执行 Hold 后的确定性下一块（若超出已知预览则返回 Piece::None）
	[[nodiscard]] Piece det_next_after(bool use_hold) const noexcept {
		const bool eh = (use_hold && s_.hold == Piece::None);
		return eh ? ((s_.q_det_mask & 2U) ? s_.q[1] : Piece::None) : ((s_.q_det_mask & 1U) ? s_.q[0] : Piece::None);
	}

	/// @brief 探测单个动作的消行、攻击、抵消及防顶死安全信息
	[[nodiscard]] MoveDefenseInfo inspect_action(const Action& act) const noexcept {
		if (s_.top_out) return { .lethal_now = true, .safe_vs_up = false };
		MoveSim m;
		simulate_move_into(m, act, det_next_after(act.use_hold));
		return m.def;
	}

	/// @brief 两阶段先验排序并填充节点热缓存动作集（Stage A 启发式筛选 + Stage B NNUE 增量重排）
	int fill_legal_actions_buf(Action* out, double* out_scores, int cap, std::uint32_t* out_meta = nullptr,
		bool force_heuristic = false, int node_depth = 0, float* out_pol_bonus = nullptr, bool* out_has_more = nullptr) const noexcept {
		g_legal_calls.fetch_add(1, std::memory_order_relaxed);
		if (out_has_more) *out_has_more = false;
		if (cap <= 0) return 0;
		Action raw[160];
		const int rn = enumerate_raw_actions(raw, 160);
		if (rn == 0) return 0;

		struct SA {
			Action a; double v; float pol_bonus;
			bool must_keep, soft_keep, quiet_setup, lethal, safe_up;
			int canceled, clear, attack;
			[[nodiscard]] std::uint32_t pack_meta() const noexcept {
				return std::uint32_t(pack_bf(BF<0, 1>{ safe_up }, BF<8, 8>{ std::uint64_t(std::clamp(clear, 0, 255)) },
					BF<16, 8>{ std::uint64_t(std::clamp(canceled, 0, 255)) }, BF<24, 8>{ std::uint64_t(std::clamp(attack, 0, 255)) }));
			}
		};
		SA scored[160];
		const bool check_pc = (s_.map.roof <= 4 && s_.up_att == 0), under_up = (s_.up_att > 0);
		const bool hi_up = under_up && (s_.map.roof + s_.up_att >= spawn_y() - 1);
		const bool use_nn = (!force_heuristic && s_.full_nnue && !s_.leaf_only_nnue && node_depth <= sp_.nn_max_depth);
		const auto pre_hs = detail::compute_fast_hole_stats(s_.map);
		const QueuePair qp = make_queue_pair();

		int alive = 0;
		for (int i = 0; i < rn; ++i) {
			MoveDefenseInfo def{};
			const int uh = raw[i].use_hold;
			const auto [v, sp, is_ts] = eval_action_preview_ex(raw[i], &def, pre_hs.roof_holes, pre_hs.raw_holes,
				2, qp.nh[uh], qp.ncur[uh], &qp.nq[uh], true);
			const bool mk = is_ts || (!def.lethal_now && (def.clear >= 4 || def.attack >= 4
				|| (s_.combo >= 1 && def.clear > 0) || (check_pc && sp) || (hi_up && (def.clear > 0 || def.canceled > 0))));
			scored[i] = { raw[i], v, 0.0f, mk, sp || (under_up && def.clear > 0), !def.lethal_now && def.clear == 0 && (raw[i].use_hold || sp),
				def.lethal_now, def.safe_vs_up, def.canceled, def.clear, def.attack };
			alive += !def.lethal_now;
		}
		const int eff_n = (alive > 0 && alive < rn)
			? int(rg::remove_if(scored, scored + rn, [](const SA& s) { return s.lethal; }).begin() - scored) : rn;

		auto sa_better = [&](const SA& a, const SA& b) noexcept {
			if (a.lethal != b.lethal) return !a.lethal;
			if (under_up && a.safe_up != b.safe_up) return a.safe_up;
			if (under_up && !a.safe_up && !b.safe_up && (a.canceled != b.canceled || a.clear != b.clear))
				return std::pair{ a.canceled, a.clear } > std::pair{ b.canceled, b.clear };
			return a.v > b.v;
		};

		static constexpr std::array<int, 4> kMaxPick{ 32, 20, 18, 16 };
		const int max_pick = kMaxPick[(std::min)(node_depth, 3)];
		SA picked[32]; int keep_n = 0;
		if (eff_n <= max_pick) { rg::copy_n(scored, eff_n, picked); keep_n = eff_n; }
		else {
			bool taken[160]{}; int mk[160], rem[160], mk_n = 0, rem_n = 0;
			for (int i = 0; i < eff_n; ++i) if (scored[i].must_keep) mk[mk_n++] = i;
			rg::sort(vw::counted(mk, mk_n), [&](int a, int b) { return sa_better(scored[a], scored[b]); });
			for (int i = 0; i < mk_n && keep_n < (node_depth >= 3 ? 5 : 8); ++i) { picked[keep_n++] = scored[mk[i]]; taken[mk[i]] = true; }
			for (int i = 0; i < eff_n; ++i) if (!taken[i]) rem[rem_n++] = i;
			const int top_k = (std::min)(node_depth == 0 ? 20 : (node_depth <= 2 ? 13 : 10), rem_n);
			rg::partial_sort(rem, rem + top_k, rem + rem_n, [&](int a, int b) { return sa_better(scored[a], scored[b]); });
			for (int i = 0; i < top_k && keep_n < max_pick; ++i) picked[keep_n++] = scored[rem[i]];
			for (int i = top_k, ex = 0, cap_ex = (node_depth <= 1 ? 6 : 5); i < rem_n && ex < cap_ex && keep_n < max_pick; ++i)
				if (scored[rem[i]].soft_keep || (node_depth <= 3 && scored[rem[i]].quiet_setup)) { picked[keep_n++] = scored[rem[i]]; ++ex; }
		}

		if (use_nn && keep_n > 0) {
			static constexpr std::array<int, 5> kStageBCap{ 28, 14, 10, 8, 6 };
			if (const int sb = kStageBCap[(std::min)(node_depth, 4)]; keep_n > sb) { rg::sort(vw::counted(picked, keep_n), sa_better); keep_n = sb; }
			NNUEPairCache nn_ctx{};
			double pols[32]{}, vals[32]{}, sp = 0.0, sv = 0.0, sh = 0.0; int mhs[32]{};
			for (int i = 0; i < keep_n; ++i) {
				const auto o = eval_nnue_delta(picked[i].a, qp, nn_ctx, mhs[i]);
				pols[i] = o.policy_logit; vals[i] = o.value;
				sp += pols[i]; sv += vals[i]; sh += picked[i].v;
			}
			const double inv = 1.0 / double(keep_n), mp = sp * inv, mv = sv * inv, mh0 = sh * inv, hw = std::clamp(sp_.nn_prior_heur_w, 0.05, 1.0);
			for (int i = 0; i < keep_n; ++i) {
				const double rh = std::clamp((picked[i].v - mh0) * 0.25, -4.0, 4.0);
				const double rp = std::clamp(pols[i] - mp, -4.5, 4.5), rv = std::clamp((vals[i] - mv) * 2.5, -3.0, 3.0);
				const double wn = (mhs[i] >= w_.critical_height + 1) ? 0.50 : 1.0;
				picked[i].v = (1.0 - (1.0 - hw) * wn) * rh + wn * (sp_.nn_prior_pol_w * rp + sp_.nn_prior_val_w * rv);
				picked[i].pol_bonus = float(wn * std::clamp(sp_.nn_root_pol_scale * rp, -sp_.nn_root_pol_cap, sp_.nn_root_pol_cap));
			}
		}

		rg::sort(vw::counted(picked, keep_n), sa_better);
		keep_n = (std::min)(keep_n, cap);
		if (out_has_more) *out_has_more = (rn > keep_n);
		for (int i = 0; i < keep_n; ++i) {
			out[i] = picked[i].a;
			if (out_scores) out_scores[i] = picked[i].v;
			if (out_meta) out_meta[i] = picked[i].pack_meta();
			if (out_pol_bonus) out_pol_bonus[i] = picked[i].pol_bonus;
		}
		g_legal_actions.fetch_add(std::uint64_t(keep_n), std::memory_order_relaxed);
		return keep_n;
	}

	int fill_heuristic_actions_buf(Action* o, double* sc, int cap) const noexcept { return fill_legal_actions_buf(o, sc, cap, nullptr, true); } ///< @brief 强制纯启发式填充合法动作缓冲
	void fill_legal_actions(std::vector<Action>& o) const { Action b[32]; const int n = fill_legal_actions_buf(b, nullptr, 32); o.insert(o.end(), b, b + n); } ///< @brief 将前 32 个优先合法动作追加到容器
	[[nodiscard]] std::vector<Action> legal_actions() const { std::vector<Action> o; o.reserve(20); fill_legal_actions(o); return o; } ///< @brief 返回排序后的合法动作列表

	/// @brief 零分配单遍直潜选优（跳过 NodeCache 分配、排序与 Stage-B NNUE，专供深层惰性 plunge 使用）
	[[nodiscard]] bool pick_plunge_action(Action& out_act, std::uint32_t& out_meta) const noexcept {
		Action raw[160];
		const int rn = enumerate_raw_actions(raw, 160);
		if (rn == 0) return false;
		const bool under_up = (s_.up_att > 0);
		const auto pre_hs = detail::compute_fast_hole_stats(s_.map);
		const QueuePair qp = make_queue_pair();
		int best_i = -1; double best_v = -1e30; MoveDefenseInfo best_def{};
		auto better = [&](bool lethal, const MoveDefenseInfo& d, double v) noexcept {
			if (best_i < 0) return true;
			if (lethal != best_def.lethal_now) return !lethal;
			if (under_up && d.safe_vs_up != best_def.safe_vs_up) return d.safe_vs_up;
			if (under_up && !d.safe_vs_up && !best_def.safe_vs_up && (d.canceled != best_def.canceled || d.clear != best_def.clear))
				return std::pair{ d.canceled, d.clear } > std::pair{ best_def.canceled, best_def.clear };
			return v > best_v;
		};
		for (int i = 0; i < rn; ++i) {
			MoveDefenseInfo def{};
			const int uh = raw[i].use_hold;
			const auto [v, sp, is_ts] = eval_action_preview_ex(raw[i], &def, pre_hs.roof_holes, pre_hs.raw_holes,
				2, qp.nh[uh], qp.ncur[uh], &qp.nq[uh], true);
			(void)sp; (void)is_ts;
			if (better(def.lethal_now, def, v)) { best_i = i; best_v = v; best_def = def; }
		}
		if (best_i < 0) return false;
		out_act = raw[best_i];
		out_meta = std::uint32_t(pack_bf(BF<0, 1>{ best_def.safe_vs_up }, BF<8, 8>{ std::uint64_t(std::clamp(best_def.clear, 0, 255)) },
			BF<16, 8>{ std::uint64_t(std::clamp(best_def.canceled, 0, 255)) }, BF<24, 8>{ std::uint64_t(std::clamp(best_def.attack, 0, 255)) }));
		return true;
	}

	/// @brief 在给定候选动作集合中选出 1-ply 启发式评分最高者
	Action pick_best_heuristic(std::span<const Action> cs) const noexcept {
		aver::verify(!cs.empty(), "pick_best_heuristic 需要至少一个动作");
		return *rg::max_element(cs, {}, [&](const Action& a) noexcept { return std::get<0>(eval_action_preview_ex(a)); });
	}

	/// @brief 为模拟 rollout 以 ε-贪心方式采样下一步动作
	Action rollout_action(FastRNG& rng) const noexcept {
		Action b[32]; const int n = fill_legal_actions_buf(b, nullptr, 32);
		return n ? (((rng() & 31ULL) != 0ULL) ? b[0] : b[rng() % unsigned(n)]) : Action{};
	}

	/// @brief 原地零拷贝执行落子、消行、垃圾结算与统计更新，返回本步净发出攻击行
	int step_and_get_sent(const Action& act, bool track_compound = true) noexcept {
		if (s_.top_out) return 0;
		const int pre_b2b = s_.b2b, pre_pend = s_.up_att;
		const bool pre_empty_hold = (s_.hold == Piece::None);
		const auto [touched, tn] = (s_.full_nnue && !s_.virtual_garbage) ? touched_rows(act.land) : std::pair{ std::array<int, 4>{}, 0 };
		std::uint64_t pre_cols[kWidth]; int pre_top[kWidth];
		rg::copy_n(s_.map.data, kWidth, pre_cols); rg::copy_n(s_.map.top, kWidth, pre_top);
		(void)act.land.attach<false>(s_.map);
		std::uint64_t cm = 0;
		const int clear = s_.map.clear_lines(&cm);
		const int burned = clear ? burned_cells_of(act.land, cm) : 0;
		const int spin = spin_of(act.land);
		const bool pc = s_.map.empty();
		const Status st = resolve_status(pre_b2b, s_.combo, clear, spin, pc);
		const int canceled = (std::min)(st.attack, s_.up_att), sent = st.attack - canceled, rem = s_.up_att - canceled;
		const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
		s_.up_att = rem - imm_rise;

		if (act.use_hold) {
			if (pre_empty_hold) { if ((s_.q_det_mask & 1U) == 0U) s_.stochastic_path = true; s_.hold = s_.cur; s_.hold_det = s_.cur_det; shift_q(); }
			else { if (!s_.hold_det) s_.stochastic_path = true; s_.hold = s_.cur; s_.hold_det = s_.cur_det; }
		}
		else if (!s_.cur_det) s_.stochastic_path = true;
		s_.cur_det = (s_.q_det_mask & 1U) != 0U; s_.cur = s_.q[0]; shift_q();

		if (imm_rise > 0) {
			if (s_.virtual_garbage) s_.risen_garb += imm_rise;
			else { apply_garbage(imm_rise); s_.stochastic_path = true; }
		}

		st_.burned_cells += std::size_t(burned); st_.last_burned = burned; st_.last_rise = imm_rise;
		st_.lines += std::size_t(clear); st_.total_attack += std::size_t(st.attack);
		st_.b2b_attack += std::size_t(st.b2b_attack); st_.total_canceled += std::size_t(canceled); st_.total_sent += std::size_t(sent);
		if (clear > 0) { if (spin == 1) ++st_.t_mini; else if (spin == 2) ++st_.tspins[(std::min)(2, clear - 1)]; else ++st_.clears[(std::min)(3, clear - 1)]; }
		st_.waste_t += (act.land.type == Piece::T && !pc && !(spin == 2 && clear >= 2));
		st_.waste_i += (act.land.type == Piece::I && clear < 4);
		st_.b2b_hits += st.b2b_hit; st_.pc_count += pc;
		if (track_compound) { const bool hc = (s_.map.roof < kVisibleH) && (scan_tslots(s_.map, 3).compound > 0); st_.compound_tslots += (hc && !st_.prev_had_compound); st_.prev_had_compound = hc; }

		s_.nnue_meta = pack_nnue_meta(clear, spin, act.use_hold, pc);
		const int mh = max_height();
		if (s_.full_nnue) {
			if (s_.virtual_garbage) nnue_dirty_ = true;
			else if (clear == 0 && imm_rise == 0) {
				ensure_nnue_acc();
				for (int k = 0; k < tn; ++k) { const auto r = touched[k], nm = int(s_.map.row(r) & 0x3FFU); s_.full_nnue->apply_row_delta(nnue_acc_, r, nnue_rows_[r], std::uint16_t(nm)); nnue_rows_[r] = std::uint16_t(nm); }
			}
			else nnue_refresh();
		}

		int pre_rh = -1, pre_raw = -1;
		detail::FastHoleStats phs{};
		if (clear > 0) {
			pre_rh = pre_raw = 0;
			for (int x = 0; x < kWidth; ++x) if (pre_top[x] > 1)
				if (const std::uint64_t e = (~pre_cols[x]) & ((1ULL << pre_top[x]) - 1ULL)) { pre_raw += std::popcount(e); pre_rh += std::popcount(e & (pre_cols[x] >> 1)); }
			phs = detail::compute_fast_hole_stats(s_.map);
		}
		double step_acc = evaluate_action(act.land, act.use_hold, clear, pre_b2b > 0, st.b2b > 0, st.b2b_hit, st.combo,
			pc, canceled, sent, pre_pend, mh, w_, burned, phs.roof_holes, imm_rise, phs.raw_holes, phs.self_holes, pre_rh, pre_raw);
		if (step_acc > 0.0 && s_.search_depth > 0) {
			const double d0 = kDepthDisc[(std::min)(9, s_.search_depth)];
			step_acc *= (st.combo >= 3) ? (0.5 * (1.0 + d0)) : d0;
		}
		s_.acc_eval += step_acc; s_.last_step_acc = step_acc / 100.0; s_.search_acc += s_.last_step_acc;
		s_.path_attack += st.attack; s_.dry_streak = st.attack > 0 ? 0 : (s_.dry_streak + 1);
		if (std::size_t(++s_.search_depth) > s_.det_horizon) s_.stochastic_path = true;
		s_.b2b = st.b2b; s_.combo = st.combo;
		st_.mcmb = (std::max)(st_.mcmb, std::size_t(st.combo)); st_.max_attack = (std::max)(st_.max_attack, std::size_t(st.attack)); ++st_.pieces;
		check_top_out();
		if (s_.top_out && imm_rise > 0) s_.dead_from_rise = true;
		return sent;
	}

	/// @brief 执行一步搜索推演状态转移（不追踪复合 T 槽统计）
	void step(const Action& act) noexcept { (void)step_and_get_sent(act, false); }

	/// @brief 在根节点搜索开始前重置路径累计项、干枯计数与精确确定性视界（0..∞ 无硬编码截断）
	void reset_search_path() noexcept {
		s_.search_acc = s_.last_step_acc = 0.0; s_.search_depth = s_.path_attack = 0;
		s_.path_start_holes = holes(); s_.path_start_mh = max_height();
		s_.stochastic_path = false; s_.cur_det = s_.hold_det = true;
		s_.det_horizon = 1 + known_preview_count();
	}

	/// @brief 计算搜索路径的爆发奖励与连续干枯/低攻节奏惩罚
	[[nodiscard]] double chain_tempo_penalty(int d, int atk, int dry, int post_raw_holes, int eff_mh, int rem_garb, bool pc_run) const noexcept {
		double pen = (atk >= 10) ? (sp_.burst_lin * double((std::min)(atk, 28) - 9) + sp_.burst_quad * double((std::min)(atk, 28) - 9) * double((std::min)(atk, 28) - 9)) : 0.0;
		const int hcut = (std::max)(0, s_.path_start_holes - post_raw_holes);
		const bool genuine_dig = (hcut >= 2 && eff_mh < s_.path_start_mh);
		const double rel = pc_run ? 0.0 : (genuine_dig ? 0.45 : 1.0);
		const double pres = 1.0 + (eff_mh >= 10 ? 0.35 : 0.0) + (rem_garb > 0 ? 0.45 : 0.0);
		if (const int ds = (std::max)(3, sp_.tempo_dry_start); dry >= ds && (sp_.tempo_dry_lin > 0.0 || sp_.tempo_dry_quad > 0.0)) {
			const double ov = double(dry - (ds - 1));
			pen -= rel * pres * (sp_.tempo_dry_lin * ov + sp_.tempo_dry_quad * ov * ov);
		}
		if (d >= 5 && sp_.tempo_atk_pen > 0.0) {
			const double tgt = ((eff_mh >= 11 || rem_garb > 0) ? 4.5 : 3.5) * (double((std::min)(d, 7)) / 7.0);
			if (double(atk) < tgt && hcut < 3) pen -= rel * sp_.tempo_atk_pen * (tgt - double(atk));
		}
		return pen;
	}

	/// @brief 在确定性视界边界执行带 TT 缓存的 1-ply 精确最大值求解
	[[nodiscard]] double best_1ply_horizon(double root_board, double prior_rate, bool* out_all_dead = nullptr) const noexcept {
		if (s_.top_out) { if (out_all_dead) *out_all_dead = true; return -100.0 + (std::min)(10.0, 0.5 * double(s_.search_depth)); }
		const bool use_nn = (s_.full_nnue && !s_.leaf_only_nnue && sp_.nn_horizon_enable);
		const int next_d = s_.search_depth + 1;
		const double base_v = fair_node_score(s_.search_acc, 0.0, root_board, next_d, prior_rate);
		const Piece q0 = (s_.q_det_mask & 1U) ? s_.q[0] : Piece::None, q1 = (s_.q_det_mask & 2U) ? s_.q[1] : Piece::None;
		const std::uint64_t hkey = s_.map.hash64(pack_bf(
			BF<0, 4>{ std::uint64_t(int(s_.cur) + 2) }, BF<4, 4>{ std::uint64_t(int(s_.hold) + 2) },
			BF<8, 1>{ s_.can_hold }, BF<9, 1>{ s_.b2b > 0 }, BF<10, 4>{ std::uint64_t((std::min)(15, s_.combo)) },
			BF<14, 6>{ std::uint64_t((std::min)(63, s_.up_att)) }, BF<20, 5>{ std::uint64_t((std::min)(31, s_.risen_garb)) },
			BF<25, 4>{ std::uint64_t((std::min)(15, s_.dry_streak)) }, BF<29, 3>{ std::uint64_t((std::min)(6, s_.path_attack)) },
			BF<32, 4>{ std::uint64_t((std::min)(15, s_.search_depth)) }, BF<36, 1>{ std::uint64_t((s_.bag_mask >> 2) & 1U) },
			BF<37, 2>{ std::uint64_t(s_.q_det_mask & 3U) }, BF<39, 4>{ std::uint64_t(int(q0) + 2) },
			BF<43, 4>{ std::uint64_t(int(q1) + 2) }, BF<47, 1>{ use_nn }, BF<48, 16>{ 0x73B1ULL }))
			^ (std::uint64_t((std::min)(31, s_.path_attack)) * 0x9E3779B97F4A7C15ULL);

		double c_delta = 0.0; bool c_dead = false;
		if (detail::tls_horizon_tt.probe(hkey, c_delta, c_dead)) {
			if (out_all_dead) *out_all_dead = c_dead;
			return c_dead ? (-100.0 + (std::min)(10.0, 0.5 * double(next_d))) : (base_v + c_delta);
		}
		Action raw[160];
		const int rn = enumerate_raw_actions(raw, 160);
		if (rn == 0) { if (out_all_dead) *out_all_dead = true; detail::tls_horizon_tt.store(hkey, 0.0, true); return -100.0 + (std::min)(10.0, 0.5 * double(s_.search_depth)); }
		return use_nn ? horizon_solve<true>(root_board, prior_rate, base_v, hkey, raw, rn, out_all_dead)
			: horizon_solve<false>(root_board, prior_rate, base_v, hkey, raw, rn, out_all_dead);
	}

	/// @brief 计算当前棋盘的纯启发式静态地形分（统一 max_ts=2 以复用全树 EvalTT，已施加虚拟垃圾阻尼）
	[[nodiscard]] double heuristic_board_score() const noexcept {
		if (s_.top_out) return -100.0;
		const int eff_mh = max_height();
		return damp_risen_terrain(evaluate_board_map(s_.map, eff_mh, s_.b2b > 0, s_.combo, s_.up_att, s_.hold, s_.cur,
			s_.virtual_garbage ? det_preview_q() : s_.q, s_.bag_mask, w_, nullptr, 2) / 100.0, s_.risen_garb, eff_mh);
	}

	/// @brief 计算融合 NNUE 叶价值（若启用）后的完整地形势能分
	[[nodiscard]] double terrain_score() const noexcept {
		if (s_.top_out) return -100.0;
		const double hv = heuristic_board_score();
		if (s_.full_nnue && (sp_.nn_leaf_val_scale != 0.0 || sp_.nn_leaf_pol_scale != 0.0)) {
			ensure_nnue_acc(); const auto nq = next_ids(); const int eff_mh = max_height();
			const auto out = s_.full_nnue->eval(nnue_acc_, s_.map.data, nnue_piece(s_.cur), nnue_piece(s_.hold), nq.data(),
				s_.b2b ? 1 : 0, std::uint8_t((std::min)(7, s_.combo)), std::uint8_t((std::min)(9, s_.up_att)), std::uint8_t((std::min)(19, eff_mh)), s_.nnue_meta);
			return blend_nnue_leaf(hv, out, eff_mh, s_.risen_garb);
		}
		return hv;
	}

	[[nodiscard]] DualEval dual_eval() const noexcept { return { s_.search_acc, terrain_score() }; }                        ///< @brief 返回动作轨与地形轨双轨评估值
	[[nodiscard]] double evaluate_p0() const noexcept { return s_.top_out ? -100.0 : (s_.search_acc + terrain_score()); }  ///< @brief 返回不扣根基准的双轨原始总分
	[[nodiscard]] double eval_action_heuristic_1ply(const Action& act) const noexcept { return std::get<0>(eval_action_preview_ex(act)); } ///< @brief 计算单个动作的 1-ply 启发式前瞻分

	/// @brief 计算跨深度公平 Bellman 势能差分总分（含路径节奏惩罚与 PC 豁免）
	[[nodiscard]] double evaluate_fair(double root_board, double prior_rate = 0.0, double hs = kDepthFairHorizon) const noexcept {
		if (s_.top_out) return -100.0 + (std::min)(10.0, 0.5 * double(s_.search_depth));
		const int eff_mh = max_height(), h_raw = holes();
		const bool pc_run = (eff_mh <= 4 && s_.up_att == 0 && h_raw == 0) && pc_need_for(s_.map, s_.cur, s_.q, s_.hold) > 0;
		return fair_node_score(s_.search_acc + chain_tempo_penalty(s_.search_depth, s_.path_attack, s_.dry_streak, h_raw, eff_mh, s_.up_att, pc_run),
			terrain_score(), root_board, s_.search_depth, prior_rate, hs);
	}

	/// @brief 打包当前局面与 MCTS 目标值为 NNUE 训练样本快照
	[[nodiscard]] SampleSnap make_snap(float mcts_v, float pol) const noexcept {
		SampleSnap sn{ .cur = nnue_piece(s_.cur), .hold = nnue_piece(s_.hold), .b2b = std::uint8_t(s_.b2b > 0),
			.cmb = std::uint8_t((std::min)(15, s_.combo)), .pend = std::uint8_t((std::min)(31, s_.up_att)),
			.mh = std::uint8_t((std::min)(20, max_height())), .meta = s_.nnue_meta, .mcts_v = mcts_v, .pol = pol };
		s_.map.to_rows20(sn.rows); rg::transform(s_.q, sn.nq, nnue_piece);
		return sn;
	}

private:
	struct Status { int attack = 0, b2b_attack = 0, b2b = 0, combo = 0; bool b2b_hit = false; };
	struct QueuePair { Piece nh[2]{}, ncur[2]{}; std::array<Piece, 5> nq[2]{}; };
	struct NNUEPairCache { NNUEAcc acc[2]{}; std::uint8_t ncur[2]{}, nh[2]{}, nq[2][5]{}; bool acc_ready = false, meta_ready[2]{ false, false }, pre_ready[2]{ false, false }; };
	struct MoveSim { TetrisMap nm; Status st; MoveDefenseInfo def; int clear, burned, spin, canceled, sent, rem, imm_rise, rem_after, tot_risen, eff_mh; bool pc; };

	/// @brief POD 热搜索状态（所有模拟重置通过单行 s_ = src.s_ 零分配完成，known_data 指向共享任意长预览）
	struct SimState {
		TetrisMap map{}; Piece cur = Piece::None, hold = Piece::None;
		bool can_hold = true, top_out = false, dead_from_rise = false, messy = false, leaf_only_nnue = false, can180 = true, stochastic_path = false, virtual_garbage = false;
		const NNUEEngine* full_nnue = nullptr;
		const Piece* known_data = nullptr;
		std::size_t known_len = 0, known_i = 0, det_horizon = 1;
		std::uint8_t nnue_meta = 0, bag_mask = 0x7Fu, q_det_mask = 0U;
		bool cur_det = true, hold_det = true;
		int dy_spawn = 0, up_att = 0, risen_garb = 0, b2b = 0, combo = 0, last_gcol = 4;
		std::array<Piece, 5> q{}; FastRNG rng{};
		double acc_eval = 0.0, search_acc = 0.0, last_step_acc = 0.0;
		int search_depth = 0, dry_streak = 0, path_attack = 0, path_start_holes = 0, path_start_mh = 0;
	};

	/// @brief 冷态对局技战术统计（不参与搜索热状态拷贝）
	struct GameStats {
		std::size_t pieces = 0, lines = 0, total_attack = 0, b2b_attack = 0, total_sent = 0, total_canceled = 0;
		std::array<std::size_t, 4> clears{}; std::array<std::size_t, 3> tspins{};
		std::size_t t_mini = 0, waste_t = 0, waste_i = 0, compound_tslots = 0, burned_cells = 0, pc_count = 0, b2b_hits = 0, mcmb = 0, max_attack = 0;
		int last_burned = 0, last_rise = 0; bool prev_had_compound = false;
	};

	static constexpr int spin_of(const TetrisNode& l) noexcept { return (l.lastRotate && l.spin) ? (l.mini ? 1 : 2) : 0; } ///< @brief 提取落点旋转类型（0=无 / 1=Mini / 2=Full T-Spin）
	static constexpr double damp_risen_terrain(double v, int r, int mh) noexcept { return (r >= 3 && mh >= 15 && v > 0.0) ? (v / (1.0 + 0.15 * double(r))) : v; } ///< @brief 高危虚拟垃圾下对正向地形分施加阻尼
	static constexpr int spawn_roof_of(const int* top) noexcept { return (std::max)((std::max)(top[3], top[4]), (std::max)(top[5], top[6])); } ///< @brief 计算中间 4 列（x=3..6）最高堆叠行
	[[nodiscard]] QueuePair make_queue_pair() const noexcept { QueuePair qp{}; for (int uh : { 0, 1 }) qp.nq[uh] = next_preview_after(uh != 0, qp.nh[uh], qp.ncur[uh]); return qp; } ///< @brief 预计算不 Hold / Hold 两种分支的下一拍预览窗口

	/// @brief 将消行、旋转、Hold 与 PC 标志压缩为 7-bit NNUE 动作元数据
	static constexpr std::uint8_t pack_nnue_meta(int c, int sp, bool uh, bool pc) noexcept {
		return std::uint8_t(pack_bf(BF<0, 3>{ std::uint64_t((std::min)(4, c)) }, BF<3, 2>{ std::uint64_t(sp) }, BF<5, 1>{ uh }, BF<6, 1>{ pc }));
	}

	/// @brief 按标准对战规则结算单步攻击行、B2B 与 Combo 状态
	static constexpr Status resolve_status(int pb, int pc0, int cl, int sp, bool pc) noexcept {
		Status s{ 0, 0, pb, cl > 0 ? pc0 + 1 : 0, false };
		if (cl <= 0) return s;
		int atk = (sp == 2) ? kTSpinAtk[(std::min)(cl, 4)] : (sp == 1 ? (cl >= 2 ? 1 : 0) : kNormAtk[(std::min)(cl, 4)]);
		if (cl == 4 || sp != 0) { if (pb > 0) { ++atk; s.b2b_hit = true; } s.b2b = pb + 1; s.b2b_attack = atk; } else s.b2b = 0;
		atk += kComboAtk[std::clamp(s.combo, 0, 11)];
		if (pc) { atk += 10; s.b2b_attack += 10; }
		s.attack = atk; return s;
	}

	/// @brief 统计当前落块 4 格中落在消行掩码内的格数
	static int burned_cells_of(const TetrisNode& l, std::uint64_t cm) noexcept {
		int b = 0;
		for (const auto& p : l.data().points) b += (unsigned(l.y + p.y) < 64U && ((cm >> (l.y + p.y)) & 1ULL));
		return b;
	}

	/// @brief 收集当前落块触及的去重可见行号（供 NNUE 增量行更新）
	static std::pair<std::array<int, 4>, int> touched_rows(const TetrisNode& l) noexcept {
		std::array<int, 4> rows{ -1, -1, -1, -1 }; int tn = 0;
		for (const auto& pt : l.data().points) {
			const int gy = l.y + pt.y;
			if (unsigned(gy) >= kVisibleH) continue;
			bool dup = false; for (int k = 0; k < tn; ++k) if (rows[k] == gy) { dup = true; break; }
			if (!dup) rows[tn++] = gy;
		}
		return { rows, tn };
	}

	/// @brief 估算当前低空棋盘达成 Perfect Clear 所需的最少剩余块数
	static int pc_need_for(const TetrisMap& nm, Piece cur, const std::array<Piece, 5>& nq, Piece hold) noexcept {
		std::array<int, 5> nids{}; rg::transform(nq, nids.begin(), piece_id);
		return detail::compute_pc_need_raw(nm.data, nm.count, nm.top, 0, piece_id(cur), nids, piece_id(hold));
	}

	/// @brief 按盘面高度与虚拟垃圾行数门控融合启发式地形分与 NNUE 价值输出
	[[nodiscard]] double blend_nnue_leaf(double hv, const NNUEOut& o, int eff_mh, int tot_r) const noexcept {
		const double cap = (std::max)(0.0, sp_.nn_leaf_cap);
		const double nv = std::clamp(double(o.policy_logit) * sp_.nn_leaf_pol_scale + double(o.value) * sp_.nn_leaf_val_scale, -cap, cap);
		double wn = (nv <= 0.0 || eff_mh <= w_.critical_height - 1) ? 1.0 : 0.45;
		if (tot_r >= 4) wn = 0.0; else if (tot_r >= 2) wn *= 0.25;
		return sp_.nn_heur_leaf_scale * hv + wn * nv;
	}

	/// @brief 原地推演单步动作的落子消行、抵消结算与精确出生重叠防顶死判定（已知块测单块、未知块测全 7 块）
	void simulate_move_into(MoveSim& m, const Action& act, Piece det_ncur) const noexcept {
		m.nm = s_.map; (void)act.land.attach<false>(m.nm);
		std::uint64_t cm = 0; m.clear = m.nm.clear_lines(&cm); m.burned = m.clear ? burned_cells_of(act.land, cm) : 0;
		m.spin = spin_of(act.land); m.pc = m.nm.empty(); m.st = resolve_status(s_.b2b, s_.combo, m.clear, m.spin, m.pc);
		m.canceled = (std::min)(m.st.attack, s_.up_att); m.sent = m.st.attack - m.canceled; m.rem = s_.up_att - m.canceled;
		m.imm_rise = (m.clear == 0 && m.rem > 0) ? (std::min)(8, m.rem) : 0; m.rem_after = m.rem - m.imm_rise;
		m.tot_risen = s_.risen_garb + m.imm_rise; m.eff_mh = m.nm.roof + m.tot_risen;
		const int sroof = spawn_roof_of(m.nm.top);
		const bool lethal = next_spawn_blocked(m.nm, det_ncur, s_.dy_spawn, m.tot_risen);
		const bool safe = !lethal && (s_.up_att == 0 || m.clear > 0 || !next_spawn_blocked(m.nm, det_ncur, s_.dy_spawn, s_.risen_garb + m.rem));
		m.def = { m.clear, m.st.attack, m.canceled, m.rem, m.nm.roof, sroof, m.imm_rise, lethal, safe };
	}

	/// @brief 按需延迟转换指定 Hold 分支的 NNUE 预览队列特征编号
	void ensure_nnue_meta(const QueuePair& qp, NNUEPairCache& c, int uh) const noexcept {
		if (!c.meta_ready[uh]) { c.ncur[uh] = nnue_piece(qp.ncur[uh]); c.nh[uh] = nnue_piece(qp.nh[uh]); for (int j = 0; j < 5; ++j) c.nq[uh][j] = nnue_piece(qp.nq[uh][j]); c.meta_ready[uh] = true; }
	}

	/// @brief 基于已落子棋盘执行增量（不消行）或全量（消行）NNUE 推理
	[[nodiscard]] NNUEOut eval_nnue_post(const Action& act, const TetrisMap& nm, int clear, int spin, bool pc,
		int b2b, int combo, int rem_after, int eff_mh, const QueuePair& qp, NNUEPairCache& c, int uh) const noexcept {
		ensure_nnue_meta(qp, c, uh);
		NNUEAcc tmp; const bool use_pre = (clear == 0);
		if (use_pre) {
			if (!c.acc_ready) { ensure_nnue_acc(); c.acc_ready = true; }
			if (!c.pre_ready[uh]) { s_.full_nnue->copy_acc(c.acc[uh], nnue_acc_); s_.full_nnue->add_queue_ctx(c.acc[uh], c.ncur[uh], c.nh[uh], c.nq[uh]); c.pre_ready[uh] = true; }
			s_.full_nnue->copy_acc(tmp, c.acc[uh]);
			const auto [rows, tn] = touched_rows(act.land);
			for (int k = 0; k < tn; ++k) s_.full_nnue->apply_row_delta(tmp, rows[k], nnue_rows_[rows[k]], std::uint16_t(nm.row(rows[k]) & 0x3FFU));
		}
		else { std::uint16_t r20[20]; nm.to_rows20(r20); s_.full_nnue->refresh_board(tmp, r20, nm.roof); }
		return s_.full_nnue->eval(tmp, nm.data, c.ncur[uh], c.nh[uh], c.nq[uh], b2b > 0, std::uint8_t((std::min)(7, combo)),
			std::uint8_t((std::min)(9, rem_after)), std::uint8_t((std::min)(19, eff_mh)), pack_nnue_meta(clear, spin, act.use_hold, pc), use_pre);
	}

	/// @brief Stage-B 轻量增量 NNUE 评分路径（跳过冗余防顶死与烧格计算）
	[[nodiscard]] NNUEOut eval_nnue_delta(const Action& act, const QueuePair& qp, NNUEPairCache& c, int& out_eff_mh) const noexcept {
		TetrisMap nm = s_.map; (void)act.land.attach<false>(nm);
		const int clear = nm.clear_lines(), spin = spin_of(act.land);
		const bool pc = nm.empty();
		const Status st = resolve_status(s_.b2b, s_.combo, clear, spin, pc);
		const int rem = s_.up_att - (std::min)(st.attack, s_.up_att);
		const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
		out_eff_mh = nm.roof + s_.risen_garb + imm_rise;
		return eval_nnue_post(act, nm, clear, spin, pc, st.b2b, st.combo, rem - imm_rise, out_eff_mh, qp, c, act.use_hold);
	}

	/// @brief 编译期特化视界 1-ply 求解器（UseNN=false 时零成本移除 Top-10 候选数组）
	template <bool UseNN>
	[[nodiscard]] double horizon_solve(double root_board, double prior_rate, double base_v,
		std::uint64_t hkey, const Action* raw, int rn, bool* out_all_dead) const noexcept {
		const int next_d = s_.search_depth + 1;
		const double disc = kDepthDisc[(std::min)(9, s_.search_depth)];
		const QueuePair qp = make_queue_pair();
		const auto pre_hs = detail::count_hole_stats_ext(s_.map);
		const bool forbid_eh = (s_.hold == Piece::None && (s_.q_det_mask & 1U) == 0U);
		struct HCand { int idx = 0; double heur_v = -1e30, acc_eff = 0.0, heur_t = 0.0; MoveSim sim{}; };
		struct Empty {};
		static constexpr int kTop = 10;
		std::conditional_t<UseNN, std::array<HCand, kTop>, Empty> top_safe{}, top_any{};
		int n_safe = 0, n_any = 0; double best_safe = -1e30, best_any = -1e30; bool any_safe = false, any_alive = false;
		auto ins = [](auto& arr, int& cnt, const HCand& c) noexcept {
			if (cnt == kTop && c.heur_v <= arr[kTop - 1].heur_v) return;
			int p = (cnt < kTop) ? cnt++ : (kTop - 1);
			while (p > 0 && c.heur_v > arr[p - 1].heur_v) { arr[p] = arr[p - 1]; --p; }
			arr[p] = c;
		};
		MoveSim m;
		for (int i = 0; i < rn; ++i) {
			const Action& act = raw[i];
			if (forbid_eh && act.use_hold) continue;
			const int uh = act.use_hold;
			simulate_move_into(m, act, det_next_after(act.use_hold));
			if (m.def.lethal_now) continue;
			any_alive = true;
			const auto hs = detail::compute_fast_hole_stats(m.nm);
			double sacc = evaluate_action(act.land, act.use_hold, m.clear, s_.b2b > 0, m.st.b2b > 0, m.st.b2b_hit, m.st.combo,
				m.pc, m.canceled, m.sent, s_.up_att, m.eff_mh, w_, m.burned, hs.roof_holes, m.imm_rise, hs.raw_holes, hs.self_holes, pre_hs.roof, pre_hs.raw);
			if (sacc > 0.0) sacc *= (m.st.combo >= 3) ? (0.5 * (1.0 + disc)) : disc;
			const bool pc_run = (m.eff_mh <= 4 && m.rem == 0) && (m.pc || (hs.raw_holes == 0 && pc_need_for(m.nm, qp.ncur[uh], qp.nq[uh], qp.nh[uh]) > 0));
			const double acc_eff = s_.search_acc + sacc / 100.0 + chain_tempo_penalty(next_d, s_.path_attack + m.st.attack, m.st.attack > 0 ? 0 : s_.dry_streak + 1, hs.raw_holes, m.eff_mh, m.rem, pc_run);
			const double ht = evaluate_board_map(m.nm, m.eff_mh, m.st.b2b > 0, m.st.combo, m.rem, qp.nh[uh], qp.ncur[uh], qp.nq[uh], s_.bag_mask, w_, nullptr, 2, &hs, true) / 100.0;
			const double h_scale = (UseNN || (s_.full_nnue && (sp_.nn_leaf_val_scale != 0.0 || sp_.nn_leaf_pol_scale != 0.0))) ? sp_.nn_heur_leaf_scale : 1.0;
			const double v = fair_node_score(acc_eff, damp_risen_terrain(h_scale * ht, m.tot_risen, m.eff_mh), root_board, next_d, prior_rate);
			if constexpr (UseNN) {
				any_safe |= m.def.safe_vs_up;
				const bool ia = (n_any < kTop || v > top_any[kTop - 1].heur_v), is = m.def.safe_vs_up && (n_safe < kTop || v > top_safe[kTop - 1].heur_v);
				if (ia || is) { HCand c{ i, v, acc_eff, ht, m }; if (ia) ins(top_any, n_any, c); if (is) ins(top_safe, n_safe, c); }
			}
			else { if (m.def.safe_vs_up) { any_safe = true; best_safe = (std::max)(best_safe, v); } best_any = (std::max)(best_any, v); }
		}
		if (!any_alive) { if (out_all_dead) *out_all_dead = true; detail::tls_horizon_tt.store(hkey, 0.0, true); return -100.0 + (std::min)(10.0, 0.5 * double(next_d)); }
		if (out_all_dead) *out_all_dead = false;
		if constexpr (!UseNN) { const double r = any_safe ? best_safe : best_any; detail::tls_horizon_tt.store(hkey, r - base_v, false); return r; }
		else {
			NNUEPairCache nc{};
			const auto& arr = any_safe ? top_safe : top_any; const int cnt = any_safe ? n_safe : n_any;
			const double cap = (std::max)(0.0, sp_.nn_leaf_cap); double best_nn = -1e30;
			for (int k = 0; k < cnt && (k == 0 || arr[k].heur_v + cap > best_nn); ++k) {
				const Action& act = raw[arr[k].idx]; const auto& sm = arr[k].sim;
				const auto no = eval_nnue_post(act, sm.nm, sm.clear, sm.spin, sm.pc, sm.st.b2b, sm.st.combo, sm.rem_after, sm.eff_mh, qp, nc, act.use_hold);
				const double t = damp_risen_terrain(blend_nnue_leaf(arr[k].heur_t, no, sm.eff_mh, sm.tot_risen), sm.tot_risen, sm.eff_mh);
				best_nn = (std::max)(best_nn, fair_node_score(arr[k].acc_eff, t, root_board, next_d, prior_rate));
			}
			detail::tls_horizon_tt.store(hkey, best_nn - base_v, false); return best_nn;
		}
	}

	/// @brief 计算单步动作的双轨启发式前瞻评分，并输出防顶死与特殊战术标记
	std::tuple<double, bool, bool> eval_action_preview_ex(const Action& act, MoveDefenseInfo* out_def = nullptr,
		int pre_rh = -1, int pre_raw = -1, int max_ts = 3,
		Piece pre_nh = Piece::None, Piece pre_ncur = Piece::None, const std::array<Piece, 5>* pre_nq = nullptr, bool use_tt = true) const noexcept {
		Piece nh = pre_nh, ncur = pre_ncur; std::array<Piece, 5> nq_loc{};
		if (!pre_nq) nq_loc = next_preview_after(act.use_hold, nh, ncur);
		const auto& nq = pre_nq ? *pre_nq : nq_loc;
		MoveSim m;
		simulate_move_into(m, act, det_next_after(act.use_hold));
		if (out_def) *out_def = m.def;
		if (m.def.lethal_now) return { -99.0 - double((std::max)(0, m.eff_mh - kVisibleH)) + 0.5 * double(m.canceled), false, false };
		const auto hs = detail::compute_fast_hole_stats(m.nm); bool has_sp = false;
		const double acc = evaluate_action(act.land, act.use_hold, m.clear, s_.b2b > 0, m.st.b2b > 0, m.st.b2b_hit, m.st.combo,
			m.pc, m.canceled, m.sent, s_.up_att, m.eff_mh, w_, m.burned, hs.roof_holes, m.imm_rise, hs.raw_holes, hs.self_holes, pre_rh, pre_raw);
		const double terr = damp_risen_terrain(evaluate_board_map(m.nm, m.eff_mh, m.st.b2b > 0, m.st.combo, m.rem, nh, ncur, nq, s_.bag_mask, w_, &has_sp, max_ts, &hs, use_tt), m.tot_risen, m.eff_mh);
		return { (acc + terr) / 100.0, has_sp || m.pc || (m.clear >= 4), (m.spin == 2 && m.clear > 0) };
	}

	/// @brief 按 7-Bag 规则均匀随机抽取一块（仅在已知预览耗尽时调用）
	Piece draw_bag() noexcept {
		if (s_.bag_mask == 0U) s_.bag_mask = 0x7FU;
		int avail[7], n = 0; for (int i = 0; i < 7; ++i) if (s_.bag_mask & (1U << i)) avail[n++] = i;
		const int pick = avail[s_.rng() % unsigned(n)]; s_.bag_mask &= std::uint8_t(~(1U << pick));
		return piece_from_id(pick);
	}

	/// @brief 优先从任意长度已知预览尾巴取块，耗尽后回退至 7-Bag 随机补发
	Piece draw() noexcept {
		if (s_.known_data && s_.known_i < s_.known_len) return s_.known_data[s_.known_i++];
		return draw_bag();
	}

	/// @brief 将 5 槽滚动预览窗口左移一位并补入新块，同时更新确定性掩码
	void shift_q() noexcept {
		const bool det = (s_.known_data != nullptr && s_.known_i < s_.known_len);
		s_.q[0] = s_.q[1]; s_.q[1] = s_.q[2]; s_.q[2] = s_.q[3]; s_.q[3] = s_.q[4]; s_.q[4] = draw();
		s_.q_det_mask = std::uint8_t((s_.q_det_mask >> 1) | (det ? 16U : 0U));
	}

	/// @brief 按确定性位掩码屏蔽随机预测槽，返回纯已知 5 槽特征窗口
	[[nodiscard]] std::array<Piece, 5> det_preview_q() const noexcept {
		std::array<Piece, 5> o{}; for (int i = 0; i < 5; ++i) o[i] = ((s_.q_det_mask >> i) & 1U) ? s_.q[i] : Piece::None; return o;
	}

	/// @brief 推演执行或不执行 Hold 后的下拍暂存块、当前块与 5 槽特征预览窗口（自动衔接任意长已知预览）
	[[nodiscard]] std::array<Piece, 5> next_preview_after(bool uh, Piece& out_nh, Piece& out_ncur) const noexcept {
		const auto src = s_.virtual_garbage ? det_preview_q() : s_.q;
		const Piece e0 = (s_.known_data && s_.known_i < s_.known_len) ? s_.known_data[s_.known_i] : Piece::None;
		const Piece e1 = (s_.known_data && s_.known_i + 1 < s_.known_len) ? s_.known_data[s_.known_i + 1] : Piece::None;
		const bool eh = (uh && s_.hold == Piece::None);
		out_nh = uh ? s_.cur : s_.hold; out_ncur = eh ? src[1] : src[0];
		return eh ? std::array<Piece, 5>{ src[2], src[3], src[4], e0, e1 } : std::array<Piece, 5>{ src[1], src[2], src[3], src[4], e0 };
	}

	/// @brief 若 NNUE 累加器已脏则按当前棋盘重建特征累加器
	void ensure_nnue_acc() const noexcept {
		if (nnue_dirty_ && s_.full_nnue) { s_.map.to_rows20(nnue_rows_.data()); s_.full_nnue->refresh_board(nnue_acc_, nnue_rows_.data(), s_.map.roof); nnue_dirty_ = false; }
	}

	/// @brief 强制标记并刷新当前棋盘的 NNUE 特征累加器
	void nnue_refresh() noexcept { nnue_dirty_ = (s_.full_nnue != nullptr); ensure_nnue_acc(); }

	/// @brief 向棋盘底部推入 n 行真实垃圾行（仅物理 40 行顶棚溢出时置顶出，出生区重叠由 check_top_out 精确判定）
	void apply_garbage(int n) noexcept {
		const std::uint64_t full = (1ULL << s_.map.width) - 1ULL;
		const int ceil_bit = (std::max)(0, s_.map.height - 1);
		if (!s_.messy && n > 0 && (s_.rng() % 10ULL) < 7ULL) s_.last_gcol = int(s_.rng() % 10ULL);
		for (int g = 0; g < n; ++g) {
			if (s_.messy) { int nc = int(s_.rng() % 9ULL); s_.last_gcol = nc + (nc >= s_.last_gcol); }
			if (rg::any_of(vw::counted(s_.map.data, s_.map.width), [ceil_bit](std::uint64_t col) { return ((col >> ceil_bit) & 1ULL) != 0ULL; })) {
				s_.top_out = true; s_.dead_from_rise = true;
			}
			s_.map.push_row(full & ~(1ULL << s_.last_gcol));
		}
	}

	/// @brief 按确定性精确检查当前块（或未知块全 7 种）在虚拟上涨垃圾后的出生区重叠并更新终局标志
	void check_top_out() noexcept {
		const Piece check_p = (s_.cur_det || !s_.virtual_garbage) ? s_.cur : Piece::None;
		if (next_spawn_blocked(s_.map, check_p, s_.dy_spawn, s_.risen_garb)) s_.top_out = true;
	}

	SimState s_{}; Weights w_{}; SearchParams sp_{}; GameStats st_{};
	std::shared_ptr<const std::vector<Piece>> known_owner_{};
	mutable NNUEAcc nnue_acc_{}; mutable std::array<std::uint16_t, 20> nnue_rows_{}; mutable bool nnue_dirty_ = false;
};

}  // namespace pw

/// @brief 静态搜索预算、随机种子、退火调度与超参数上下文
export struct StaticSearchContext {
	std::size_t budget = 1600, rollout_max_depth = 0;
	std::uint64_t seed = 20250501ULL;
	pw::Schedule schedule{};
	pw::SearchParams params{};
};

/// @brief 第二部分：MCTS 通用搜索树基础设施与显式四阶段引擎（selection / expansion / simulation / backpropagation）
export namespace mcts {

inline constexpr std::uint32_t kInvalidNode = (std::numeric_limits<std::uint32_t>::max)();

/// @brief 满足 MCTS 搜索引擎交互协议的博弈环境 C++23 概念约束
template <typename E>
concept GameEnv = requires(const E& ce, E& e, typename E::Action a, pw::FastRNG& r) {
	typename E::Action;
	requires std::equality_comparable<typename E::Action>;
	{ E::kIsZeroSum } -> std::convertible_to<bool>;
	{ ce.is_terminal() } -> std::same_as<bool>;
	{ ce.current_player() } -> std::same_as<int>;
	{ ce.legal_actions() } -> std::same_as<std::vector<typename E::Action>>;
	{ e.step(a) } -> std::same_as<void>;
	{ ce.evaluate_p0() } -> std::convertible_to<double>;
	{ ce.rollout_action(r) } -> std::same_as<typename E::Action>;
};

/// @brief 32-bit 位压缩动作编码（4B 替代 40B Action，显著降低缓存与节点体积）
struct CompactAction {
	std::uint32_t bits = 0U;

	/// @brief 编码用于等价判定的核心落点位键（块型/坐标/朝向/Hold）
	static constexpr std::uint32_t key_bits(const pw::TetrisEnv::Action& a) noexcept {
		return std::uint32_t(pack_bf(BF<0, 4>{ std::uint64_t(int(a.land.type) + 2) }, BF<4, 4>{ std::uint64_t(a.land.x + 4) },
			BF<8, 6>{ std::uint64_t(a.land.y + 4) }, BF<14, 2>{ std::uint64_t(a.land.rs) }, BF<24, 1>{ a.use_hold }));
	}

	/// @brief 将完整 TetrisEnv::Action 压缩打包为 32 位位域
	static constexpr CompactAction pack(const pw::TetrisEnv::Action& a) noexcept {
		return { key_bits(a) | std::uint32_t(pack_bf(BF<16, 6>{ std::uint64_t(std::clamp(a.land.step, 0, 63)) },
			BF<22, 2>{ std::uint64_t(int(a.land.typeTSpin) + 1) }, BF<25, 1>{ a.land.mini },
			BF<26, 1>{ a.land.spin }, BF<27, 1>{ a.land.lastRotate }, BF<28, 1>{ a.land.kick4 })) };
	}

	/// @brief 将 32 位位域解包还原为完整 TetrisEnv::Action
	[[nodiscard]] constexpr pw::TetrisEnv::Action unpack() const noexcept {
		pw::TetrisEnv::Action a{};
		a.land.type = Piece(int(BF<0, 4>::dec(bits)) - 2); a.land.x = int(BF<4, 4>::dec(bits)) - 4;
		a.land.y = int(BF<8, 6>::dec(bits)) - 4; a.land.rs = int(BF<14, 2>::dec(bits));
		a.land.step = int(BF<16, 6>::dec(bits)); a.land.typeTSpin = TSpinType(int(BF<22, 2>::dec(bits)) - 1);
		a.use_hold = BF<24, 1>::dec(bits) != 0; a.land.mini = BF<25, 1>::dec(bits) != 0;
		a.land.spin = BF<26, 1>::dec(bits) != 0; a.land.lastRotate = BF<27, 1>::dec(bits) != 0; a.land.kick4 = BF<28, 1>::dec(bits) != 0;
		return a;
	}

	/// @brief 判断压缩动作是否与给定动作具有相同的核心落点位键
	[[nodiscard]] constexpr bool matches(const pw::TetrisEnv::Action& a) const noexcept { return (bits & 0x0100FFFFU) == key_bits(a); }
};

/// @brief 冷热分离的节点前 32 优先动作热缓存槽
struct NodeCache {
	static constexpr int kMaxCached = 32;
	std::uint64_t cached_key = 0;
	std::array<CompactAction, kMaxCached> acts{};
	std::array<float, kMaxCached> priors{}, pol_bonus{};
	std::array<std::uint32_t, kMaxCached> meta{}, cids{};
	void reset() noexcept { cached_key = 0; pol_bonus.fill(0.0f); } ///< @brief 清空热缓存键与策略偏置
};

/// @brief 120B 紧凑 MCTS 搜索树节点（热数据连续排布，冷缓存按 cache_id 间接索引）
struct TreeNode {
	pw::Belief<true> belief{};
	double best_v = -1e30, edge_acc = 0.0;
	std::uint64_t post_key = 0;
	CompactAction action{};
	std::uint32_t parent = kInvalidNode, first_child = kInvalidNode, next_sibling = kInvalidNode, pv_child = kInvalidNode, cache_id = kInvalidNode, n = 0;
	float root_pol_bonus = 0.0f;
	std::uint8_t depth = 0, cached_count = 0, next_untried = 0, step_clear = 0, step_canceled = 0, step_attack = 0;
	bool has_best = false, solved = false, terminal = false, dead = false, safe_vs_up = true, has_more_actions = false;

	/// @brief 复位除 belief 外的全部节点元数据（由调用方紧接初始化 belief，省去 48B 冗余写入）
	void reset() noexcept {
		best_v = -1e30; edge_acc = 0.0; post_key = 0; action = {};
		parent = first_child = next_sibling = pv_child = cache_id = kInvalidNode; n = 0; root_pol_bonus = 0.0f;
		depth = cached_count = next_untried = step_clear = step_canceled = step_attack = 0;
		has_best = solved = terminal = dead = has_more_actions = false; safe_vs_up = true;
	}

	/// @brief 将节点标记为必死终局并清除最佳路径值
	void mark_dead() noexcept { dead = terminal = solved = true; has_best = false; best_v = -1e30; }
};

/// @brief 零分配惰性链式游标视图（基于节点成员指针惰性遍历兄弟链）
template <auto NextMember>
struct NodeChainView : rg::view_interface<NodeChainView<NextMember>> {
	const TreeNode* base = nullptr;
	std::uint32_t head = kInvalidNode;
	constexpr NodeChainView() noexcept = default;                                                   ///< @brief 默认空视图构造
	constexpr NodeChainView(const TreeNode* b, std::uint32_t h) noexcept : base(b), head(h) {}      ///< @brief 以节点池基址与头索引构造视图

	struct Iter {
		using difference_type = std::ptrdiff_t;
		using value_type = std::uint32_t;
		const TreeNode* base = nullptr;
		std::uint32_t cur = kInvalidNode;
		value_type operator*() const noexcept { return cur; }                                       ///< @brief 解引用返回当前节点索引
		Iter& operator++() noexcept { cur = base[cur].*NextMember; return *this; }                  ///< @brief 前置推进至链上下一节点
		void operator++(int) noexcept { ++*this; }                                                  ///< @brief 后置推进适配器
		bool operator==(std::default_sentinel_t) const noexcept { return cur == kInvalidNode; }     ///< @brief 判定是否到达哨兵尾
	};

	Iter begin() const noexcept { return { base, head }; }                                          ///< @brief 返回链表起始游标
	std::default_sentinel_t end() const noexcept { return {}; }                                     ///< @brief 返回链表结束哨兵
};

/// @brief 构造遍历节点 u 全部直系子节点的零分配惰性视图
inline auto children_of(const std::vector<TreeNode>& a, std::uint32_t u) noexcept { return NodeChainView<&TreeNode::next_sibling>{ a.data(), a[u].first_child }; }

/// @brief 双缓冲对象池模板（支持跨步子树继承时零堆碎片 ping-pong 切换）
template <class T, std::size_t Grow>
struct DoublePool {
	std::array<std::vector<T>, 2> buf;
	std::size_t used = 0;

	/// @brief 返回当前活跃缓冲槽的可变或只读引用（C++23 deducing this）
	auto& cur(this auto&& self, int act) noexcept { return self.buf[act]; }

	/// @brief 从活跃缓冲槽分配并复位一个新对象，返回其索引
	std::uint32_t alloc(int act) noexcept {
		auto& v = buf[act];
		if (used >= v.size()) v.resize((std::max)(v.size() * 2 + Grow, used + Grow));
		const auto id = std::uint32_t(used++); v[id].reset(); return id;
	}
};

/// @brief MCTS 搜索引擎基类（CRTP 零虚表开销，显式拆分 selection / expansion / simulation / backpropagation 四大核心阶段）
template <typename Policy, GameEnv Env = pw::TetrisEnv>
class MCTSEngine {
public:
	using Action = typename Env::Action;
	static constexpr std::size_t kTreeNodeBytes = sizeof(TreeNode);

	/// @brief 根节点单个候选动作的聚合搜索统计
	struct ActionStats {
		Action action; std::size_t visits = 0;
		pw::CredibleInterval ci{}; pw::Belief<true> belief{}; bool all_dead = false;
		typename Env::MoveDefenseInfo defense{}; double best_v = -1e30;
		bool has_best = false, is_prev_pv = false; float root_pol_bonus = 0.0f;
	};

	/// @brief 单次 MCTS 搜索返回的完整结果与诊断统计
	struct Result {
		bool found = false; Action best{}; std::vector<ActionStats> roots;
		std::size_t sims = 0, expanded = 0, max_depth = 0, root_expanded = 0, inherited_nodes = 0, inherited_visits = 0, pruned_dead = 0;
		double root_board = 0.0, root_prior_rate = 0.0;
	};

	/// @brief 清空全部工作线程的动态搜索树与跨步继承状态
	void reset() noexcept { for (auto& w : workers_) w.dyn.clear(); }

protected:
	/// @brief 选择阶段向扩展阶段传递的轻量扩展意图（寄存器值传递，零堆开销）
	struct SelectionPlan {
		enum class Kind : std::uint8_t { Leaf, ExpandSlot, ExpandOverflowClosed, ExpandOpenLoop, ExpandOverflowOpen };
		std::uint32_t node = kInvalidNode;
		Kind kind = Kind::Leaf;
		int slot = -1;
		double anchor_mu = 0.0, prior = 0.0;
		Action action{};
		std::uint32_t meta = 0xFFFFFFFFU;
	};

	/// @brief 模拟阶段向回溯阶段传递的评估结果
	struct SimOutcome { double reward = 0.0; bool det_leaf = false; };

	/// @brief 单工作线程动态搜索树容器（支持同局复算与跨步匹配子树继承）
	struct DynamicTree {
		DoublePool<TreeNode, 64> nodes;
		DoublePool<NodeCache, 32> caches;
		std::vector<std::uint32_t> remap, bfs;
		int active = 0; bool has_tree = false; double prev_prior = 0.0, prev_board = 0.0;

		auto& arena(this auto&& self) noexcept { return self.nodes.cur(self.active); }                                  ///< @brief 返回当前活跃节点池引用
		auto& cache(this auto&& self, std::uint32_t id) noexcept { return self.caches.cur(self.active)[id]; }           ///< @brief 按索引访问活跃动作热缓存
		void clear() noexcept { nodes.used = caches.used = 0; has_tree = false; prev_prior = prev_board = 0.0; }        ///< @brief 重置搜索树与跨步基线状态
		std::uint32_t alloc() noexcept { return nodes.alloc(active); }                                                  ///< @brief 分配一个新树节点
		std::uint32_t alloc_cache() noexcept { return caches.alloc(active); }                                           ///< @brief 分配一个新动作热缓存槽

		/// @brief 准备新搜索根节点：命中当前根则平移基线、命中子根则 BFS 搬运继承子树、否则重建空树
		std::tuple<std::size_t, std::size_t, std::size_t> prepare_root(
			const Env& root_env, std::size_t extra_bgt, double new_board, double new_prior, std::size_t n_cap_in = 8) {
			const std::uint64_t tkey = root_env.inherit_key();
			const std::size_t init_ex = (std::min)(extra_bgt + 2, std::size_t{ 4096 });
			const bool tier_chg = std::abs(new_prior - prev_prior) > 1e-6;

			if (has_tree && nodes.used > 0) {
				auto& src = arena();
				if (src[0].post_key == tkey) {
					if (src.size() < nodes.used + init_ex) src.resize(nodes.used + init_ex);
					const double sh = -(new_board - prev_board); std::size_t md = 0;
					for (auto& nd : vw::counted(src.data(), nodes.used)) {
						if (tier_chg) { nd.belief.damp_obs(2.0); nd.has_best = false; nd.best_v = -1e30; }
						else if (std::abs(sh) > 1e-9) { nd.belief.shift_mean(sh); if (nd.has_best) nd.best_v += sh; }
						md = (std::max)(md, std::size_t(nd.depth));
					}
					src[0].terminal = root_env.is_terminal(); prev_prior = new_prior; prev_board = new_board;
					return { nodes.used, src[0].n, md };
				}
				auto root_ch = children_of(src, 0);
				const auto it = rg::find_if(root_ch, [&](std::uint32_t c) { return src[c].post_key == tkey; });
				if (it != std::default_sentinel) {
					const std::uint32_t match = *it;
					const std::size_t max_keep = (std::min)(std::size_t{ 8192 }, (std::max)(extra_bgt * 2, std::size_t{ 2048 }));
					remap.assign(nodes.used, kInvalidNode); bfs.clear(); bfs.push_back(match); remap[match] = 0;
					for (std::size_t qi = 0; qi < bfs.size() && bfs.size() < max_keep; ++qi)
						for (std::uint32_t c : children_of(src, bfs[qi]))
							if (bfs.size() < max_keep) { remap[c] = std::uint32_t(bfs.size()); bfs.push_back(c); }

					const std::size_t kept = bfs.size(), inh_v = src[match].n;
					const std::uint8_t base_d = src[match].depth;
					const double delta = -src[match].edge_acc - (new_board - prev_board) + prev_prior;
					const std::uint32_t n_cap = std::uint32_t((std::max)(std::size_t{ 2 }, n_cap_in));
					auto& dst = nodes.cur(active ^ 1); if (dst.size() < kept + init_ex) dst.resize(kept + init_ex);
					const auto& scp = caches.cur(active); auto& dcp = caches.cur(active ^ 1);
					std::size_t d_cu = 0, md = 0;
					auto map_id = [&](std::uint32_t x) noexcept { return (x != kInvalidNode && x < nodes.used) ? remap[x] : kInvalidNode; };

					for (std::size_t ni = 0; ni < kept; ++ni) {
						const std::uint32_t oi = bfs[ni]; TreeNode& o = dst[ni]; o = src[oi];
						o.depth = ni ? std::uint8_t(o.depth - base_d) : 0; o.parent = ni ? remap[src[oi].parent] : kInvalidNode;
						o.first_child = o.next_sibling = kInvalidNode; o.solved = o.dead;
						o.has_best = (!tier_chg && !o.dead && src[oi].has_best);
						o.best_v = o.has_best ? (src[oi].best_v + delta) : -1e30;
						o.pv_child = map_id(src[oi].pv_child);
						o.n = (std::min)(o.n, o.has_best ? n_cap : std::uint32_t{ 2 });
						o.next_untried = 0;
						if (tier_chg) o.belief.damp_obs(2.0); else { o.belief.damp_obs(double(o.n)); if (std::abs(delta) > 1e-9) o.belief.shift_mean(delta); }
						if (ni == 0) { o.cache_id = kInvalidNode; o.cached_count = 0; o.has_more_actions = false; }
						else if (src[oi].cache_id != kInvalidNode) {
							if (d_cu >= dcp.size()) dcp.resize((std::max)(dcp.size() * 2 + 32, d_cu + 32));
							const auto ncid = std::uint32_t(d_cu++); dcp[ncid] = scp[src[oi].cache_id];
							for (auto& c : vw::counted(dcp[ncid].cids.data(), o.cached_count)) c = map_id(c);
							o.cache_id = ncid;
						}
						md = (std::max)(md, std::size_t(o.depth));
					}
					for (std::size_t ni = 1; ni < kept; ++ni) { const auto p = dst[ni].parent; dst[ni].next_sibling = dst[p].first_child; dst[p].first_child = std::uint32_t(ni); }
					dst[0].action = {}; dst[0].edge_acc = 0.0; dst[0].root_pol_bonus = 0.0f; dst[0].terminal = root_env.is_terminal();
					active ^= 1; nodes.used = kept; caches.used = d_cu; has_tree = true; prev_prior = new_prior; prev_board = new_board;
					return { kept, inh_v, md };
				}
			}
			if (arena().size() < init_ex) arena().resize(init_ex);
			nodes.used = caches.used = 0;
			const auto rid = alloc(); auto& r = arena()[rid];
			r.belief.init_root(); r.terminal = root_env.is_terminal(); r.post_key = tkey;
			has_tree = true; prev_prior = new_prior; prev_board = new_board;
			return { 0, 0, 0 };
		}
	};

	/// @brief 独立线程 MCTS 工作器（严格按 selection -> expansion -> simulation -> backpropagation 四阶段执行）
	struct Worker {
		StaticSearchContext static_ctx{}; pw::FastRNG rng{ 42 }; DynamicTree dyn{};
		std::size_t max_depth = 0, root_expanded = 0, new_sims = 0, inherited_nodes = 0, inherited_visits = 0, pruned_dead = 0;
		double last_root_board = 0.0, last_root_prior_rate = 0.0;
		std::vector<ActionStats> stats;

		/// @brief 为节点 uid 生成并填充前 32 优先合法动作热缓存，并在需要时重连已继承子节点
		int populate_cache(std::uint32_t uid, const Env& env, std::uint64_t key, bool relink) noexcept {
			auto& a = dyn.arena(); const std::uint8_t d = a[uid].depth;
			Action acts[NodeCache::kMaxCached]{}; double sc[NodeCache::kMaxCached]{};
			std::uint32_t meta[NodeCache::kMaxCached]{}; float pol[NodeCache::kMaxCached]{}; bool more = false;
			const int n = env.fill_legal_actions_buf(acts, sc, NodeCache::kMaxCached, meta, false, d, d <= 1 ? pol : nullptr, &more);
			if (n == 0) return 0;
			if (a[uid].cache_id == kInvalidNode) a[uid].cache_id = dyn.alloc_cache();
			auto& nc = dyn.cache(a[uid].cache_id); nc.cached_key = key;
			a[uid].cached_count = std::uint8_t(n); a[uid].next_untried = 0; a[uid].has_more_actions = more;
			for (int i = 0; i < n; ++i) {
				nc.acts[i] = CompactAction::pack(acts[i]); nc.meta[i] = meta[i]; nc.cids[i] = kInvalidNode;
				nc.priors[i] = float(std::clamp((sc[i] - sc[0]) * 0.25, -4.0, 0.0)); nc.pol_bonus[i] = (d <= 1) ? pol[i] : 0.0f;
			}
			if (relink)
				for (std::uint32_t ch : children_of(a, uid)) {
					const auto ea = a[ch].action.unpack();
					for (int i = 0; i < n; ++i)
						if (nc.cids[i] == kInvalidNode && nc.acts[i].matches(ea)) { nc.cids[i] = ch; if (d == 0) a[ch].root_pol_bonus = nc.pol_bonus[i]; break; }
				}
			return n;
		}

		/// @brief 判断节点 uid 是否仍存在未展开的热缓存动作或未关闭的存活子节点
		bool has_open(std::uint32_t uid, bool chk_solved) const noexcept {
			const auto& a = dyn.arena(); const auto& u = a[uid];
			if (u.cache_id != kInvalidNode && dyn.cache(u.cache_id).cached_key != 0ULL
				&& rg::any_of(vw::counted(dyn.cache(u.cache_id).cids.data(), u.cached_count), [](std::uint32_t c) { return c == kInvalidNode; })) return true;
			return rg::any_of(children_of(a, uid), [&](std::uint32_t c) { return !a[c].dead && (!chk_solved || !a[c].solved); });
		}

		/// @brief 自底向上传播必死标记：若父节点已无可用/待展开存活分支则同步剪枝
		void propagate_dead(std::uint32_t uid) noexcept {
			for (auto& a = dyn.arena(); uid != kInvalidNode; uid = a[uid].parent) {
				auto& u = a[uid]; if (u.dead) break;
				const bool cached = (u.cache_id != kInvalidNode && dyn.cache(u.cache_id).cached_key != 0ULL);
				if (cached ? (u.has_more_actions || has_open(uid, false)) : (u.first_child != kInvalidNode)) break;
				u.mark_dead(); ++pruned_dead;
			}
		}

		/// @brief 自底向上传播当前视界已完备求解标记（遵守 RULE-15，溢出未清前不提前封口）
		void propagate_solved(std::uint32_t uid, bool ex_ovf) noexcept {
			for (auto& a = dyn.arena(); uid != kInvalidNode; uid = a[uid].parent) {
				auto& u = a[uid];
				if (u.solved || u.dead || u.cache_id == kInvalidNode || dyn.cache(u.cache_id).cached_key == 0ULL
					|| (ex_ovf && u.has_more_actions) || has_open(uid, true)) break;
				u.solved = true;
			}
		}

		/// @brief 挂载单个新子节点并通过 PW-HBTS 策略初始化其层级贝叶斯先验
		std::uint32_t attach_child(std::uint32_t pid, Env& env, Action act, double amu, double p,
			int slot = -1, double prior = 0.0, std::uint32_t pm = 0xFFFFFFFFU) noexcept {
			const auto [safe_up, sc, scan, satk] = (pm != 0xFFFFFFFFU)
				? std::tuple{ (pm & 1U) != 0U, std::uint8_t(pm >> 8), std::uint8_t(pm >> 16), std::uint8_t(pm >> 24) }
				: [&] { const auto d = env.inspect_action(act); return std::tuple{ d.safe_vs_up, std::uint8_t((std::min)(255, d.clear)), std::uint8_t((std::min)(255, d.canceled)), std::uint8_t((std::min)(255, d.attack)) }; }();
			env.step(act);
			const auto cid = dyn.alloc(); auto& a = dyn.arena(); auto& ch = a[cid];
			ch.action = CompactAction::pack(act); ch.parent = pid; ch.depth = std::uint8_t(a[pid].depth + 1);
			ch.terminal = ch.dead = env.is_terminal(); ch.safe_vs_up = !ch.dead && safe_up;
			ch.step_clear = sc; ch.step_canceled = scan; ch.step_attack = satk;
			ch.post_key = (ch.depth <= 4) ? env.inherit_key() : 0ULL; ch.edge_acc = env.last_step_acc();
			const auto pcid = a[pid].cache_id;
			ch.root_pol_bonus = (a[pid].depth <= 1 && slot >= 0 && pcid != kInvalidNode) ? dyn.cache(pcid).pol_bonus[slot] : 0.0f;
			Policy::pw_init_child_belief(ch.belief, a[pid].belief, a[pid].n, amu, prior, static_ctx.schedule, p);
			ch.next_sibling = a[pid].first_child; a[pid].first_child = cid;
			if (slot >= 0 && pcid != kInvalidNode) dyn.cache(pcid).cids[slot] = cid;
			if (ch.dead) { ++pruned_dead; propagate_dead(pid); }
			return cid;
		}

		/// @brief 挂载子节点后沿确定性最优主干直潜至视界深度 hd（depth>=4 惰性零缓存直潜以消除未分支节点开销）
		std::uint32_t attach_and_plunge(std::uint32_t pid, Env& env, Action act, double amu, double p,
			std::size_t hd, bool plunge, int slot = -1, double prior = 0.0, std::uint32_t pm = 0xFFFFFFFFU) noexcept {
			auto cid = attach_child(pid, env, act, amu, p, slot, prior, pm);
			const std::size_t plunge_hd = (std::min)(hd, std::size_t{ 8 });
			while (plunge && !dyn.arena()[cid].dead && !dyn.arena()[cid].terminal && !dyn.arena()[cid].solved
				&& std::size_t(dyn.arena()[cid].depth) < plunge_hd && !env.is_terminal() && !env.saw_stochastic()) {
				const auto& u = dyn.arena()[cid];
				if (u.depth >= 4 && u.cache_id == kInvalidNode) {
					Action na{}; std::uint32_t nm = 0xFFFFFFFFU;
					if (!env.pick_plunge_action(na, nm)) {
						dyn.arena()[cid].mark_dead(); ++pruned_dead; propagate_dead(dyn.arena()[cid].parent); return cid;
					}
					const double namu = u.belief.mean();
					cid = attach_child(cid, env, na, namu, p, -1, 0.0, nm);
					continue;
				}
				const auto key = env.cache_key();
				if (dyn.arena()[cid].cache_id == kInvalidNode && populate_cache(cid, env, key, false) == 0) {
					dyn.arena()[cid].mark_dead(); ++pruned_dead; propagate_dead(dyn.arena()[cid].parent); return cid;
				}
				const auto& u2 = dyn.arena()[cid];
				if (u2.cache_id == kInvalidNode || u2.cached_count == 0 || dyn.cache(u2.cache_id).cached_key != key) break;
				const auto& nc = dyn.cache(u2.cache_id);
				const auto na = nc.acts[0].unpack(); const double np = nc.priors[0], namu = u2.belief.mean(); const auto nm = nc.meta[0];
				dyn.arena()[cid].next_untried = 1;
				cid = attach_child(cid, env, na, namu, p, 0, np, nm);
			}
			return cid;
		}

		/// @brief 惰性展开超出前 32 热缓存的溢出合法动作（保障 RULE-15 无限时间零遗漏）
		std::uint32_t expand_overflow(std::uint32_t uid, Env& env, double amu, double p, std::size_t hd, bool plunge, bool prefer_alive) noexcept {
			Action raw[160]; const int rn = env.enumerate_raw_actions(raw, 160);
			int alive_i = -1, any_i = -1;
			for (int i = 0; i < rn; ++i) {
				if (rg::any_of(children_of(dyn.arena(), uid), [&](std::uint32_t c) { return dyn.arena()[c].action.matches(raw[i]); })) continue;
				if (!prefer_alive) return attach_and_plunge(uid, env, raw[i], amu, p, hd, plunge, -1, -2.0, 0xFFFFFFFFU);
				if (any_i < 0) any_i = i;
				if (!env.inspect_action(raw[i]).lethal_now) { alive_i = i; break; }
			}
			const int pick = alive_i >= 0 ? alive_i : any_i;
			if (pick < 0) { if (prefer_alive) dyn.arena()[uid].has_more_actions = false; return kInvalidNode; }
			return attach_and_plunge(uid, env, raw[pick], amu, p, hd, plunge, -1, -2.0, 0xFFFFFFFFU);
		}

		/// @brief MCTS 四大阶段之一 [1/4 选择 Selection]：自根下降选择待扩展节点或叶节点（融合 PW-HBTS 渐进加宽、C10 ε 底线与汤普森采样）
		SelectionPlan selection(std::uint32_t rid, Env& env, double p, double tau, std::size_t hd, bool ex_ovf = false) noexcept {
			auto& a = dyn.arena(); std::uint32_t cur = rid;
			while (!a[cur].terminal && !a[cur].dead && !a[cur].solved) {
				if (std::size_t(a[cur].depth) >= hd) return { cur, SelectionPlan::Kind::Leaf };
				if (env.is_terminal()) { a[cur].mark_dead(); ++pruned_dead; propagate_dead(a[cur].parent); return { cur, SelectionPlan::Kind::Leaf }; }
				const auto key = env.cache_key();
				if (a[cur].cache_id == kInvalidNode && populate_cache(cur, env, key, true) == 0) {
					a[cur].mark_dead(); ++pruned_dead; propagate_dead(a[cur].parent); return { cur, SelectionPlan::Kind::Leaf };
				}
				TreeNode& u = a[cur];
				const int up = env.pending_garbage();
				const bool under_up = (up > 0), up_threat = under_up && (env.max_height() + up >= env.spawn_y() - 1);
				const double amu = Policy::pw_anchor_mean(u.belief, u.has_best, u.best_v);
				auto filter_safe = [&](std::uint32_t* cids, int& nc, bool any_s) noexcept {
					if (under_up && any_s) if (const int sn = int(rg::remove_if(cids, cids + nc, [&](std::uint32_t c) { return !a[c].safe_vs_up; }).begin() - cids); sn > 0) nc = sn;
				};

				if (u.cache_id != kInvalidNode && dyn.cache(u.cache_id).cached_key == key) {
					const auto& unc = dyn.cache(u.cache_id); const TreeNode* ap = a.data();
					std::uint32_t cids[160]; int nc = 0, alive = 0, exp_n = 0; bool any_s = false; std::size_t lv = 0;
					for (std::uint32_t c = u.first_child; c != kInvalidNode; c = ap[c].next_sibling) {
						++exp_n; lv += ap[c].n;
						if (!ap[c].dead) { ++alive; if (!ap[c].solved && nc < 160) { cids[nc++] = c; any_s |= ap[c].safe_vs_up; } }
					}
					while (u.next_untried < u.cached_count && unc.cids[u.next_untried] != kInvalidNode) ++u.next_untried;
					const bool has_c = (u.next_untried < u.cached_count), has_u = has_c || u.has_more_actions;
					const std::size_t epw = Policy::pw_effective_limit(static_ctx.schedule, lv, u.depth, env.max_height(), env.critical_height());
					if (nc == 0) {
						if (has_c) return { cur, SelectionPlan::Kind::ExpandSlot, int(u.next_untried++), amu };
						if (u.has_more_actions && (alive == 0 || ex_ovf || std::size_t(exp_n) < epw))
							return { cur, SelectionPlan::Kind::ExpandOverflowClosed, -1, amu };
						if (alive == 0) { a[cur].mark_dead(); ++pruned_dead; propagate_dead(a[cur].parent); }
						else { a[cur].solved = true; propagate_solved(a[cur].parent, ex_ovf); }
						return { cur, SelectionPlan::Kind::Leaf };
					}
					filter_safe(cids, nc, any_s);
					if (has_u && std::size_t(exp_n) < epw) {
						if (has_c) return { cur, SelectionPlan::Kind::ExpandSlot, int(u.next_untried++), amu };
						return { cur, SelectionPlan::Kind::ExpandOverflowClosed, -1, amu };
					}
					if (u.depth <= 2 && p < 0.35 && u.pv_child != kInvalidNode)
						if (const auto& pv = ap[u.pv_child]; !pv.dead && !pv.solved && !pv.has_best && (!under_up || !any_s || pv.safe_vs_up))
							{ env.step(pv.action.unpack()); cur = u.pv_child; continue; }
					if (u.depth <= 2 && p < 0.72 && (u.depth == 0 || (u.depth == 1 && lv >= 12) || (u.depth == 2 && lv >= 8))) {
						const auto& sp = static_ctx.params;
						std::size_t min_top = 2; int chk_lim = 3;
						if (u.depth == 0) { min_top = (std::min)(std::size_t((std::max)(2, sp.d0_min_top_cap)), lv / 10 + 5); chk_lim = sp.d0_check_lim; }
						else if (u.depth == 1) { min_top = (std::min)(std::size_t((std::max)(2, sp.d1_min_top_cap)), lv / 8 + 2); chk_lim = sp.d1_check_lim; }
						else { min_top = (std::min)(std::size_t((std::max)(1, sp.d2_min_top_cap)), lv / 6 + 2); chk_lim = sp.d2_check_lim; }
						std::uint32_t stv = kInvalidNode; std::size_t sn = min_top;
						for (auto c : vw::counted(unc.cids.data(), (std::min)((std::max)(1, chk_lim), int(u.cached_count))))
							if (c != kInvalidNode && !ap[c].dead && !ap[c].solved && (!under_up || !any_s || ap[c].safe_vs_up) && ap[c].n < sn) { stv = c; sn = ap[c].n; }
						if (stv != kInvalidNode) { env.step(ap[stv].action.unpack()); cur = stv; continue; }
					}
					const auto pick = Policy::pw_hit_anytime_eps(rng, static_ctx.schedule, lv)
						? cids[rng() % unsigned(nc)]
						: Policy::template pw_pick_thompson_child<true>(ap, cids, nc, lv, amu, p, tau, up_threat, static_ctx.schedule, static_ctx.params, rng);
					env.step(ap[pick].action.unpack()); cur = pick; continue;
				}

				Action legal[32]; std::uint32_t lmeta[32]{}; bool ol_more = false;
				const int nl = env.fill_legal_actions_buf(legal, nullptr, 32, lmeta, false, u.depth, nullptr, &ol_more);
				if (nl == 0) return { cur, SelectionPlan::Kind::Leaf };
				std::uint32_t cids[160]; int nc = 0, exp_ol = 0, first_u = -1; bool any_s = false; std::size_t lv = 0; std::uint32_t seen = 0;
				const TreeNode* ap = a.data();
				for (std::uint32_t c = u.first_child; c != kInvalidNode; c = ap[c].next_sibling) {
					int hit = -1;
					for (int k = 0; k < nl; ++k) if (!(seen & (1U << k)) && ap[c].action.matches(legal[k])) { seen |= (1U << k); hit = k; break; }
					if (hit < 0) continue;
					++exp_ol; lv += ap[c].n;
					if (!ap[c].dead && !ap[c].solved && nc < 160) { cids[nc++] = c; any_s |= ap[c].safe_vs_up; }
				}
				for (int k = 0; k < nl; ++k) if (!(seen & (1U << k))) { first_u = k; break; }
				if (nc == 0) {
					if (first_u >= 0) return { cur, SelectionPlan::Kind::ExpandOpenLoop, -1, amu, 0.0, legal[first_u], lmeta[first_u] };
					if (ol_more) return { cur, SelectionPlan::Kind::ExpandOverflowOpen, -1, amu };
					return { cur, SelectionPlan::Kind::Leaf };
				}
				filter_safe(cids, nc, any_s);
				const std::size_t epw = Policy::pw_effective_limit(static_ctx.schedule, lv, u.depth, env.max_height(), env.critical_height());
				if ((first_u >= 0 || ol_more) && std::size_t(exp_ol) < epw) {
					if (first_u >= 0) return { cur, SelectionPlan::Kind::ExpandOpenLoop, -1, amu, 0.0, legal[first_u], lmeta[first_u] };
					return { cur, SelectionPlan::Kind::ExpandOverflowOpen, -1, amu };
				}
				const auto pick = Policy::pw_hit_anytime_eps(rng, static_ctx.schedule, lv)
					? cids[rng() % unsigned(nc)]
					: Policy::template pw_pick_thompson_child<false>(ap, cids, nc, lv, amu, p, tau, up_threat, static_ctx.schedule, static_ctx.params, rng);
				env.step(ap[pick].action.unpack()); cur = pick;
			}
			return { cur, SelectionPlan::Kind::Leaf };
		}

		/// @brief MCTS 四大阶段之二 [2/4 扩展 Expansion]：按选择阶段输出的意图展开热缓存槽、溢出动作或开环动作并执行确定性直潜
		std::uint32_t expansion(const SelectionPlan& plan, Env& env, double p, std::size_t hd, bool plunge, bool ex_ovf) noexcept {
			auto& a = dyn.arena();
			switch (plan.kind) {
			case SelectionPlan::Kind::Leaf:
				return plan.node;
			case SelectionPlan::Kind::ExpandSlot: {
				const auto& nc = dyn.cache(a[plan.node].cache_id);
				return attach_and_plunge(plan.node, env, nc.acts[plan.slot].unpack(), plan.anchor_mu, p, hd, plunge, plan.slot, nc.priors[plan.slot], nc.meta[plan.slot]);
			}
			case SelectionPlan::Kind::ExpandOverflowClosed: {
				const auto nid = expand_overflow(plan.node, env, plan.anchor_mu, p, hd, plunge, true);
				if (nid != kInvalidNode) return nid;
				const bool any_alive = rg::any_of(children_of(a, plan.node), [&](std::uint32_t c) { return !a[c].dead; });
				if (!any_alive) { a[plan.node].mark_dead(); ++pruned_dead; propagate_dead(a[plan.node].parent); }
				else { a[plan.node].solved = true; propagate_solved(a[plan.node].parent, ex_ovf); }
				return plan.node;
			}
			case SelectionPlan::Kind::ExpandOpenLoop:
				return attach_and_plunge(plan.node, env, plan.action, plan.anchor_mu, p, hd, plunge, -1, plan.prior, plan.meta);
			case SelectionPlan::Kind::ExpandOverflowOpen: {
				const auto nid = expand_overflow(plan.node, env, plan.anchor_mu, p, hd, plunge, false);
				return (nid != kInvalidNode) ? nid : plan.node;
			}
			}
			return plan.node;
		}

		/// @brief MCTS 四大阶段之三 [3/4 模拟 Simulation]：执行 Rollout、视界 1-ply 精确求解或双轨公平叶评估
		SimOutcome simulation(std::uint32_t lid, Env& env, std::size_t det_h, std::size_t cap_d,
			double rboard, double rprior, bool ex_ovf) noexcept {
			auto& a = dyn.arena();
			max_depth = (std::max)(max_depth, std::size_t(a[lid].depth));
			for (std::size_t s = 0; !env.is_terminal() && s < static_ctx.rollout_max_depth; ++s)
				env.step(env.rollout_action(rng));

			double r0 = 0.0; const bool det_leaf = !env.saw_stochastic();
			if (a[lid].dead) {
				r0 = -100.0 + (std::min)(10.0, 0.5 * double(a[lid].depth));
				a[lid].has_best = false; a[lid].best_v = -1e30;
			}
			else if (a[lid].solved && a[lid].has_best) r0 = a[lid].best_v;
			else if (det_leaf && env.cur_is_det() && !a[lid].solved && std::size_t(a[lid].depth) >= cap_d) {
				bool dn = false; r0 = env.best_1ply_horizon(rboard, rprior, &dn);
				max_depth = (std::max)(max_depth, (std::max)(std::size_t(a[lid].depth) + 1, det_h));
				if (dn) { a[lid].mark_dead(); ++pruned_dead; propagate_dead(a[lid].parent); }
				else { a[lid].best_v = r0; a[lid].has_best = a[lid].solved = true; propagate_solved(a[lid].parent, ex_ovf); }
			}
			else {
				r0 = env.evaluate_fair(rboard, rprior);
				if (det_leaf && (!a[lid].has_best || r0 > a[lid].best_v)) { a[lid].best_v = r0; a[lid].has_best = true; }
			}
			return { r0, det_leaf };
		}

		/// @brief MCTS 四大阶段之四 [4/4 回溯 Backpropagation]：更新叶与祖先节点的 Bellman 最优值、PV 指针与共轭贝叶斯后验
		void backpropagation(std::uint32_t lid, const SimOutcome& out) noexcept {
			TreeNode* ap = dyn.arena().data();
			ap[lid].belief.update(out.reward); ++ap[lid].n;
			for (std::uint32_t cid = ap[lid].parent; cid != kInvalidNode; cid = ap[cid].parent) {
				auto& u = ap[cid]; double bv = -1e30; std::uint32_t bid = kInvalidNode;
				for (std::uint32_t ch = u.first_child; ch != kInvalidNode; ch = ap[ch].next_sibling)
					if (!ap[ch].dead && ap[ch].has_best && ap[ch].best_v > bv) { bv = ap[ch].best_v; bid = ch; }
				u.pv_child = bid; u.has_best = (bid != kInvalidNode); u.best_v = u.has_best ? bv : -1e30;
				u.belief.update(Policy::pw_backup_target(out.det_leaf, u.has_best, u.best_v, out.reward));
				++u.n;
			}
		}

		/// @brief 执行单工作线程 MCTS 主循环（按预算与时间门限迭代驱动 选择 -> 扩展 -> 模拟 -> 回溯）
		void run_worker(const Env& root_env, std::size_t budget, std::chrono::steady_clock::time_point deadline) {
			Env base = root_env; base.reset_search_path(); base.enable_virtual_garbage();
			pw::detail::tls_horizon_tt.next_gen();
			const double rboard = base.terrain_score(), rprior = 0.0;
			last_root_board = rboard; last_root_prior_rate = rprior;
			const auto [in_n, in_v, in_md] = dyn.prepare_root(base, budget, rboard, rprior, std::size_t((std::max)(2, static_ctx.params.inherit_n_cap)));
			const auto inh_pv = dyn.nodes.used ? dyn.arena()[0].pv_child : kInvalidNode;
			inherited_nodes = in_n; inherited_visits = in_v; max_depth = in_md; root_expanded = new_sims = pruned_dead = 0;

			auto& a = dyn.arena(); const auto t0 = std::chrono::steady_clock::now();
			const auto tot_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - t0).count();
			const std::size_t det_h = base.max_det_depth();
			std::size_t cap_d = (det_h >= 2) ? (std::min)(det_h - 1, std::size_t{ 6 }) : std::size_t{ 1 };
			bool ex_ovf = false; double time_p = 0.0; Env sim = base;

			for (std::size_t t = 0; t < budget; ++t) {
				if (a[0].dead) break;
				if (a[0].solved) {
					const bool deepen = ex_ovf || rg::none_of(vw::counted(a.data(), dyn.nodes.used),
						[](const TreeNode& nd) { return !nd.dead && !nd.terminal && nd.has_more_actions; });
					if (deepen) { ++cap_d; ex_ovf = false; } else ex_ovf = true;
					for (auto& nd : vw::counted(a.data(), dyn.nodes.used))
						if (!nd.dead && !nd.terminal) { nd.solved = false; if (deepen) { nd.has_best = false; nd.best_v = -1e30; } }
				}
				if (t > 0 && (t & 31U) == 0U) {
					const auto now = std::chrono::steady_clock::now(); if (now >= deadline) break;
					if (tot_us > 500) time_p = double(std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count()) / double(tot_us);
				}
				const double p = std::clamp((std::max)(budget <= 1 ? 0.0 : double(t) / double(budget), time_p), 0.0, 1.0 - 1e-6);
				sim.copy_sim_from(base); sim.set_seed(rng());

				// MCTS 四大阶段显式串接：选择 -> 扩展 -> 模拟 -> 回溯
				const SelectionPlan plan = selection(0, sim, p, static_ctx.schedule.tau(p), cap_d, ex_ovf);
				const std::uint32_t lid  = expansion(plan, sim, p, cap_d, true, ex_ovf);
				const SimOutcome    out  = simulation(lid, sim, det_h, cap_d, rboard, rprior, ex_ovf);
				backpropagation(lid, out);
				++new_sims;
			}
			stats.clear();
			for (std::uint32_t c : children_of(a, 0)) {
				++root_expanded;
				stats.push_back({ a[c].action.unpack(), a[c].n, a[c].belief.ci95(), a[c].belief, a[c].dead, {}, a[c].best_v, a[c].has_best, (c == inh_pv), a[c].root_pol_bonus });
			}
			pw::detail::flush_tt_stats();
		}
	};

	/// @brief 多工作线程根并行调度、Welford-Chan 统计归并、保底逃生扫描与策略排序
	template <class ParallelFor>
	Result execute_search(const Env& root_env, const StaticSearchContext& static_ctx, ParallelFor&& parallel_for,
		std::size_t workers, std::chrono::steady_clock::time_point deadline) {
		const std::size_t budget = (std::max)(std::size_t{ 1 }, static_ctx.budget);
		const std::size_t nw = (workers > 1) ? (std::min)(workers, budget) : 1;
		while (workers_.size() < nw) workers_.emplace_back();
		for (std::size_t i = 0; i < nw; ++i) {
			workers_[i].static_ctx = static_ctx;
			workers_[i].rng.reseed(static_ctx.seed ^ (0x9E3779B97F4A7C15ULL * (i + 1)));
		}
		auto run_w = [&](std::size_t i) { workers_[i].run_worker(root_env, budget / nw + (i < budget % nw), deadline); };
		if (nw > 1) parallel_for(nw, run_w); else run_w(0);

		Result res{}; std::size_t sum_v = 0;
		for (const auto& wk : vw::counted(workers_.data(), nw)) {
			res.max_depth = (std::max)(res.max_depth, wk.max_depth); res.expanded += wk.dyn.nodes.used;
			res.root_expanded = (std::max)(res.root_expanded, wk.root_expanded);
			res.inherited_nodes += wk.inherited_nodes; res.inherited_visits += wk.inherited_visits;
			res.pruned_dead += wk.pruned_dead; res.sims += wk.new_sims;
			for (const auto& st : wk.stats) {
				sum_v += st.visits;
				if (auto it = rg::find_if(res.roots, [&](const ActionStats& x) { return x.action == st.action; }); it == res.roots.end()) res.roots.push_back(st);
				else {
					it->visits += st.visits; it->belief.merge_obs(st.belief); it->all_dead &= st.all_dead; it->is_prev_pv |= st.is_prev_pv;
					if (st.has_best && (!it->has_best || st.best_v > it->best_v)) { it->best_v = st.best_v; it->has_best = true; }
					if (std::abs(st.root_pol_bonus) > std::abs(it->root_pol_bonus)) it->root_pol_bonus = st.root_pol_bonus;
				}
			}
		}
		for (auto& st : res.roots) { st.ci = st.belief.ci95(); st.defense = root_env.inspect_action(st.action); }
		res.root_board = workers_[0].last_root_board; res.root_prior_rate = workers_[0].last_root_prior_rate;

		const int up_att = root_env.pending_garbage();
		if (!root_env.is_terminal() && rg::none_of(res.roots, [](const ActionStats& s) { return !s.all_dead && s.defense.safe_vs_up; })) {
			Action raw[160];
			for (const auto& act : vw::counted(raw, root_env.enumerate_raw_actions(raw, 160))) {
				const auto def = root_env.inspect_action(act);
				if ((!def.safe_vs_up && !(up_att > 0 && (def.canceled > 0 || def.clear > 0) && !def.lethal_now))
					|| rg::any_of(res.roots, [&](const ActionStats& x) { return x.action == act; })) continue;
				Env tmp = root_env; tmp.reset_search_path(); tmp.step(act);
				const double ev = tmp.evaluate_fair(res.root_board, res.root_prior_rate);
				ActionStats rs{ act, 1, {}, {}, tmp.is_terminal(), def, ev, !tmp.saw_stochastic() && !tmp.is_terminal(), false, 0.0f };
				rs.belief.init_child(ev, 1.0, 0.25); rs.ci = rs.belief.ci95(); res.roots.push_back(rs);
			}
		}
		if (!res.roots.empty()) {
			Policy::pw_rank_roots(res.roots, sum_v, up_att, static_ctx.params);
			res.found = true; res.best = res.roots.front().action;
		}
		return res;
	}

	std::vector<Worker> workers_;
};

}  // namespace mcts

/// @brief 纯 PW-HBTS-MCTS 搜索上下文（显式多继承融合 pw::PwHbtsPolicy 策略层与 mcts::MCTSEngine 四阶段引擎）
export class TreeContext : public pw::PwHbtsPolicy, public mcts::MCTSEngine<pw::PwHbtsPolicy, pw::TetrisEnv> {
public:
	using Policy = pw::PwHbtsPolicy;
	using Engine = mcts::MCTSEngine<pw::PwHbtsPolicy, pw::TetrisEnv>;
	using Config = StaticSearchContext;
	using Engine::ActionStats;
	using Engine::Result;
	using Engine::kTreeNodeBytes;
	using Engine::reset;

	/// @brief 以 PW-HBTS-MCTS 联合架构执行根并行搜索并返回最优落点与诊断统计
	template <class ParallelFor>
	Result search(const pw::TetrisEnv& root_env, const StaticSearchContext& static_ctx, ParallelFor&& parallel_for,
		std::size_t workers, std::chrono::steady_clock::time_point deadline) {
		return this->execute_search(root_env, static_ctx, std::forward<ParallelFor>(parallel_for), workers, deadline);
	}
};

/// @brief 对外异步搜索调度器（透传任意长度预览队列，严格保持聚合字段序与 common::Property 接口）
export class TetrisDelegator {
public:
	struct GameState {
		int dySpawn = 0, upAtt = 0;
		type_all_t<std::vector<Piece>> bag{}; type_all_t<TetrisNode> cur{}; type_all_t<TetrisMap> field{};
		bool canHold = true; Piece hold = Piece::None; bool b2b = false; std::size_t combo = 0; bool path_sd = false, can180 = true;
	};
	struct OutInfo {
		std::optional<TetrisNode> migrate, landpoint; std::string info; std::size_t nodeCounts = 0;
		std::vector<std::tuple<TetrisNode, bool>> candidates; int pathCost = 0;
	};
	struct Config {
		unsigned int thread_num = 1; std::size_t search_budget = 1600, rollout_depth = 0; unsigned int search_seed = 20250501u;
		double pw_coef = 2.0, n0_max = 4.0; const NNUEEngine* nnue = nullptr; bool leaf_only_nnue = false;
	};

	common::Property<unsigned int&> thread_num, search_seed;
	common::Property<std::size_t&> search_budget, rollout_depth;
	common::Property<double&> pw_coef, n0_max;
	common::Property<const NNUEEngine*&> nnue;

	/// @brief 按配置初始化线程池并绑定全部可热改属性
	explicit TetrisDelegator(const Config& c) : cfg_(c) {
		if (!cfg_.thread_num) cfg_.thread_num = 1u;
		pool_ = std::make_unique<async::thread_pool>(cfg_.thread_num);
		bind_properties();
	}

	TetrisDelegator() = delete;
	TetrisDelegator(const TetrisDelegator&) = delete;
	TetrisDelegator& operator=(const TetrisDelegator&) = delete;
	TetrisDelegator(TetrisDelegator&& p) noexcept { *this = std::move(p); }                                     ///< @brief 移动构造并重新绑定属性引用
	static TetrisDelegator launch(const Config& c = { .thread_num = 1u }) { return TetrisDelegator{ c }; }      ///< @brief 工厂入口：创建并启动调度器

	/// @brief 移动赋值：转移线程池与搜索树所有权并重新绑定属性
	TetrisDelegator& operator=(TetrisDelegator&& p) noexcept {
		if (this != &p) {
			cfg_ = p.cfg_; pool_ = std::move(p.pool_); searcher_ = std::move(p.searcher_);
			best_land_ = p.best_land_; best_hold_ = p.best_hold_; roots_ = std::move(p.roots_);
			info_ = std::move(p.info_); sims_ = p.sims_; exp_ = p.exp_; root_n_ = p.root_n_; depth_ = p.depth_;
			if (!pool_) pool_ = std::make_unique<async::thread_pool>((std::max)(1u, cfg_.thread_num));
			bind_properties();
		}
		return *this;
	}

	/// @brief 在指定时间预算内运行多线程 PW-HBTS-MCTS 搜索（完整透传 0..∞ 任意长度预览队列）
	void run(const GameState& st, int limit_ms, bool = false) {
		const auto& bag_vec = st.bag();
		pw::TetrisEnv env(st.field(), st.cur().type, st.hold, st.canHold, std::span<const Piece>(bag_vec),
			st.upAtt, st.b2b, int(st.combo), st.dySpawn, cfg_.search_seed, cfg_.nnue, false, cfg_.leaf_only_nnue, st.can180);
		TreeContext::Config sc{ cfg_.search_budget, cfg_.rollout_depth, cfg_.search_seed, {} };
		sc.schedule.pw_coef = cfg_.pw_coef; sc.schedule.n0_max = cfg_.n0_max;
		const auto t0 = std::chrono::steady_clock::now();
		auto res = searcher_.search(env, sc, [this](std::size_t n, auto&& fn) { parallel_for(n, fn); },
			cfg_.thread_num, t0 + std::chrono::milliseconds((std::max)(0, limit_ms)));
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
		best_land_.reset(); best_hold_ = false; roots_.clear();
		if (res.found) {
			best_land_ = res.best.land; best_hold_ = res.best.use_hold;
			roots_.reserve(res.roots.size()); for (const auto& s : res.roots) roots_.emplace_back(s.action.land, s.action.use_hold);
		}
		sims_ = res.sims; exp_ = res.expanded; root_n_ = res.root_expanded; depth_ = int(res.max_depth);
		info_ = std::format("hbts sims={} inh={}/{} expanded={} root={} depth={} t={}ms",
			res.sims, res.inherited_nodes, res.inherited_visits, res.expanded, res.root_expanded, res.max_depth, ms);
	}

	void reset_tree() noexcept { searcher_.reset(); }                                       ///< @brief 重置内部 PW-HBTS-MCTS 搜索树
	[[nodiscard]] std::size_t last_root_actions() const noexcept { return roots_.size(); }  ///< @brief 返回上次搜索根节点展开动作数
	[[nodiscard]] std::size_t last_sims() const noexcept { return sims_; }                  ///< @brief 返回上次搜索完成模拟次数
	[[nodiscard]] std::size_t last_expanded() const noexcept { return exp_; }               ///< @brief 返回上次搜索累计展开节点数

	/// @brief 基于上次搜索最优落点规划完整按键操作序列并填充诊断输出
	std::optional<std::vector<Oper>> suggest(const GameState& st, OutInfo& out) {
		out.candidates.clear(); out.nodeCounts = exp_; out.info = info_;
		if (!best_land_) { out.landpoint.reset(); return std::nullopt; }
		out.candidates.reserve(roots_.size()); for (const auto& [l, uh] : roots_) out.candidates.emplace_back(l, uh);
		const auto t0 = std::chrono::steady_clock::now();
		const Piece hold_p = (st.hold != Piece::None) ? st.hold : (!st.bag().empty() ? st.bag()[0] : best_land_->type);
		const TetrisNode start = best_hold_ ? TetrisNode::spawn(hold_p, &st.field(), st.dySpawn) : st.cur();
		out.migrate = start; out.landpoint = *best_land_;
		auto path = Search::make_path(start, *best_land_, st.field(), st.path_sd, st.can180);
		if (best_hold_) path.insert(path.begin(), Oper::Hold);
		out.pathCost = int(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
		return path.empty() ? std::nullopt : std::optional{ std::move(path) };
	}

private:
	Config cfg_; std::unique_ptr<async::thread_pool> pool_; TreeContext searcher_;
	std::optional<TetrisNode> best_land_; bool best_hold_ = false;
	std::vector<std::pair<TetrisNode, bool>> roots_; std::string info_;
	std::size_t sims_ = 0, exp_ = 0, root_n_ = 0; int depth_ = 0;

	/// @brief 将 common::Property 引用视图绑定到配置成员与自定义写入回调
	template <class T, class Fn>
	static void bind(common::Property<T&>& p, T& m, Fn&& set) { p = common::Property<T&>{ [&m]() -> T& { return m; }, std::forward<Fn>(set) }; }

	/// @brief 批量绑定全部公开配置属性及其合法性校验回调
	void bind_properties() {
		bind(thread_num, cfg_.thread_num, [this](const unsigned int& v) { cfg_.thread_num = v ? v : 1u; pool_ = std::make_unique<async::thread_pool>(cfg_.thread_num); });
		bind(search_budget, cfg_.search_budget, [this](const std::size_t& v) { cfg_.search_budget = v ? v : 1u; });
		bind(rollout_depth, cfg_.rollout_depth, [this](const std::size_t& v) { cfg_.rollout_depth = v; });
		bind(search_seed, cfg_.search_seed, [this](const unsigned int& v) { cfg_.search_seed = v; });
		bind(pw_coef, cfg_.pw_coef, [this](const double& v) { cfg_.pw_coef = v <= 0.0 ? 1.0 : v; });
		bind(n0_max, cfg_.n0_max, [this](const double& v) { cfg_.n0_max = v < 1.0 ? 1.0 : v; });
		bind(nnue, cfg_.nnue, [this](const NNUEEngine* const& v) { cfg_.nnue = v; });
	}

	/// @brief 将 [0, n) 任务均匀切分提交至内部线程池并行执行并同步等待完成
	template <class F>
	void parallel_for(std::size_t n, F&& body) {
		const std::size_t w = (std::min)(std::size_t(cfg_.thread_num), n);
		if (w <= 1 || !pool_) { for (std::size_t i = 0; i < n; ++i) body(i); return; }
		std::vector<std::future<void>> fs; fs.reserve(w);
		for (std::size_t i = 0; i < w; ++i) fs.push_back(pool_->enqueue([&body, b = n * i / w, e = n * (i + 1) / w]() { for (std::size_t k = b; k < e; ++k) body(k); }));
		for (auto& f : fs) f.get();
	}
};
