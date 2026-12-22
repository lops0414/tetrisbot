// ============================================================================
//  Tetris:Core —— 搜索 / 评估 / 树 / 调度器
//
//  规则：本文件是模块分区接口单元，文件名保持 .h。
//  只导入需要的模块：基础分区、容器、线程池、属性、控制台、断言。
// ============================================================================
export module Tetris:Core;

export import std;
import :Base;
import :NNUE;
import tool.containers;
import utils.concurrency;
import utils.property;
import utils.console;
import utils.aver;

export struct Search {
#ifdef CLASSIC
	template<class Container = trivail_vector<TetrisNode>>
	static Container search(const TetrisNode& first, const TetrisMap& map) {
		auto softDrop_disable = true, fixed = false, fastMode = true;
		Container result{};
		auto trans = 1 << 2 * (first.type != Piece::O);
		result.reserve(trans * map.width);
		auto node = first;
		for (auto i = 1; i++ < 4;) {
			const auto& points = node.data(node.rs).points;
			auto [p0, p1] = std::minmax_element(points.begin(), points.end(), [](auto& p0, auto& p1) {return p0.x < p1.x; });
			if (node.check(map, node.x, node.y, node.rs)) {
				result.emplace_back(node.type, node.x, node.y, node.rs);
				result.back().y -= result.back().getDrop(map);

				for (int n = node.x - 1; n >= -p0->x; --n) {
					if (node.check(map, n, node.y, node.rs)) {
						result.emplace_back(node.type, n, node.y, node.rs);
						result.back().y -= result.back().getDrop(map);
					}
				}
				for (int n = node.x + 1; n < map.width - p1->x; ++n) {
					if (node.check(map, n, node.y, node.rs)) {
						result.emplace_back(node.type, n, node.y, node.rs);
						result.back().y -= result.back().getDrop(map);
					}
				}
			}
			if (node.type == Piece::O)
				break;
			node.rotate();
		}
		return result;
	}
#else
	template<std::size_t index = 0, class Container = trivail_vector<TetrisNode>>
	static Container search(const TetrisNode& first, const TetrisMap& map) {
		if constexpr (index == 0) {
			if (first.type == Piece::T)
				return Search::search<1, Container>(first, map);
			else if (first.type == Piece::I || first.type == Piece::Z || first.type == Piece::S)
				return Search::search<2, Container>(first, map);
		}

		auto softDrop_disable = true, fixed = false, fastMode = true;
		Container queue{}, result{};
		filterLookUp<TetrisNodeMoveEx> checked(map), checked_rot(map);
		std::size_t amount = 0, cals = 0;

		if constexpr (index == 1) {
			auto start = first;
			if (start.y > map.roof) start.y = map.roof;
			if (!start.check(map)) return result;
			fastMode = false;
			queue.emplace_back(start);
			checked.set(start, 0, 0, false);
			amount = 1;
		}
		else if (first.y - map.roof >= 4) {
			fastMode = true;
			for (auto& node : first.getHoriZontalNodes(map, queue)) {
				auto& moves = node.moves;
				auto drs = std::abs(node.rs - first.rs), dx = std::abs(node.x - first.x);
				drs -= (drs + 1 >> 2 << 1);
				moves = 1 + dx + drs;
				node.y -= node.step = node.getDrop(map);
				checked.set(node, cals, moves, false);
				++cals;
			}
			amount = cals;
		}
		else {
			if (!first.check(map))
				return result;
			fastMode = false;
			queue.emplace_back(first);
			checked.set(first, { 0, 0, false });
			amount = 1;
		}

		std::size_t i = 0;

		auto updatePosition = [&](TetrisNode& target, int moves, bool lastRotate) {
			if (fastMode && i > cals && target.open(map))
				return;
			auto* visited = &checked;
			if constexpr (index == 1) {
				visited = lastRotate ? &checked_rot : &checked;
			}
			if (!visited->contain(target)) {
				target.lastRotate = lastRotate;
				visited->set(target, amount, moves, false);
				queue.emplace_back(target.type, target.x, target.y, target.rs);
				queue.back().moves = moves, queue.back().lastRotate = target.lastRotate, queue.back().step = target.step;
				++amount;
			}
			};

		for (; i != amount; ++i) {
			auto cur = queue[i];
			auto& moves = cur.moves;
			if (!cur.check(map, cur.x, cur.y - 1)) {
#ifndef SCOPE_ADD_NODE_HERE
				fixed = fastMode ? i < cals : cur.open(map);
				if constexpr (index == 2) { //Piece I Z S
					auto value = checked.get<false>(cur);
					if (value == nullptr)
						value = checked.get<true>(cur);
					if (!value->locked) {
						result.emplace_back(cur.type, cur.x, cur.y, cur.rs);
						result.back().step = cur.step * !fixed;
						checked.set<false>(cur, result.size() - 1, moves, true);
					}
					else {
						auto& [seq, step, locked] = *value;
						if (cur.rs == first.rs || step > moves) {
							result[seq] = cur;
							result[seq].step = cur.step * !fixed;
						}
					}
				}
				else {
					result.emplace_back(cur.type, cur.x, cur.y, cur.rs);
					if constexpr (index == 1) { //Piece T
						result.back().template corner3<true>(map);
						result.back().lastRotate = cur.lastRotate;
					}
					result.back().step = cur.step * !fixed;
				}
#else
				result.emplace_back(cur.type, cur.x, cur.y, cur.rs);
#endif
			}
			else {
				const int drop = index == 1 ? 1 : cur.getDrop(map);
				if (auto next = TetrisNode::shift(cur, map, 0, -drop)) { // Softdrop to bottom
					next->step += cur.step + cur.y - next->y;
					updatePosition(*next, moves + 1, false);
				}
				if (!softDrop_disable)
					if (auto next = TetrisNode::shift(cur, map, 0, -1)) { // Softdrop
						next->step += cur.step + 1;
						updatePosition(*next, moves + 1, false);
					}
			}
			if (auto next = TetrisNode::shift(cur, map, -1, 0)) { // Left
				next->step = cur.step;
				updatePosition(*next, moves + 1, false);
			}
			if (auto next = TetrisNode::shift(cur, map, 1, 0)) { // Right
				next->step = cur.step;
				updatePosition(*next, moves + 1, false);
			}
			if (auto next = TetrisNode::rotate<true>(cur, map)) { // Rotate Reverse
				next->step = cur.step;
				updatePosition(*next, moves + 1, true);
			}
			if (auto next = TetrisNode::rotate<false>(cur, map)) { // Rotate Normal
				next->step = cur.step;
				updatePosition(*next, moves + 1, true);
			}
		}
		return result;
	}
#endif

	static std::vector<Oper> make_path(const TetrisNode& startNode, const TetrisNode& landPoint, const TetrisMap& map,
		bool NoSoftToBottom = false) {

		struct MoveNode {
			MoveNode* parent;
			TetrisNode node;
			Oper oper;
			int moves;

			bool operator<(const MoveNode& other) const {
				return this->moves > other.moves;
			}
		};

		std::deque<MoveNode> nodeSearch;
		filterLookUp<bool> nodeMark(map);
		std::priority_queue<MoveNode> alternatives;

		auto softDrop_disable = true;
		auto need_rotate = landPoint.type == Piece::T && landPoint.typeTSpin != TSpinType::None;

		auto buildPath = [&nodeMark, &NoSoftToBottom](const MoveNode* lp) {
			std::deque<Oper> path;
			auto cur = lp;
			while (cur->parent) {
				auto node = cur;
				auto next = cur->parent;
				auto dropToSd = (path.size() > 0 && cur->oper == Oper::DropToBottom);
				auto softDropDis = next->node.y - cur->node.y;
				cur = next;
				if (node->oper == Oper::None)
					break;
				path.push_front(node->oper);
				if (dropToSd && NoSoftToBottom) {
					path.pop_front();
					path.insert(path.begin(), softDropDis, Oper::SoftDrop);
				}
			}
			while (path.size() != 0 && (path[path.size() - 1] == Oper::SoftDrop || path[path.size() - 1] == Oper::DropToBottom))
				path.pop_back();
			path.push_back(Oper::HardDrop);
			return std::vector<decltype(path)::value_type>(
				std::make_move_iterator(path.begin()),
				std::make_move_iterator(path.end()));
			};

		nodeSearch.push_back({ nullptr, startNode, Oper::None, 0 });

		for (std::size_t i = 0; i != nodeSearch.size(); ++i) {
			auto cur = &nodeSearch[i];
			auto droped_dis = 0;
			if (cur->oper == Oper::DropToBottom) {
				droped_dis = cur->parent->node.y - cur->node.y;
			}
			auto& next = cur->node;
			for (auto oper : { Oper::Cw, Oper::Ccw, Oper::Left, Oper::Right, Oper::SoftDrop, Oper::DropToBottom }) {
				auto rotate = false;
				auto moves = 0;
				std::optional<TetrisNode> node{ std::nullopt };
				if (oper == Oper::SoftDrop && softDrop_disable)
					continue;
				switch (oper) {
				case Oper::Cw:
					node = TetrisNode::rotate<true>(next, map);
					rotate = true;
					moves += 1;
					break;
				case Oper::Ccw:
					node = TetrisNode::rotate<false>(next, map);
					rotate = true;
					moves += 1;
					break;
				case Oper::Left:
					node = TetrisNode::shift(next, map, -1, 0);
					moves += 1;
					break;
				case Oper::Right:
					node = TetrisNode::shift(next, map, 1, 0);
					moves += 1;
					break;
				case Oper::SoftDrop:
					node = TetrisNode::shift(next, map, 0, -1);
					moves += 1;
					break;
				case Oper::DropToBottom:
					node = next.drop(map);
					moves += 1;
					break;
				default:
					break;
				}
				moves *= droped_dis;
				moves += cur->moves;
				if (node) {
					if (*node == landPoint && (need_rotate ? rotate == need_rotate : true)) {
						alternatives.emplace(cur, *node, oper, moves);
					}
					if (!nodeMark.contain(*node)) {
						nodeMark.set(*node, true);
						nodeSearch.emplace_back(cur, *node, oper, moves);
					}
				}
			}
		}

		if (!alternatives.empty()) {
			return buildPath(&alternatives.top());
		}

		return {};

	}
};

// ============================================================================
//  PW-HBTS-MCTS —— 渐进加宽分层贝叶斯汤普森采样搜索树与评估
//
//  移植自 ref/pw-hbts-mcts.hpp（PW-HBTS-MCTS）：
//    * 搜索树：Belief（Beta / NIG 共轭后验）、汤普森采样、λ 收缩、
//      Progressive Widening、Virtual Meta-Arm、anytime ε、MCTS-Solver、
//      Welford-Chan 观测合并、root 端 LCB 消偏；
//    * 评估：clys 多步 PC 检测 / T-Slot 挖掘 / 洞与屋檐指标 / Eval-TT，
//      权重常数全部照搬参考实现；
//    * 棋盘：参考实现是竖板（每列一个 64 位掩码），本项目是横板
//      （TetrisMap::data[y] 每行一个 10 位掩码）。pw::Board::from() 是唯一
//      的转置点：y 轴不翻转，只交换存储维度。
//
//  规则边界：攻击 / B2B / combo / T-Spin / PC 仍以本项目 TetrisGame 的规则
//  为准（sendTrash 的那套表），参考实现只接管“盘面 + 动作”的启发式打分。
// ============================================================================

namespace pw {

// ---------------------------------------------------------------------------
//  基础随机数：xoshiro256** + splitmix64 种子 + 正态 / Gamma 采样。
// ---------------------------------------------------------------------------
struct FastRNG {
	std::uint64_t s0 = 1, s1 = 2;

	explicit FastRNG(std::uint64_t seed = 42) { reseed(seed); }

	static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
		x += 0x9E3779B97F4A7C15ULL;
		x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
		return x ^ (x >> 31);
	}

	void reseed(std::uint64_t seed) noexcept {
		s0 = splitmix64(seed);
		s1 = splitmix64(seed + 0x9E3779B97F4A7C15ULL);
		if ((s0 | s1) == 0) {
			s0 = 1;
		}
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
		if (has_spare) {
			has_spare = false;
			return spare;
		}
		double u = 0, v = 0, s = 0;
		do {
			u = 2.0 * u01() - 1.0;
			v = 2.0 * u01() - 1.0;
			s = u * u + v * v;
		} while (s >= 1.0 || s <= 1e-15);
		const double m = std::sqrt(-2.0 * std::log(s) / s);
		spare = v * m;
		has_spare = true;
		return u * m;
	}

	double gamma(double a, double scale) noexcept {
		a = std::max(a, 1e-6);
		if (a < 1.0) {
			return gamma(a + 1.0, scale) * std::pow(u01(), 1.0 / a);
		}
		const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
		while (true) {
			const double z = normal();
			double v = 1.0 + c * z;
			if (v <= 0.0) {
				continue;
			}
			v = v * v * v;
			const double u = u01(), z2 = z * z;
			if (u < 1.0 - 0.0331 * z2 * z2
				|| std::log(u) < 0.5 * z2 + d * (1.0 - v + std::log(v))) {
				return d * v * scale;
			}
		}
	}

private:
	bool has_spare = false;
	double spare = 0.0;
};

struct CredibleInterval {
	double mean, std_dev, lower_95, upper_95;
};

// ---------------------------------------------------------------------------
//  Belief：连续回报用 NIG 共轭后验，离散胜负用 Beta 共轭后验。
//  参考实现 C6：支持方差与 95% 贝叶斯可信区间。
// ---------------------------------------------------------------------------
template <bool Cont>
struct Belief {
	double mu0 = 0.5, n0 = 2.0, var0 = 1.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;

	void init_root() noexcept {
		mu0 = Cont ? 0.0 : 0.5;
		n0 = Cont ? 0.0 : 2.0;
		var0 = 1.0;
		obs_n = obs_sum = obs_m2 = 0.0;
	}

	void init_child(double m, double s, double pv) noexcept {
		mu0 = Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4);
		n0 = std::max(1.0, s);
		var0 = std::max(1e-6, pv);
		obs_n = obs_sum = obs_m2 = 0.0;
	}

	void update(double r) noexcept {
		obs_n += 1.0;
		if constexpr (Cont) {
			const double d = r - obs_sum;
			obs_sum += d / obs_n;
			obs_m2 += d * (r - obs_sum);
		}
		else {
			obs_sum += r;
		}
	}

	void merge_obs(const Belief& o) noexcept {
		if (o.obs_n <= 0.0) {
			return;
		}
		if constexpr (Cont) {
			if (obs_n <= 0.0) {
				obs_n = o.obs_n;
				obs_sum = o.obs_sum;
				obs_m2 = o.obs_m2;
				return;
			}
			const double n12 = obs_n + o.obs_n, d = o.obs_sum - obs_sum;
			obs_sum = (obs_n * obs_sum + o.obs_n * o.obs_sum) / n12;
			obs_m2 += o.obs_m2 + d * d * (obs_n * o.obs_n / n12);
			obs_n = n12;
		}
		else {
			obs_n += o.obs_n;
			obs_sum += o.obs_sum;
		}
	}

	[[nodiscard]] double mean() const noexcept {
		const double dn = n0 + obs_n;
		if (dn <= 0.0) {
			return mu0;
		}
		return Cont ? (n0 * mu0 + obs_n * obs_sum) / dn : (n0 * mu0 + obs_sum) / dn;
	}

	[[nodiscard]] double var_scale() const noexcept {
		if constexpr (Cont) {
			const double a = 2.0 + 0.5 * (n0 + obs_n);
			const double gap = (obs_n > 0.0 && n0 > 0.0)
				? (n0 * obs_n * (obs_sum - mu0) * (obs_sum - mu0)) / (2.0 * (n0 + obs_n))
				: 0.0;
			return (var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + gap) / std::max(1.0, a - 1.0);
		}
		else {
			const double m = mean();
			return (m * (1.0 - m)) / (n0 + obs_n + 1.0);
		}
	}

	[[nodiscard]] double sample(FastRNG& rng, double tau) const noexcept {
		if constexpr (Cont) {
			const double eff = std::max(1.0, n0 + obs_n), sd = std::sqrt(var_scale() / (eff * tau));
			if (obs_n >= 4.0) {
				return mean() + sd * rng.normal();
			}
			const double a = 2.0 + 0.5 * (n0 + obs_n), b = var_scale() * std::max(1.0, a - 1.0);
			const double prec = std::max(rng.gamma(a, 1.0 / std::max(b, 1e-9)), 1e-9);
			return mean() + std::sqrt(1.0 / (prec * eff * tau)) * rng.normal();
		}
		else {
			const double al = n0 * mu0 + obs_sum, be = n0 * (1.0 - mu0) + (obs_n - obs_sum);
			if (al * tau >= 4.0 && be * tau >= 4.0) {
				const double m = al / (al + be), sd = std::sqrt(m * (1.0 - m) / ((al + be) * tau + 1.0));
				return std::clamp(m + sd * rng.normal(), 0.0, 1.0);
			}
			const double x = rng.gamma(al * tau, 1.0), y = rng.gamma(be * tau, 1.0);
			return (x + y > 0.0) ? std::clamp(x / (x + y), 0.0, 1.0) : mean();
		}
	}

	[[nodiscard]] CredibleInterval ci95() const noexcept {
		const double m = mean();
		if constexpr (Cont) {
			const double eff = std::max(1.0, n0 + obs_n), df = 4.0 + n0 + obs_n, sd = std::sqrt(var_scale() / eff);
			const double tc = 1.96 + 2.37 / std::max(1.0, df - 1.5);
			return { m, sd, m - tc * sd, m + tc * sd };
		}
		else {
			const double al = std::max(n0 * mu0 + obs_sum, 1e-9);
			const double be = std::max(n0 * (1.0 - mu0) + obs_n - obs_sum, 1e-9);
			const double sd = std::sqrt(var_scale()), lmu = std::log(al / be);
			const double lsd = std::sqrt(1.0 / al + 1.0 / be);
			auto sig = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
			return { m, sd, sig(lmu - 1.96 * lsd), sig(lmu + 1.96 * lsd) };
		}
	}
};

// ---------------------------------------------------------------------------
//  Schedule：预算感知自适应调度（C9）与无限时间渐近完备性（C10）。
// ---------------------------------------------------------------------------
struct Schedule {
	double omega = 1.0, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
	double n0_min = 1.0, n0_max = 50.0, child_n0_cap = 5.0, pw_coef = 2.5, pw_pow = 0.5;
	double anytime_eps_coef = 0.03;

	double tau(double p) const noexcept {
		return std::min(tau_max, std::pow(1.0 - p, -omega));
	}
	double kappa(double p, std::size_t n) const noexcept {
		return std::min(kappa_max, kappa0 * std::min(std::pow(1.0 - p, -eta), std::sqrt(n + 1.0)));
	}
	double n0_meta(double p) const noexcept {
		return n0_min + (n0_max - n0_min) * p;
	}
	double n0_child(double p, std::size_t pn) const noexcept {
		return std::min(n0_min + (child_n0_cap - n0_min) * p, std::max(1.0, 0.25 * pn));
	}
	std::size_t pw_limit(std::size_t n) const noexcept {
		return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(pw_coef * std::pow(n + 1.0, pw_pow))));
	}
};

}  // namespace pw

// ============================================================================
//  横→竖棋盘视图与评估（导出给单元测试 / 实验台使用）
// ============================================================================
export namespace pw {

inline constexpr int kWidth = 10;
inline constexpr int kVisibleH = 20;
inline constexpr int kTotalH = 40;

// 参考实现的 piece id：I=0,O=1,T=2,S=3,Z=4,J=5,L=6；
// 本项目 Piece：O=0,I=1,T=2,L=3,J=4,S=5,Z=6。
constexpr int piece_id(Piece p) noexcept {
	switch (p) {
	case Piece::I: return 0;
	case Piece::O: return 1;
	case Piece::T: return 2;
	case Piece::S: return 3;
	case Piece::Z: return 4;
	case Piece::J: return 5;
	case Piece::L: return 6;
	default: return -1;
	}
}

constexpr Piece piece_from_id(int id) noexcept {
	switch (id) {
	case 0: return Piece::I;
	case 1: return Piece::O;
	case 2: return Piece::T;
	case 3: return Piece::S;
	case 4: return Piece::Z;
	case 5: return Piece::J;
	case 6: return Piece::L;
	default: return Piece::None;
	}
}

// 参考实现是竖板：cols[x] 的 bit y 表示 (x, y) 被占用。
// 本项目是横板：TetrisMap::data[y] 的 bit x 表示 (x, y) 被占用。
// from() 是唯一的转置点（y 轴不翻转）。
struct Board {
	std::array<std::uint64_t, kWidth> cols{};
	std::array<int, kWidth> heights{};

	static Board from(const TetrisMap& map) noexcept {
		Board b{};
		// TetrisMap 已是竖板（cols[x] 的 bit y = (x, y)），这里直接拷贝列掩码。
		for (int x = 0; x < kWidth; ++x) {
			b.cols[x] = map.data[x];
		}
		b.recompute_heights();
		return b;
	}

	void recompute_heights() noexcept {
		for (int x = 0; x < kWidth; ++x) {
			heights[x] = 64 - std::countl_zero(cols[x]);
		}
	}

	[[nodiscard]] bool is_occupied(int x, int y) const noexcept {
		return (x < 0 || x >= kWidth || y < 0 || y >= kTotalH)
			? true
			: (((cols[x] >> y) & 1ULL) != 0ULL);
	}

	[[nodiscard]] bool is_air_or_empty(int x, int y) const noexcept {
		return (x < 0 || x >= kWidth || y < 0)
			? false
			: (y >= kTotalH ? true : (((cols[x] >> y) & 1ULL) == 0ULL));
	}

	[[nodiscard]] std::uint64_t clear_mask() const noexcept {
		std::uint64_t r = cols[0];
		for (int i = 1; i < kWidth; ++i) {
			r &= cols[i];
		}
		return r;
	}

	[[nodiscard]] int count() const noexcept {
		int r = 0;
		for (int i = 0; i < kWidth; ++i) {
			r += std::popcount(cols[i]);
		}
		return r;
	}

	[[nodiscard]] bool empty() const noexcept {
		for (int i = 0; i < kWidth; ++i) {
			if (cols[i] != 0) {
				return false;
			}
		}
		return true;
	}

	[[nodiscard]] std::uint64_t hash64(std::uint64_t ctx) const noexcept {
		std::uint64_t h = FastRNG::splitmix64(ctx);
		for (int i = 0; i < kWidth; ++i) {
			h = FastRNG::splitmix64(h ^ (cols[i] + 0x9E3779B97F4A7C15ULL * std::uint64_t(i + 1)));
		}
		return h != 0 ? h : 1ULL;
	}

	// 参考实现的掩码消行：一次处理全部满行（位图平移）。
	int clear() noexcept {
		std::uint64_t mask = clear_mask();
		if (mask == 0) {
			return 0;
		}
		const int tz = std::countr_zero(mask);
		const std::uint64_t sh = mask >> tz;
		for (int i = 0; i < kWidth; ++i) {
			const std::uint64_t low = cols[i] & ((1ULL << tz) - 1ULL);
			std::uint64_t hi = cols[i] >> tz;
			switch (sh) {
			case 0b0001: hi >>= 1; break;
			case 0b0011: hi >>= 2; break;
			case 0b0111: hi >>= 3; break;
			case 0b1111: hi >>= 4; break;
			case 0b0101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 3) << 1); break;
			case 0b1001: hi = ((hi >> 1) & 0b0011ULL) | ((hi >> 4) << 2); break;
			case 0b1011: hi = ((hi >> 2) & 0b0001ULL) | ((hi >> 4) << 1); break;
			case 0b1101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 4) << 1); break;
			default: {
				std::uint64_t nw = low;
				int dst = tz;
				for (int b = tz; b < kTotalH; ++b) {
					if (((mask >> b) & 1ULL) == 0ULL) {
						if (((cols[i] >> b) & 1ULL) != 0ULL) {
							nw |= (1ULL << dst);
						}
						++dst;
					}
				}
				cols[i] = nw;
				continue;
			}
			}
			cols[i] = low | (hi << tz);
		}
		recompute_heights();
		return std::popcount(sh);
	}

	// 落点预览：按本项目 TetrisNode 的旋转点写位（与横板坐标一致）。
	void place(const TetrisNode& land) noexcept {
		for (const auto& pt : land.data().points) {
			const int x = land.x + pt.x, y = land.y + pt.y;
			if (x >= 0 && x < kWidth && y >= 0 && y < 64) {
				cols[x] |= (std::uint64_t{ 1 } << y);
			}
		}
		recompute_heights();
	}
};

// T-Slot 评估只用到 T 块的 SRS 形状；为与参考实现的坐标约定完全一致，
// 这里内置参考的 T 形状表（仅评估使用，不参与落点枚举）。
struct Cell {
	int dx, dy;
};

inline constexpr Cell kTShapes[4][4] = {
	{ { 0, 1 }, { 1, 1 }, { 2, 1 }, { 1, 2 } },
	{ { 1, 2 }, { 1, 1 }, { 1, 0 }, { 2, 1 } },
	{ { 2, 1 }, { 1, 1 }, { 0, 1 }, { 1, 0 } },
	{ { 1, 0 }, { 1, 1 }, { 1, 2 }, { 0, 1 } },
};

inline bool fits_t(const Board& b, int rot, int x, int y) noexcept {
	for (const auto& c : kTShapes[rot]) {
		if (!b.is_air_or_empty(x + c.dx, y + c.dy)) {
			return false;
		}
	}
	return true;
}

struct HoleMetrics {
	int cavities, overhangs, top_blocker, hmin, cover;
};

// 评估权重：全部来自 ref/pw-hbts-mcts.hpp 的 eval_action_clys / eval_board_tt。
struct Weights {
	int critical_height = 16;
	int cheese_height = 10;
	int cheese_pending = 4;

	int tslot_safe[4] = { 10, 120, 440, 880 };
	int tslot_cheese[4] = { 10, 260, 520, 900 };
	int t_valley_safe = 55;
	int t_valley_cheese = 40;

	int height_safe = -24, height_cheese = -42, height_critical = -65;
	int height_over11 = -140, height_over15 = -480;
	int pending_penalty = -165;

	int well_safe = 48, well_cheese = 25;
	int well_mask[10] = { 25, 10, 10, 45, 40, 20, 45, 10, 10, 25 };
	int bump = -14, transition_safe = -11, transition_critical = -18;

	int cavities_safe = -175, cavities_cheese = -185, cavities_critical = -210;
	int overhangs_safe = -22, overhangs_cheese = -32, overhangs_critical = -115;
	int blocker_safe = -35, blocker_cheese = -70, blocker_critical = -110;
	int hmin_safe = -22, hmin_cheese = -40, hmin_critical = -60;
	int cover_safe = -16, cover_cheese = -26, cover_critical = -40;

	int pc_runway[9] = { 0, 1650, 720, 420, 240, 140, 90, 60, 40 };
	int b2b_safe = 120, b2b_cheese = 140;
	int ren_step = 45;
	int ren_bonus[5] = { 120, 240, 380, 520, 680 };

	int action_base = -30;
	int pc_bonus = 1800;
	int ts_action_safe[3] = { 90, 720, 1250 };
	int ts_action_cheese[3] = { 280, 780, 1300 };
	int mini_critical = 80, mini_cheese = 40, mini_safe2 = -60, mini_safe1 = -150;
	int tetris_bonus = 460;
	int clear_critical = 100, clear_cheese = 15;
	int safe_clear[3] = { -195, -130, -65 };
	int pending_cancel = 110, canceled_bonus = 190;
	int combo_safe = 150, combo_cheese = 105;
	int combo_tetris = 180;
	int b2b_hit_safe = 220, b2b_hit_cheese = 250;
	int b2b_break_safe = -190, b2b_break_cheese = -110;
	int t_penalty_safe = -380, t_penalty_cheese = -200;
	int i_penalty = -85;
	int hold_penalty = -8;
	int sent_weight = 70;
};

constexpr Weights default_weights() {
	return Weights{};
}

namespace detail {

inline int tier_of(int mh, int pending, const Weights& w) noexcept {
	return (mh >= w.critical_height) ? 2 : ((mh >= w.cheese_height || pending >= w.cheese_pending) ? 1 : 0);
}

inline std::pair<int, int> get_well(const Board& cb, const int h[10]) noexcept {
	int wx = 0;
	for (int i = 1; i < 10; ++i) {
		if (h[i] < h[wx]) {
			wx = i;
		}
	}
	std::uint64_t mask = ~0ULL;
	for (int i = 0; i < 10; ++i) {
		if (i != wx) {
			mask &= cb.cols[i];
		}
	}
	return { std::countr_one(mask >> h[wx]), wx };
}

inline int get_bump(const int h[10], int wx) noexcept {
	int bmp = 0, left = (wx == 0) ? 1 : 0;
	for (int i = 1; i < 10; ++i) {
		if (i == wx) {
			continue;
		}
		int d = std::abs(h[left] - h[i]);
		bmp += d * d;
		left = i;
	}
	return bmp;
}

inline int get_transition(const Board& cb, int mh) noexcept {
	if (mh <= 0) {
		return 0;
	}
	const std::uint64_t wm = (1ULL << mh) - 1ULL;
	int res = std::popcount((~cb.cols[0]) & wm) + std::popcount((~cb.cols[9]) & wm);
	for (int i = 0; i < 9; ++i) {
		res += std::popcount(cb.cols[i] ^ cb.cols[i + 1]);
	}
	return res;
}

inline HoleMetrics get_hole_metrics(const Board& cb, const int h[10], int wx) noexcept {
	int cavities = 0, overhangs = 0, cov = 0, top_cav_y = -1, top_blocker = 0;
	for (int x = 0; x < 10; ++x) {
		if (h[x] <= 1) {
			continue;
		}
		std::uint64_t holes = (~cb.cols[x]) & ((1ULL << h[x]) - 1ULL);
		while (holes != 0) {
			const int y = std::countr_zero(holes);
			holes &= (holes - 1ULL);
			const bool open_l = (x > 0 && h[x - 1] <= y) || (x > 1 && h[x - 1] <= y - 1 && h[x - 2] <= y);
			const bool open_r = (x < 9 && h[x + 1] <= y) || (x < 8 && h[x + 1] <= y - 1 && h[x + 2] <= y);
			if (open_l || open_r) {
				++overhangs;
			}
			else {
				++cavities;
				const int blk = h[x] - 1 - y;
				if (y > top_cav_y) {
					top_cav_y = y;
					top_blocker = blk;
				}
				else if (y == top_cav_y) {
					top_blocker = std::min(top_blocker, blk);
				}
			}
			cov += std::min(h[x] - 1 - y, 5);
		}
	}
	return { cavities, overhangs, top_blocker, h[wx], cov };
}

// ---- clys 多步 PC：next / split / fillable / parity ----
// np 使用参考实现的 piece id（0=I,1=O,2=T,3=S,4=Z,5=J,6=L）。
inline bool pc_next(const Board& cb, int np) noexcept {
	if (np < 0 || np >= 7) {
		return false;
	}
	const int cnt = cb.count();
	if (cnt != 6 && cnt != 16 && cnt != 26 && cnt != 36) {
		return false;
	}
	if (np == 0) {
		if (cnt == 36) {
			for (int i = 0; i < 10; ++i) {
				if (!cb.cols[i]) {
					return true;
				}
			}
		}
		else if (cnt == 6) {
			for (int i = 0; i < 7; ++i) {
				if (!cb.cols[i] && !cb.cols[i + 1] && !cb.cols[i + 2] && !cb.cols[i + 3]) {
					return true;
				}
			}
		}
	}
	else if (np == 1 && cnt == 16) {
		for (int i = 0; i < 9; ++i) {
			if (!cb.cols[i] && !cb.cols[i + 1]) {
				return true;
			}
		}
	}
	else if (np == 2 && cnt == 16) {
		for (int i = 0; i < 8; ++i) {
			if (cb.cols[i] == 1 && cb.cols[i + 1] == 0 && cb.cols[i + 2] == 1) {
				return true;
			}
		}
	}
	else if (np == 3 && cnt == 16) {
		for (int i = 0; i < 8; ++i) {
			if (cb.cols[i] == 2 && cb.cols[i + 1] == 0 && cb.cols[i + 2] == 1) {
				return true;
			}
		}
	}
	else if (np == 4 && cnt == 16) {
		for (int i = 0; i < 8; ++i) {
			if (cb.cols[i] == 1 && cb.cols[i + 1] == 0 && cb.cols[i + 2] == 2) {
				return true;
			}
		}
	}
	else if (np == 6) {
		if (cnt == 26) {
			for (int i = 0; i < 9; ++i) {
				if (cb.cols[i] == 3 && !cb.cols[i + 1]) {
					return true;
				}
			}
		}
		else if (cnt == 16) {
			for (int i = 0; i < 8; ++i) {
				if ((!cb.cols[i] && cb.cols[i + 1] == 1 && cb.cols[i + 2] == 1)
					|| (cb.cols[i] == 2 && cb.cols[i + 1] == 2 && !cb.cols[i + 2])) {
					return true;
				}
			}
		}
	}
	else if (np == 5) {
		if (cnt == 26) {
			for (int i = 0; i < 9; ++i) {
				if (!cb.cols[i] && cb.cols[i + 1] == 3) {
					return true;
				}
			}
		}
		else if (cnt == 16) {
			for (int i = 0; i < 8; ++i) {
				if ((cb.cols[i] == 1 && cb.cols[i + 1] == 1 && !cb.cols[i + 2])
					|| (!cb.cols[i] && cb.cols[i + 1] == 2 && cb.cols[i + 2] == 2)) {
					return true;
				}
			}
		}
	}
	return false;
}

inline bool pc_split(const Board& cb, int height) noexcept {
	const std::uint64_t mask = (1ULL << height) - 1ULL;
	int empty = 0;
	for (int i = 0; i < 10; ++i) {
		if (cb.cols[i] == mask && (empty & 3) != 0) {
			return false;
		}
		empty += height - std::popcount(cb.cols[i]);
	}
	return true;
}

inline bool pc_fillable(const Board& cb, int height) noexcept {
	const std::uint64_t mask = (1ULL << height) - 1ULL;
	for (int i = 0; i < 10; ++i) {
		if (cb.cols[i] == mask) {
			continue;
		}
		if (cb.cols[i] == 0ULL && height == 4) {
			continue;
		}
		const std::uint64_t hole = (~cb.cols[i]) & mask;
		const std::uint64_t l = (i > 0) ? cb.cols[i - 1] : mask;
		const std::uint64_t r = (i < 9) ? cb.cols[i + 1] : mask;
		if ((hole & l & r) == hole) {
			return false;
		}
	}
	return true;
}

inline int pc_able(const Board& cb, const int h[10]) noexcept {
	const int cnt = cb.count();
	if (cnt & 1) {
		return 0;
	}
	if (cnt == 0) {
		return 2;
	}
	int height = *std::max_element(h, h + 10);
	if (height > 4) {
		return 0;
	}
	if (((height * 10 - cnt) & 3) != 0) {
		height += 1;
	}
	while (height <= 4) {
		if (pc_split(cb, height) && pc_fillable(cb, height)) {
			return height;
		}
		height += 2;
	}
	return 0;
}

inline bool pc_parity(const Board& cb, int need, int cur_p,
	const std::array<int, 5>& next_q, int hold_p) noexcept {
	int parity = 0;
	for (int i = 0; i < 10; ++i) {
		parity += (i & 1) ? std::popcount(cb.cols[i]) : -std::popcount(cb.cols[i]);
	}
	parity = std::abs(parity) / 2;
	if (need > 6) {
		return parity <= need;   // 开局 need=7..8 仅做粗奇偶可行过滤
	}

	int seq[7]{};
	int sn = 0;
	seq[sn++] = cur_p;
	for (int i = 0; i < 5 && sn < need; ++i) {
		seq[sn++] = next_q[i];
	}

	int change_max = 0, non_lj = 0;
	for (int i = 0; i < sn; ++i) {
		const int p = seq[i];
		change_max += (p == 5 || p == 6 || p == 2) ? 1 : (p == 0 ? 2 : 0);
		if (p != 5 && p != 6) {
			++non_lj;
		}
	}
	if (hold_p >= 0) {
		change_max += (hold_p == 5 || hold_p == 6 || hold_p == 2) ? 1 : (hold_p == 0 ? 2 : 0);
		if (hold_p != 5 && hold_p != 6) {
			++non_lj;
		}
	}
	if (parity > change_max) {
		return false;
	}
	const int must_change = need - std::min(non_lj, need);
	if (must_change == change_max && (((parity ^ must_change) & 1) != 0)) {
		return false;
	}
	return true;
}

inline int compute_pc_need(const Board& cb, const int h[10], int rem_garb,
	int cur_p, const std::array<int, 5>& next_q, int hold_p) noexcept {
	if (rem_garb > 0) {
		return 0;
	}
	const int cnt = cb.count();
	if (cnt == 0 || cnt > 36 || (cnt & 1)) {
		return 0;
	}
	if (pc_next(cb, cur_p) || pc_next(cb, hold_p) || pc_next(cb, next_q[0])) {
		return 1;
	}
	const int pc_h = pc_able(cb, h);
	if (pc_h == 0) {
		return 0;
	}
	const int need = (pc_h * 10 - cnt) / 4;
	if (need < 2 || need > 8) {
		return 0;
	}
	return pc_parity(cb, need, cur_p, next_q, hold_p) ? need : 0;
}

struct TPose {
	std::uint8_t rot;
	int cx, cy;
};

inline std::optional<TPose> find_best_tslot(const Board& cb, const int h[10]) noexcept {
	for (int x = 0; x <= 7; ++x) {
		if (h[x + 1] <= h[x + 2] - 1 && h[x + 2] >= 1) {
			int y = h[x + 2] + 1;
			if (cb.is_occupied(x, y) && !cb.is_occupied(x, y - 1) && cb.is_occupied(x, y - 2)) {
				return TPose{ 2, x + 1, h[x + 2] };
			}
		}
		if (h[x + 1] <= h[x] - 1 && h[x] >= 1) {
			int y = h[x] + 1;
			if (cb.is_occupied(x + 2, y) && !cb.is_occupied(x + 2, y - 1) && cb.is_occupied(x + 2, y - 2)) {
				return TPose{ 2, x + 1, h[x] };
			}
		}
	}
	for (int x = 0; x <= 7; ++x) {
		std::optional<TPose> tst;
		if (h[x] <= h[x + 1] && h[x + 1] >= 3
			&& cb.is_occupied(x - 1, h[x + 1]) == cb.is_occupied(x - 1, h[x + 1] + 1)) {
			int y = h[x + 1] + 1;
			if (cb.is_occupied(x + 2, y) && !cb.is_occupied(x + 2, y - 1) && !cb.is_occupied(x + 2, y - 2)
				&& !cb.is_occupied(x + 1, y - 3) && !cb.is_occupied(x + 2, y - 3) && !cb.is_occupied(x + 2, y - 4)) {
				tst = TPose{ 3, x + 2, h[x + 1] - 2 };
			}
		}
		else if (h[x + 2] <= h[x + 1] && h[x + 1] >= 3
			&& cb.is_occupied(x + 3, h[x + 1]) == cb.is_occupied(x + 3, h[x + 1] + 1)) {
			int y = h[x + 1] + 1;
			if (cb.is_occupied(x, y) && !cb.is_occupied(x, y - 1) && !cb.is_occupied(x, y - 2)
				&& !cb.is_occupied(x, y - 3) && !cb.is_occupied(x + 1, y - 3) && !cb.is_occupied(x, y - 4)) {
				tst = TPose{ 1, x, h[x + 1] - 2 };
			}
		}
		if (tst) {
			TPose sp = *tst;
			while (sp.cy > 0 && fits_t(cb, sp.rot, sp.cx - 1, sp.cy - 2)) {
				--sp.cy;
			}
			int cx = sp.cx, cy = sp.cy;
			if (sp.rot == 1) {
				if (!cb.is_occupied(cx - 1, cy) && cb.is_occupied(cx - 1, cy - 1)
					&& cb.is_occupied(cx + 1, cy - 1) && cb.is_occupied(cx - 1, cy + 1)) {
					return TPose{ 2, cx, cy };
				}
				if (!cb.is_occupied(cx + 1, cy - 1) && !cb.is_occupied(cx + 2, cy - 1)
					&& !cb.is_occupied(cx + 1, cy - 2) && cb.is_occupied(cx - 1, cy)
					&& cb.is_occupied(cx + 2, cy) && cb.is_occupied(cx, cy - 2)
					&& cb.is_occupied(cx + 2, cy - 2)) {
					return TPose{ 2, cx + 1, cy - 1 };
				}
			}
			else {
				if (!cb.is_occupied(cx + 1, cy) && cb.is_occupied(cx + 1, cy + 1)
					&& cb.is_occupied(cx + 1, cy - 1) && cb.is_occupied(cx - 1, cy - 1)) {
					return TPose{ 2, cx, cy };
				}
				if (!cb.is_occupied(cx - 1, cy - 1) && !cb.is_occupied(cx - 2, cy - 1)
					&& !cb.is_occupied(cx - 1, cy - 2) && cb.is_occupied(cx + 1, cy)
					&& cb.is_occupied(cx - 2, cy) && cb.is_occupied(cx - 2, cy - 2)
					&& cb.is_occupied(cx, cy - 2)) {
					return TPose{ 2, cx - 1, cy - 1 };
				}
			}
			int cn = int(cb.is_occupied(tst->cx - 1, tst->cy - 1)) + int(cb.is_occupied(tst->cx + 1, tst->cy - 1))
				+ int(cb.is_occupied(tst->cx - 1, tst->cy + 1)) + int(cb.is_occupied(tst->cx + 1, tst->cy + 1));
			if (cn >= 3 && fits_t(cb, tst->rot, tst->cx - 1, tst->cy - 1)
				&& !fits_t(cb, tst->rot, tst->cx - 1, tst->cy - 2)) {
				return tst;
			}
		}
	}
	for (int x = 0; x <= 6; ++x) {
		if (h[x] <= h[x + 1] + 1 && h[x + 1] >= 2) {
			int y = h[x + 1] + 2;
			if (cb.is_occupied(x + 2, y) && cb.is_occupied(x + 3, y)
				&& !cb.is_occupied(x + 2, y - 1) && !cb.is_occupied(x + 3, y - 1)
				&& !cb.is_occupied(x + 2, y - 2) && !cb.is_occupied(x + 3, y - 2)
				&& cb.is_occupied(x + 4, y - 2) && !cb.is_occupied(x + 2, y - 3)
				&& !cb.is_occupied(x + 3, y - 3) && cb.is_occupied(x + 2, y - 4)
				&& !cb.is_occupied(x + 3, y - 4) && cb.is_occupied(x + 4, y - 4)) {
				return TPose{ 3, x + 3, h[x + 1] - 1 };
			}
		}
		if (h[x + 3] <= h[x + 2] + 1 && h[x + 2] >= 2
			&& cb.is_occupied(x - 1, h[x + 2]) && cb.is_occupied(x - 1, h[x + 2] - 2)) {
			int y = h[x + 2] + 2;
			if (cb.is_occupied(x, y) && cb.is_occupied(x + 1, y)
				&& !cb.is_occupied(x, y - 1) && !cb.is_occupied(x + 1, y - 1)
				&& !cb.is_occupied(x, y - 2) && !cb.is_occupied(x + 1, y - 2)
				&& !cb.is_occupied(x, y - 3) && !cb.is_occupied(x + 1, y - 3)
				&& !cb.is_occupied(x, y - 4) && cb.is_occupied(x + 1, y - 4)) {
				return TPose{ 1, x, h[x + 2] - 1 };
			}
		}
	}
	return std::nullopt;
}

inline int count_t_valleys(const Board& cb, const int h[10]) noexcept {
	int v = 0;
	for (int x = 1; x <= 8; ++x) {
		if (h[x - 1] >= h[x] + 1 && h[x + 1] >= h[x] + 1
			&& std::min(h[x - 1], h[x + 1]) - h[x] == 1 && !cb.is_occupied(x, h[x])) {
			++v;
		}
	}
	return std::min(v, 2);
}

struct EvalTT {
	static constexpr std::size_t kSize = 8192, kMask = kSize - 1;
	struct Entry {
		std::uint64_t key = 0;
		int val = 0;
	};
	std::array<Entry, kSize> tab{};
	std::uint64_t lookups = 0, hits = 0;

	bool probe(std::uint64_t k, int& out) noexcept {
		++lookups;
		const auto& e = tab[k & kMask];
		if (e.key == k) {
			++hits;
			out = e.val;
			return true;
		}
		return false;
	}

	void store(std::uint64_t k, int v) noexcept {
		tab[k & kMask] = { k, v };
	}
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

// ---------------------------------------------------------------------------
//  动作评估（参考 eval_action_clys）：三态 tier 下的消行 / T-Spin / B2B /
//  combo / PC 奖励。sent 为本回合实际发送的攻击，canceled 为被抵消的部分。
// ---------------------------------------------------------------------------
inline double evaluate_action(const TetrisNode& land, bool use_hold, int clear,
	bool pre_b2b, bool post_b2b, bool b2b_hit, int nren, bool pc,
	int canceled, int sent, int pre_pend, int mh, const Weights& w = {}) noexcept {
	const int spin = (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	const int tier = detail::tier_of(mh, pre_pend, w);
	int acc = w.action_base;
	if (pc) {
		acc += w.pc_bonus;
	}
	else if (clear > 0) {
		if (spin == 2) {
			acc += (tier == 1 ? w.ts_action_cheese : w.ts_action_safe)[std::min(2, clear - 1)];
		}
		else if (spin == 1) {
			acc += (tier == 2) ? (clear * w.mini_critical)
				: (tier == 1 ? (clear * w.mini_cheese) : (clear >= 2 ? w.mini_safe2 : w.mini_safe1));
		}
		else if (clear >= 4) {
			acc += w.tetris_bonus;
		}
		else if (tier == 2) {
			acc += clear * w.clear_critical;
		}
		else if (tier == 1) {
			acc += clear * w.clear_cheese;
		}
		else {
			acc += w.safe_clear[clear - 1];
		}
		if (pre_pend > 0) {
			acc += w.pending_cancel + canceled * w.canceled_bonus;
		}
		if (nren > 1) {
			static constexpr int kCG[12] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
			acc += (tier == 1 ? w.combo_cheese : w.combo_safe) * kCG[std::min(11, nren)];
			if (clear == 4 || spin == 2) {
				acc += w.combo_tetris;
			}
		}
	}
	if (clear > 0 && b2b_hit) {
		acc += (tier == 1 ? w.b2b_hit_cheese : w.b2b_hit_safe);
	}
	if (tier < 2 && clear > 0 && pre_b2b && !post_b2b && !pc) {
		acc += (tier == 0 ? w.b2b_break_safe : w.b2b_break_cheese);
	}
	if (!pc && tier == 0) {
		if (land.type == Piece::T && !(spin == 2 && clear > 0)) {
			acc += w.t_penalty_safe;
		}
		if (land.type == Piece::I && clear < 4) {
			acc += w.i_penalty;
		}
	}
	else if (!pc && tier == 1) {
		if (land.type == Piece::T && !(spin == 2 && clear > 0)) {
			acc += w.t_penalty_cheese;
		}
	}
	if (!pc && use_hold) {
		acc += w.hold_penalty;
	}
	return double(acc + sent * w.sent_weight);
}

// ---------------------------------------------------------------------------
//  盘面评估（参考 eval_board_tt）：T-Slot 挖掘、多步 PC 跑道、洞与屋檐、
//  井/凸起/转换、B2B/combo 维持，带 thread-local 置换表。
// ---------------------------------------------------------------------------
inline double evaluate_board(const Board& cb, int eff_mh, bool b2b, int ren, int rem_garb,
	Piece hold_p, Piece cur_p, const std::array<Piece, 5>& next_q,
	std::uint8_t bag_mask, const Weights& w = {}) noexcept {
	const int cur_id = piece_id(cur_p);
	const int hold_id = piece_id(hold_p);
	std::array<int, 5> next_ids{};
	for (int i = 0; i < 5; ++i) {
		next_ids[i] = piece_id(next_q[i]);
	}

	const bool has_t_next = (cur_p == Piece::T)
		|| (std::find(next_q.begin(), next_q.end(), Piece::T) != next_q.end());
	const int tier = detail::tier_of(eff_mh, rem_garb, w);

	const int raw_ts = (hold_p == Piece::T ? 1 : 0)
		+ ((has_t_next || ((bag_mask & (1u << piece_id(Piece::T))) != 0u)) ? 1 : 0);
	const int ts = (tier == 2) ? 0 : (tier == 1 ? std::min(1, raw_ts) : raw_ts);
	const int pc_need = (tier == 0)
		? detail::compute_pc_need(cb, cb.heights.data(), rem_garb, cur_id, next_ids, hold_id)
		: 0;

	const std::uint64_t ctx = (std::uint64_t(b2b) << 0)
		| (std::uint64_t(std::min(15, ren)) << 1)
		| (std::uint64_t(std::min(31, rem_garb)) << 5)
		| (std::uint64_t(ts) << 10)
		| (std::uint64_t(pc_need) << 13)
		| (std::uint64_t(std::min(31, eff_mh)) << 17);
	const std::uint64_t key = cb.hash64(ctx);
	int cached = 0;
	if (detail::tls_tt.probe(key, cached)) {
		return cached;
	}

	int score = 0;
	Board work = cb;
	int h[10];
	std::copy(cb.heights.begin(), cb.heights.end(), h);

	int tslots_found = 0;
	for (int i = 0; i < ts; ++i) {
		auto loc = detail::find_best_tslot(work, h);
		if (!loc) {
			break;
		}
		const int ox = loc->cx - 1, oy = loc->cy - 1;
		if (!fits_t(work, loc->rot, ox, oy)) {
			break;
		}
		Board next_cb = work;
		for (const auto& c : kTShapes[loc->rot]) {
			const int x = ox + c.dx, y = oy + c.dy;
			if (x >= 0 && x < kWidth && y >= 0 && y < 64) {
				next_cb.cols[x] |= (std::uint64_t{ 1 } << y);
			}
		}
		next_cb.recompute_heights();
		const int cl = next_cb.clear();
		score += (tier == 1 ? w.tslot_cheese : w.tslot_safe)[std::clamp(cl, 0, 3)];
		++tslots_found;
		if (cl >= 2) {
			work = std::move(next_cb);
			std::copy(work.heights.begin(), work.heights.end(), h);
		}
		else {
			break;
		}
	}
	if (tier < 2 && tslots_found == 0 && ts > 0) {
		score += (tier == 0 ? w.t_valley_safe : w.t_valley_cheese) * detail::count_t_valleys(work, h);
	}

	const int mh = std::max(eff_mh, *std::max_element(h, h + 10));
	score += (tier == 2 ? w.height_critical : (tier == 1 ? w.height_cheese : w.height_safe)) * mh
		+ (mh > 11 ? w.height_over11 * (mh - 11) : 0)
		+ (mh > 15 ? w.height_over15 * (mh - 15) : 0)
		+ w.pending_penalty * rem_garb;

	auto [well, wx] = detail::get_well(work, h);
	const int ew = (tier == 0) ? std::min(well, 4) : std::min(well, 2);
	score += ew * (tier == 0 ? w.well_safe : w.well_cheese)
		+ ((ew > 0 && tier == 0) ? w.well_mask[wx] : 0);
	score += w.bump * detail::get_bump(h, wx)
		+ (tier == 2 ? w.transition_critical : w.transition_safe)
		* detail::get_transition(work, *std::max_element(h, h + 10));

	const auto hm = detail::get_hole_metrics(work, h, wx);
	score += (tier == 2 ? w.cavities_critical : (tier == 1 ? w.cavities_cheese : w.cavities_safe)) * hm.cavities;
	score += (tier == 2 ? w.overhangs_critical : (tier == 1 ? w.overhangs_cheese : w.overhangs_safe)) * hm.overhangs;
	score += (tier == 2 ? w.blocker_critical : (tier == 1 ? w.blocker_cheese : w.blocker_safe)) * hm.top_blocker;
	score += (tier == 2 ? w.hmin_critical : (tier == 1 ? w.hmin_cheese : w.hmin_safe)) * hm.hmin;
	score += (tier == 2 ? w.cover_critical : (tier == 1 ? w.cover_cheese : w.cover_safe)) * hm.cover;

	if (pc_need > 0 && hm.cavities == 0) {
		score += w.pc_runway[std::clamp(pc_need, 0, 8)];
	}

	if (b2b) {
		score += (tier == 1 ? w.b2b_cheese : w.b2b_safe);
	}
	if (ren > 1) {
		score += (ren - 1) * w.ren_step
			+ (ren > 2 ? w.ren_bonus[std::clamp((ren - 2) / 2, 0, 4)] : 0);
	}

	detail::tls_tt.store(key, score);
	return score;
}

// ---------------------------------------------------------------------------
//  马拉松线性评估（参考 bench_tetris_marathon::eval_state）：
//  直接吃横板行掩码；已移植，暂未接入搜索（见 docs/TODO-PW-HBTS.md）。
// ---------------------------------------------------------------------------
inline double evaluate_marathon(const TetrisMap& map) noexcept {
	constexpr int H = 20;
	std::array<std::uint16_t, H> rows{};
	for (int y = 0; y < H; ++y) {
		rows[y] = static_cast<std::uint16_t>(map.row(y) & 0x3FF);
	}
	std::array<int, 10> ch{};
	int mh = 0;
	std::uint16_t rem = 0x3FFu;
	for (int r = H - 1; r >= 0 && rem != 0u; --r) {
		const std::uint16_t hrow = static_cast<std::uint16_t>(rows[r] & rem);
		if (hrow != 0u) {
			if (mh == 0) {
				mh = r + 1;
			}
			for (int c = 0; c < 10; ++c) {
				if ((hrow & (1u << c)) != 0u) {
					ch[c] = r + 1;
				}
			}
			rem = static_cast<std::uint16_t>(rem & ~hrow);
		}
	}

	int agg = 0, bmp = 0;
	for (int c = 0; c < 10; ++c) {
		agg += ch[c];
		if (c + 1 < 10) {
			bmp += std::abs(ch[c] - ch[c + 1]);
		}
	}
	int holes = 0, rt = 0, ct = 0, wells = 0, wd[10]{};
	std::uint16_t fa = 0, prev = 0;
	for (int r = std::min(H - 1, mh); r >= 0; --r) {
		const std::uint16_t row = rows[r];
		holes += std::popcount(static_cast<std::uint16_t>(fa & (~row) & 0x3FFu));
		fa = static_cast<std::uint16_t>(fa | row);
		const std::uint16_t pad = static_cast<std::uint16_t>((row << 1) | 1u | (1u << 11));
		rt += std::popcount(static_cast<std::uint16_t>((pad ^ (pad >> 1)) & 0x7FFu));
		ct += std::popcount(static_cast<std::uint16_t>((row ^ prev) & 0x3FFu));
		prev = row;
		const std::uint16_t wm = static_cast<std::uint16_t>((~row) & ((row << 1) | 1u)
			& ((row >> 1) | (1u << 9)) & 0x3FFu);
		if (wm != 0u) {
			for (int c = 0; c < 10; ++c) {
				if ((wm & (1u << c)) != 0u) {
					wells += ++wd[c];
				}
				else {
					wd[c] = 0;
				}
			}
		}
		else {
			std::fill(std::begin(wd), std::end(wd), 0);
		}
	}
	ct += std::popcount(static_cast<std::uint16_t>((prev ^ 0x3FFu) & 0x3FFu));
	return -0.60 * agg - 1.50 * mh - 0.45 * bmp - 24.0 * holes - 3.22 * rt - 9.35 * ct - 3.39 * wells;
}

}  // namespace pw

// ============================================================================
//  Tetris 环境：把本项目的横板 / Search 落点 / 游戏规则接到 PW-HBTS 树上。
//
//  * 落点不重写：直接用 Search::search(spawn(piece), map) 枚举；
//  * 攻击 / B2B / combo / T-Spin / PC 用 TetrisGame::sendTrash 的同一套表；
//  * 前 6 个已知块严格来自 GameState.bag，之后按 7-bag 采样近似；
//  * 参考实现是随机环境（kIsStochastic=true），走开放环动作匹配分支。
// ============================================================================
namespace pw {

inline std::atomic<std::uint64_t> g_legal_calls{0}, g_legal_actions{0};

export inline void reset_legal_stats() noexcept { g_legal_calls.store(0); g_legal_actions.store(0); }
export inline std::pair<std::uint64_t,std::uint64_t> legal_stats() noexcept { return { g_legal_calls.load(), g_legal_actions.load() }; }

export class TetrisEnv {
public:
	struct Action {
		TetrisNode land;
		bool use_hold = false;

		bool operator==(const Action&) const = default;
	};

	static constexpr bool kIsZeroSum = false;
	static constexpr bool kContinuousReward = true;
	static constexpr bool kIsStochastic = true;

	TetrisEnv(const TetrisMap& map, Piece cur, Piece hold, bool can_hold,
		std::vector<Piece> known_next, int up_att, int b2b, int combo,
		int dy_spawn, std::uint64_t seed, const NNUEEngine* nnue = nullptr)
		: map_(map),
		board_(Board::from(map)),
		cur_(cur),
		hold_(hold),
		can_hold_(can_hold),
		dy_spawn_(dy_spawn),
		known_(std::move(known_next)),
		rng_(seed),
		up_att_((std::max)(0, up_att)),
		b2b_(b2b),
		combo_(combo) {
		for (int i = 0; i < 5; ++i) {
			ensure_queue();
		}
		check_top_out();
		nnue_refresh();
	}

	[[nodiscard]] bool is_terminal() const noexcept { return top_out_; }
	[[nodiscard]] int current_player() const noexcept { return 0; }

	void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
	[[nodiscard]] Piece current_piece() const noexcept { return cur_; }
	[[nodiscard]] Piece hold_piece() const noexcept { return hold_; }
	[[nodiscard]] Piece next_piece() const noexcept { return queue_.empty() ? Piece::None : queue_.front(); }
	[[nodiscard]] std::array<std::uint16_t, 20> rows20() const noexcept {
		std::array<std::uint16_t, 20> out{};
		for (int y = 0; y < 20; ++y) out[y] = static_cast<std::uint16_t>(map_.row(y) & 0x3FFu);
		return out;
	}
	[[nodiscard]] std::array<std::uint8_t, 5> next_ids() const noexcept {
		std::array<std::uint8_t, 5> out{};
		for (int i = 0; i < 5; ++i) out[i] = nnue_piece(i < static_cast<int>(queue_.size()) ? queue_[i] : Piece::None);
		return out;
	}

	void fill_legal_actions(std::vector<Action>& out) const {
		g_legal_calls.fetch_add(1, std::memory_order_relaxed);
		if (top_out_) {
			return;
		}
		auto add_for = [&](Piece p, bool use_hold) {
			if (p == Piece::None) {
				return;
			}
			auto first = TetrisNode::spawn(p, &map_, dy_spawn_);
			if (!first.check(map_)) {
				return;
			}
			for (auto& land : Search::search(first, map_)) {
				out.push_back(Action{ land, use_hold });
			}
		};
		add_for(cur_, false);
		if (can_hold_) {
			if (hold_ == Piece::None) {
				if (!queue_.empty() && queue_.front() != cur_) {
					add_for(queue_.front(), true);
				}
			}
			else if (hold_ != cur_) {
				add_for(hold_, true);
			}
		}
		// 参考 TetrisVersusEnv：动作多时只保留 top-11 启发式候选 + 最多 4 个 spin。
		if (out.size() > 14) {
			std::vector<Action> spins, normal;
			for (const auto& a : out) {
				((a.land.lastRotate && a.land.spin) ? spins : normal).push_back(a);
			}
			if (normal.size() > 11) {
				std::partial_sort(normal.begin(), normal.begin() + 11, normal.end(),
					[&](const Action& a, const Action& b) { return quick_eval(a) > quick_eval(b); });
				normal.resize(11);
			}
			out.clear();
			out.insert(out.end(), spins.begin(), spins.end());
			out.insert(out.end(), normal.begin(), normal.end());
		}
		g_legal_actions.fetch_add(out.size(), std::memory_order_relaxed);
	}

	[[nodiscard]] std::vector<Action> legal_actions() const {
		std::vector<Action> actions;
		actions.reserve(64);
		fill_legal_actions(actions);
		return actions;
	}

	Action pick_best_heuristic(std::span<const Action> cs) const noexcept {
		aver::verify(!cs.empty(), "pick_best_heuristic 需要至少一个动作");
		Action best = cs.front();
		double best_v = -1e30;
		for (const auto& a : cs) {
			const double v = (full_nnue_ && full_nnue_->is_ready()) ? nnue_action_score(a) : quick_eval(a);
			if (v > best_v) {
				best_v = v;
				best = a;
			}
		}
		return best;
	}

	Action rollout_action(FastRNG& rng) const {
		const auto actions = legal_actions();
		if (actions.empty()) {
			return Action{};
		}
		return ((rng() & 31ULL) != 0ULL)
			? pick_best_heuristic(actions)
			: actions[static_cast<std::size_t>(rng() % actions.size())];
	}

	int step_and_get_sent(Action act) {
		if (top_out_) {
			return 0;
		}
		const bool placed_is_next = act.use_hold && hold_ == Piece::None;
		const bool placed_is_hold = act.use_hold && hold_ != Piece::None;
		aver::verify(act.land.type == cur_ || (placed_is_next && act.land.type == queue_.front())
			|| (placed_is_hold && act.land.type == hold_), "TetrisEnv: 非法动作");

		const int pre_b2b = b2b_, pre_combo = combo_, pre_pend = up_att_;

		if (act.use_hold) {
			if (hold_ == Piece::None) {
				// 存入当前块，打出 next[0]；新当前块是 next[1]，从 future 队列移除。
				hold_ = cur_;
				queue_.pop_front();
				cur_ = queue_.front();
				queue_.pop_front();
			}
			else {
				// 换 hold：被放置的是旧 hold；之后的新当前块取 next 队首。
				std::swap(cur_, hold_);
				cur_ = queue_.front();
				queue_.pop_front();
			}
		}
		else {
			cur_ = queue_.front();
			queue_.pop_front();
		}
		ensure_queue();

		const int clear = static_cast<int>(act.land.attach(map_));
		const int spin = spin_of(act.land);
		const bool pc = (map_.count == 0);
		const Status st = resolve_status(pre_b2b, pre_combo, clear, spin, pc);

		const int canceled = (std::min)(st.attack, up_att_);
		const int sent = st.attack - canceled;
		up_att_ -= canceled;

		lines_ += static_cast<std::size_t>(clear);
		total_attack_ += static_cast<std::size_t>(st.attack);
		total_canceled_ += static_cast<std::size_t>(canceled);
		total_sent_ += static_cast<std::size_t>(sent);
		switch (spin) {
		case 1: ++t_mini_; break;
		case 2:
			if (clear == 1) ++t1_;
			else if (clear == 2) ++t2_;
			else if (clear >= 3) ++t3_;
			break;
		default: break;
		}
		if (clear == 4) {
			++tetrises_;
		}
		if (st.b2b_hit) {
			++b2b_hits_;
		}
		if (pc) {
			++pc_count_;
		}

		bool rose = false;
		if (clear == 0 && up_att_ > 0) {
			const int rise = (std::min)(8, up_att_);
			up_att_ -= rise;
			apply_garbage(rise);
			rose = true;
		}

		nnue_meta_ = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
			| ((static_cast<unsigned>(spin) & 3U) << 3)
			| (act.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
		board_ = Board::from(map_);
		const int mh = max_height();
		nnue_refresh();
		// 与参考环境一致：可见区 20 行被顶满即判死（上方 20 行只是缓冲区）。
		if (mh >= kVisibleH + 1) {
			top_out_ = true;
		}
		acc_eval_ += evaluate_action(act.land, act.use_hold, clear,
			pre_b2b > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, pre_pend, mh);
		b2b_ = st.b2b;
		combo_ = st.combo;
		mcmb_ = (std::max)(mcmb_, static_cast<std::size_t>(st.combo));
		max_attack_ = (std::max)(max_attack_, static_cast<std::size_t>(st.attack));
		++pieces_;
		check_top_out();
		if (top_out_ && rose) {
			dead_from_rise_ = true;
		}
		return sent;
	}

	void step(Action act) {
		(void)step_and_get_sent(act);
	}

	[[nodiscard]] double evaluate_p0() const noexcept {
		if (top_out_) {
			return -100.0;
		}
		if (full_nnue_ && full_nnue_->is_ready()) {
			const auto nq = nnue_next();
			return double(full_nnue_->eval(nnue_acc_, nnue_piece(cur_), nnue_piece(hold_),
				nq.data(), b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
				static_cast<std::uint8_t>((std::min)(9, up_att_)),
				static_cast<std::uint8_t>((std::min)(19, max_height())), nnue_meta_).value) * 10.0;
		}
		return (acc_eval_ + evaluate_board(board_, max_height(), b2b_ > 0, combo_, up_att_,
			hold_, cur_, next5(), bag_mask_)) / 100.0;
	}

	[[nodiscard]] std::size_t pieces() const noexcept { return pieces_; }
	[[nodiscard]] std::size_t lines() const noexcept { return lines_; }
	[[nodiscard]] std::size_t total_attack() const noexcept { return total_attack_; }
	[[nodiscard]] std::size_t total_sent() const noexcept { return total_sent_; }
	[[nodiscard]] std::size_t total_canceled() const noexcept { return total_canceled_; }
	[[nodiscard]] int pending_garbage() const noexcept { return up_att_; }
	[[nodiscard]] int max_height() const noexcept {
		return *std::max_element(board_.heights.begin(), board_.heights.end());
	}
	[[nodiscard]] int holes() const noexcept {
		int holes = 0;
		for (int x = 0; x < 10; ++x) {
			bool seen = false;
			for (int y = 39; y >= 0; --y) {
				if ((map_.data[x] >> y) & 1ULL) seen = true;
				else if (seen) ++holes;
			}
		}
		return holes;
	}
	[[nodiscard]] bool died_from_garbage() const noexcept { return dead_from_rise_; }

	[[nodiscard]] static std::uint8_t nnue_piece(Piece p) noexcept {
		const int id = piece_id(p);
		return id < 0 ? 7 : static_cast<std::uint8_t>(id);
	}

	[[nodiscard]] std::array<std::uint8_t, 5> nnue_next() const noexcept {
		std::array<std::uint8_t, 5> out{};
		for (int i = 0; i < 5; ++i) {
			out[i] = nnue_piece(i < static_cast<int>(queue_.size()) ? queue_[i] : Piece::None);
		}
		return out;
	}

	void nnue_refresh() {
		if (!full_nnue_ || !full_nnue_->is_ready()) return;
		for (int y = 0; y < 20; ++y) nnue_rows_[y] = static_cast<std::uint16_t>(map_.row(y) & 0x3FFu);
		full_nnue_->refresh_board(nnue_acc_, nnue_rows_.data(), max_height());
	}

	[[nodiscard]] double nnue_action_score(const Action& a) const {
		TetrisMap copy = map_;
		TetrisNode land = a.land;
		const int clear = static_cast<int>(land.attach(copy));
		const bool pc = (copy.count == 0);
		const int spin = spin_of(land);
		const std::uint8_t meta = static_cast<std::uint8_t>(((std::min)(4, clear) & 7)
			| ((static_cast<unsigned>(spin) & 3U) << 3) | (a.use_hold ? 32U : 0U) | (pc ? 64U : 0U));
		NNUEAcc acc = nnue_acc_;
		for (int y = 0; y < 20; ++y) {
			const std::uint16_t nm = static_cast<std::uint16_t>(copy.row(y) & 0x3FFu);
			if (nm != nnue_rows_[y]) full_nnue_->apply_row_delta(acc, y, nnue_rows_[y], nm);
		}
		const int mh = (std::max)(max_height(), 0);
		const auto nq = nnue_next();
		Piece nc = cur_, nh = hold_;
		if (a.use_hold) {
			if (hold_ == Piece::None) { nh = cur_; nc = queue_.empty() ? Piece::None : queue_.front(); }
			else { nh = cur_; nc = hold_; }
		}
		const auto out = full_nnue_->eval(acc, nnue_piece(nc), nnue_piece(nh), nq.data(),
			b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
			static_cast<std::uint8_t>((std::min)(9, up_att_)),
			static_cast<std::uint8_t>((std::min)(19, mh)), meta);
		return double(out.policy_logit) + double(out.value) * 2.0;
	}

	void receive_garbage(int lines) noexcept { up_att_ += (std::max)(0, lines); }
	[[nodiscard]] std::size_t t1() const noexcept { return t1_; }
	[[nodiscard]] std::size_t t2() const noexcept { return t2_; }
	[[nodiscard]] std::size_t t3() const noexcept { return t3_; }
	[[nodiscard]] std::size_t t_mini() const noexcept { return t_mini_; }
	[[nodiscard]] std::size_t tetrises() const noexcept { return tetrises_; }
	[[nodiscard]] std::size_t pc_count() const noexcept { return pc_count_; }
	[[nodiscard]] std::size_t b2b_hits() const noexcept { return b2b_hits_; }
	[[nodiscard]] std::size_t max_combo() const noexcept { return mcmb_; }
	[[nodiscard]] std::size_t max_attack() const noexcept { return max_attack_; }
	[[nodiscard]] double cancel_rate() const noexcept { return total_attack_ ? double(total_canceled_) / double(total_attack_) : 0.0; }
	[[nodiscard]] std::size_t net() const noexcept { return total_sent_ + total_canceled_; }
	[[nodiscard]] double app() const noexcept { return pieces_ ? double(total_attack_) / double(pieces_) : 0.0; }
	[[nodiscard]] double b2b_pct() const noexcept { return total_attack_ ? 100.0 * double(b2b_hits_) / double(total_attack_) : 0.0; }
	[[nodiscard]] static char pch(Piece p) noexcept { return p == Piece::None ? '-' : to_string(p)[0]; }
	[[nodiscard]] std::string rstr(int row) const {
		std::string out = "|";
		for (int x = 0; x < 10; ++x) out += ((map_.row(row) >> x) & 1ULL) ? "[]" : " .";
		return out + '|';
	}

	struct SampleSnap {
		std::uint16_t rows[20]{};
		std::uint8_t cur = 0, hold = 7, nq[5]{}, b2b = 0, cmb = 0, pend = 0, mh = 0, meta = 0;
		float mcts_v = 0.0f, pol = 0.0f;
	};

	[[nodiscard]] SampleSnap make_snap(float mcts_v, float pol) const noexcept {
		SampleSnap s{};
		for (int y = 0; y < 20; ++y) s.rows[y] = static_cast<std::uint16_t>(map_.row(y) & 0x3FFu);
		s.cur = nnue_piece(cur_);
		s.hold = nnue_piece(hold_);
		const auto nq = nnue_next();
		std::memcpy(s.nq, nq.data(), 5);
		s.b2b = b2b_ ? 1 : 0;
		s.cmb = static_cast<std::uint8_t>((std::min)(15, combo_));
		s.pend = static_cast<std::uint8_t>((std::min)(31, up_att_));
		s.mh = static_cast<std::uint8_t>((std::min)(20, max_height()));
		s.meta = nnue_meta_;
		s.mcts_v = mcts_v;
		s.pol = pol;
		return s;
	}

	[[nodiscard]] double acc_base() const noexcept { return acc_eval_ / 100.0; }

	void export_sample(NNUEEngine& writer, float value_tgt, float policy_tgt, std::uint32_t group_id) const {
		std::uint16_t rows[20]{};
		for (int y = 0; y < 20; ++y) rows[y] = static_cast<std::uint16_t>(map_.row(y) & 0x3FFu);
		const auto nq = nnue_next();
		writer.write_sample(rows, nnue_piece(cur_), nnue_piece(hold_), nq.data(),
			b2b_ ? 1 : 0, static_cast<std::uint8_t>((std::min)(7, combo_)),
			static_cast<std::uint8_t>((std::min)(9, up_att_)),
			static_cast<std::uint8_t>((std::min)(19, max_height())), nnue_meta_,
			value_tgt, policy_tgt, group_id);
	}

private:
	struct Status {
		int attack = 0;
		int b2b = 0;
		int combo = 0;
		bool b2b_hit = false;
	};

	static int spin_of(const TetrisNode& land) noexcept {
		return (land.lastRotate && land.spin) ? (land.mini ? 1 : 2) : 0;
	}

	// 攻击规则与 TetrisGame::sendTrash 保持一致：
	//   T-Spin 单/双/三 = 2/4/6(+b2b)，mini 单 = 1(+b2b)；
	//   普通 1/2/3/4 消 = 0/1/2/4(+b2b)；PC +6；combo 查表。
	Status resolve_status(int pre_b2b, int pre_combo, int clear, int spin, bool pc) const noexcept {
		Status s{};
		s.combo = clear > 0 ? pre_combo + 1 : 0;
		const bool pre = pre_b2b > 0;
		s.b2b = pre_b2b;
		if (clear > 0) {
			int attack = 0;
			if (spin != 0) {
				switch (clear) {
				case 1: attack += (spin == 1 ? 1 : 2) + (pre ? 1 : 0); break;
				case 2: attack += 4 + (pre ? 1 : 0); break;
				case 3: attack += pre ? 8 : 6; break;
				default: break;
				}
				s.b2b_hit = pre;
			}
			else {
				static constexpr int kClears[5] = { 0, 0, 1, 2, 4 };
				attack += kClears[(std::min)(clear, 4)] + ((clear == 4 && pre) ? 1 : 0);
				s.b2b_hit = (clear == 4 && pre);
			}
			if (pc) {
				attack += 6;
			}
			static constexpr int kCombo[13] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, -1 };
			attack += kCombo[std::clamp(s.combo - 1, 0, 12)];
			s.attack = attack;
			if (clear == 4 || spin != 0) {
				s.b2b = pre_b2b + 1;
			}
			else {
				s.b2b = 0;
			}
		}
		return s;
	}


	void ensure_queue() {
		while (queue_.size() < 5) {
			queue_.push_back(draw());
		}
	}

	// 前 6 个已知块优先；之后按 7-bag 采样（近似“第 7 块之后未知”）。
	Piece draw() {
		if (known_i_ < known_.size()) {
			return known_[known_i_++];
		}
		if (bag_mask_ == 0u) {
			bag_mask_ = 0x7Fu;
		}
		int avail[7]{};
		int n = 0;
		for (int i = 0; i < 7; ++i) {
			if ((bag_mask_ & (1u << i)) != 0u) {
				avail[n++] = i;
			}
		}
		const int pick = avail[static_cast<std::size_t>(rng_() % static_cast<unsigned>(n))];
		bag_mask_ &= static_cast<std::uint8_t>(~(1u << pick));
		return piece_from_id(pick);
	}

	[[nodiscard]] std::array<Piece, 5> next5() const noexcept {
		std::array<Piece, 5> q{ Piece::None, Piece::None, Piece::None, Piece::None, Piece::None };
		for (std::size_t i = 0; i < queue_.size() && i < 5; ++i) {
			q[i] = queue_[i];
		}
		return q;
	}

	void apply_garbage(int n) {
		const int full = (1 << map_.width) - 1;
		for (int g = 0; g < n; ++g) {
			// 与参考实现一致：30% 概率换洞，否则沿用上一行洞位。
			if ((rng_() % 10ULL) < 3ULL) {
				last_gcol_ = static_cast<int>(rng_() % static_cast<unsigned>(map_.width));
			}
			for (int x = 0; x < map_.width; ++x) {
				if ((map_.data[x] >> (kVisibleH - 1)) & 1ULL) {
					top_out_ = true;
				}
			}
			map_.push_row(static_cast<std::uint64_t>(full & ~(1 << last_gcol_)));
		}
		if (max_height_of(Board::from(map_)) >= kVisibleH + 1) {
			dead_from_rise_ = true;
		}
	}

	void check_top_out() noexcept {
		if (!TetrisNode::spawn(cur_, &map_, dy_spawn_).check(map_)) {
			top_out_ = true;
		}
	}

	static int max_height_of(const Board& b) noexcept {
		return *std::max_element(b.heights.begin(), b.heights.end());
	}

	// 动作预览：只在棋盘视图上落子，不改真实状态，供 rollout 的启发式选择用。
	double quick_eval(const Action& act) const noexcept {
		Board nb = board_;
		nb.place(act.land);
		const int clear = nb.clear();
		const int spin = spin_of(act.land);
		const bool pc = (nb.count() == 0);
		const Status st = resolve_status(b2b_, combo_, clear, spin, pc);
		const int canceled = (std::min)(st.attack, up_att_);
		const int sent = st.attack - canceled;
		const int rem = up_att_ - canceled;
		const int imm_rise = (clear == 0 && rem > 0) ? (std::min)(8, rem) : 0;
		const int eff_mh = max_height_of(nb) + imm_rise;
		if (eff_mh >= kVisibleH) {
			return -99.0 - static_cast<double>(eff_mh - kVisibleH);
		}

		// 预览下一步的 hold / cur / next，让 T-Slot 与 PC 判断看到正确的未来。
		Piece nh = hold_, ncur = cur_;
		std::deque<Piece> nq = queue_;
		if (act.use_hold) {
			if (nh == Piece::None) {
				nh = cur_;
				nq.pop_front();          // 被放置的 next
				ncur = nq.front();       // 放置后的新当前块
				nq.pop_front();
			}
			else {
				std::swap(ncur, nh);     // ncur = 被放置的旧 hold
				ncur = nq.front();       // 放置后的新当前块
				nq.pop_front();
			}
		}
		else {
			ncur = nq.front();
			nq.pop_front();
		}
		std::array<Piece, 5> next_q{ Piece::None, Piece::None, Piece::None, Piece::None, Piece::None };
		for (std::size_t i = 0; i < nq.size() && i < 5; ++i) {
			next_q[i] = nq[i];
		}

		const double acc = acc_eval_ + evaluate_action(act.land, act.use_hold, clear,
			b2b_ > 0, st.b2b > 0, st.b2b_hit, st.combo, pc, canceled, sent, up_att_, eff_mh);
		return (acc + evaluate_board(nb, eff_mh, st.b2b > 0, st.combo, rem, nh, ncur, next_q, bag_mask_)) / 100.0;
	}

	TetrisMap map_;
	Board board_;
	Piece cur_ = Piece::None, hold_ = Piece::None;
	bool can_hold_ = true, top_out_ = false, dead_from_rise_ = false;
	const NNUEEngine* full_nnue_ = nullptr;
	NNUEAcc nnue_acc_{};
	std::array<std::uint16_t, 20> nnue_rows_{};
	std::uint8_t nnue_meta_ = 0;
	int dy_spawn_ = 0;
	std::vector<Piece> known_;
	std::size_t known_i_ = 0;
	std::deque<Piece> queue_;
	std::uint8_t bag_mask_ = 0x7Fu;
	FastRNG rng_;
	int up_att_ = 0;
	int b2b_ = 0, combo_ = 0;
	int last_gcol_ = 4;
	double acc_eval_ = 0.0;
	std::size_t pieces_ = 0, lines_ = 0;
	std::size_t total_attack_ = 0, total_sent_ = 0, total_canceled_ = 0;
	std::size_t t1_ = 0, t2_ = 0, t3_ = 0, t_mini_ = 0, tetrises_ = 0, pc_count_ = 0, b2b_hits_ = 0, mcmb_ = 0, max_attack_ = 0;
};

}  // namespace pw

// ============================================================================
//  PW-HBTS 树节点 / 搜索器
//
//  参考实现的 Node 只保存动作与统计，状态由 Env 沿选择路径逐步推进；
//  arena 用下标而不是指针，避免旧树的分配器与并发回收复杂度。
// ============================================================================
inline constexpr std::uint32_t kInvalidNode = (std::numeric_limits<std::uint32_t>::max)();

class TreeNode {
public:
	using Action = pw::TetrisEnv::Action;

	Action action{};
	std::uint32_t parent = kInvalidNode;
	int jm_player = 0, to_move = 0;
	std::size_t depth = 0, n = 0;
	pw::Belief<true> belief{};
	bool terminal = false;
	std::optional<double> solved;
	std::vector<Action> untried;
	std::vector<std::uint32_t> children;

	void reset() noexcept {
		action = Action{};
		parent = kInvalidNode;
		jm_player = to_move = 0;
		depth = n = 0;
		terminal = false;
		solved.reset();
		untried.clear();
		children.clear();
	}
};

export class TreeContext {
public:
	struct Config {
		std::size_t budget = 1600;
		std::size_t rollout_max_depth = 0;
		std::uint64_t seed = 20250501ULL;
		pw::Schedule schedule{};
	};

	struct ActionStats {
		pw::TetrisEnv::Action action;
		std::size_t visits = 0;
		pw::CredibleInterval ci{};
		std::optional<double> solved_for_mover;
		pw::Belief<true> belief{};
	};

	struct Result {
		bool found = false;
		pw::TetrisEnv::Action best{};
		std::vector<ActionStats> roots;
		std::size_t sims = 0;
		std::size_t expanded = 0;
		std::size_t max_depth = 0;
		std::size_t root_expanded = 0;
	};

	template <class ParallelFor>
	Result search(const pw::TetrisEnv& root_env, const Config& cfg, ParallelFor&& parallel_for,
		std::size_t workers, std::chrono::steady_clock::time_point deadline) {
		cfg_ = cfg;
		const std::size_t budget = (std::max)(std::size_t{ 1 }, cfg_.budget);
		const std::size_t nw = (workers > 1) ? (std::min)(workers, budget) : 1;
		while (workers_.size() < nw) {
			workers_.emplace_back(cfg_, cfg_.seed ^ (0x9E3779B97F4A7C15ULL * (workers_.size() + 1)));
		}
		// 配置属性可能在两次搜索之间被改写：同步到已有 worker 并重置随机序列，
		// 保证 search_seed / pw_coef / n0_max 真正生效且结果可复现。
		for (std::size_t i = 0; i < nw; ++i) {
			workers_[i].cfg = cfg_;
			workers_[i].rng.reseed(cfg_.seed ^ (0x9E3779B97F4A7C15ULL * (i + 1)));
		}
		if (nw > 1) {
			parallel_for(nw, [&](std::size_t i) {
				const std::size_t part = budget / nw + (i < budget % nw ? 1 : 0);
				workers_[i].run(root_env, part, deadline);
			});
		}
		else {
			workers_[0].run(root_env, budget, deadline);
		}

		Result result{};
		std::size_t sum_visits = 0;
		for (std::size_t w = 0; w < nw; ++w) {
			result.max_depth = (std::max)(result.max_depth, workers_[w].max_depth);
			result.expanded += workers_[w].used;
			result.root_expanded = (std::max)(result.root_expanded, workers_[w].root_expanded);
			for (const auto& st : workers_[w].stats) {
				sum_visits += st.visits;
				auto it = std::find_if(result.roots.begin(), result.roots.end(),
					[&](const ActionStats& x) { return x.action == st.action; });
				if (it == result.roots.end()) {
					result.roots.push_back(st);
				}
				else {
					it->visits += st.visits;
					it->belief.merge_obs(st.belief);
				}
			}
		}
		for (auto& st : result.roots) {
			st.ci = st.belief.ci95();
		}
		result.sims = sum_visits;

		if (!result.roots.empty()) {
			// C8：连续回报用最小访问门限的 LCB 消偏，避免“少访高估”抢走首步。
			const std::size_t min_rel = (std::max)(std::size_t{ 8 }, sum_visits / 12);
			std::sort(result.roots.begin(), result.roots.end(), [&](const ActionStats& a, const ActionStats& b) {
				const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
				if (ra != rb) {
					return ra;
				}
				if (ra && rb) {
					const double la = a.ci.mean - 0.5 * a.ci.std_dev;
					const double lb = b.ci.mean - 0.5 * b.ci.std_dev;
					if (std::abs(la - lb) > 1e-9) {
						return la > lb;
					}
				}
				return a.visits > b.visits;
			});
			result.found = true;
			result.best = result.roots.front().action;
		}
		return result;
	}

private:
	struct Worker {
		Config cfg;
		pw::FastRNG rng;
		std::vector<TreeNode> arena;
		std::size_t used = 0, max_depth = 0, root_expanded = 0;
		std::vector<pw::TetrisEnv::Action> s_legal, s_untried;
		std::vector<std::uint32_t> s_children;
		std::vector<ActionStats> stats;

		Worker(Config c, std::uint64_t seed) : cfg(c), rng(seed) {
			s_legal.reserve(96);
			s_untried.reserve(96);
			s_children.reserve(96);
		}

		std::uint32_t alloc() {
			const auto id = static_cast<std::uint32_t>(used++);
			arena[id].reset();
			return id;
		}

		double anchor(const TreeNode& u, int mover) const noexcept {
			const double m = u.belief.mean();
			return (mover == u.jm_player) ? m : (1.0 - m);
		}

		std::uint32_t expand(std::uint32_t pid, pw::TetrisEnv& env,
			pw::TetrisEnv::Action act, double amu, double p) {
			const int mv = env.current_player();
			env.step(act);
			const std::uint32_t cid = alloc();
			TreeNode& ch = arena[cid];
			ch.action = act;
			ch.parent = pid;
			ch.jm_player = mv;
			ch.to_move = env.current_player();
			ch.depth = arena[pid].depth + 1;
			ch.belief.init_child(amu, cfg.schedule.n0_child(p, arena[pid].n), arena[pid].belief.var_scale());
			arena[pid].children.push_back(cid);
			return cid;
		}

		pw::TetrisEnv::Action pick_untried(const pw::TetrisEnv& env,
			std::vector<pw::TetrisEnv::Action>& pool) const {
			return env.pick_best_heuristic(pool);
		}

		std::uint32_t select(std::uint32_t rid, pw::TetrisEnv& env, double p, double tau) {
			std::uint32_t cur_id = rid;
			while (!arena[cur_id].terminal) {
				if (env.is_terminal()) {
					return cur_id;
				}
				s_legal.clear();
				env.fill_legal_actions(s_legal);
				if (s_legal.empty()) {
					return cur_id;
				}

				s_children.clear();
				s_untried.clear();
				std::size_t lv = 0;
				std::array<std::uint64_t, 2> seen{};
				std::uint8_t piece_mask = 0;
				for (const auto& a : s_legal) {
					const int id = pw::piece_id(a.land.type);
					if (id >= 0) {
						piece_mask |= static_cast<std::uint8_t>(1u << id);
					}
				}
				// C11：随机环境下动作集合会随采样变化，按“当前合法集合”做动态匹配。
				for (std::uint32_t cid : arena[cur_id].children) {
					const auto& ca = arena[cid].action;
					const int id = pw::piece_id(ca.land.type);
					if (id < 0 || (piece_mask & (1u << id)) == 0u) {
						continue;
					}
					for (std::size_t k = 0; k < s_legal.size(); ++k) {
						if (s_legal[k] == ca) {
							s_children.push_back(cid);
							lv += arena[cid].n;
							if (k < 128) {
								seen[k >> 6] |= (1ULL << (k & 63U));
							}
							break;
						}
					}
				}
				for (std::size_t k = 0; k < s_legal.size(); ++k) {
					if (k < 128) {
						if ((seen[k >> 6] & (1ULL << (k & 63U))) == 0ULL) {
							s_untried.push_back(s_legal[k]);
						}
					}
					else if (std::none_of(s_children.begin(), s_children.end(),
						[&](std::uint32_t cid) { return arena[cid].action == s_legal[k]; })) {
						s_untried.push_back(s_legal[k]);
					}
				}

				const double amu = anchor(arena[cur_id], env.current_player());
				if (s_children.empty()) {
					return expand(cur_id, env, pick_untried(env, s_untried), amu, p);
				}
				const bool can_exp = !s_untried.empty() && s_children.size() < cfg.schedule.pw_limit(lv);

				// C10：anytime ε(n) = c/sqrt(n+1) 的随机探索底线。
				if (rng.u01() < cfg.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
					if (can_exp) {
						return expand(cur_id, env, pick_untried(env, s_untried), amu, p);
					}
					const std::uint32_t rc = s_children[static_cast<std::size_t>(rng() % s_children.size())];
					env.step(arena[rc].action);
					cur_id = rc;
					continue;
				}

				// C3 + C5：汤普森采样 + λ 向父均值收缩。
				const double kap = cfg.schedule.kappa(p, lv);
				std::uint32_t best = kInvalidNode;
				double best_score = -1e30;
				for (std::uint32_t cid : s_children) {
					const TreeNode& ch = arena[cid];
					const double lam = ch.n / (ch.n + kap);
					const double sc = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
					if (sc > best_score) {
						best_score = sc;
						best = cid;
					}
				}
				// C7：Virtual Meta-Arm，用“未尝试虚拟臂”与已展开最优臂竞争。
				if (can_exp) {
					pw::Belief<true> meta;
					meta.init_child(amu, cfg.schedule.n0_meta(p), arena[cur_id].belief.var_scale());
					const double meta_score = (1.0 / (1.0 + kap)) * meta.sample(rng, 1.0)
						+ (1.0 - 1.0 / (1.0 + kap)) * amu;
					if (meta_score > best_score) {
						return expand(cur_id, env, pick_untried(env, s_untried), amu, p);
					}
				}
				env.step(arena[best].action);
				cur_id = best;
			}
			return cur_id;
		}

		void run(const pw::TetrisEnv& root_env, std::size_t budget,
			std::chrono::steady_clock::time_point deadline) {
			if (arena.size() < budget + 2) {
				arena.resize(budget + 2);
			}
			used = 0;
			max_depth = 0;
			const std::uint32_t rid = alloc();
			TreeNode& rt = arena[rid];
			rt.to_move = root_env.current_player();
			rt.jm_player = 0;
			rt.belief.init_root();
			rt.terminal = root_env.is_terminal();

			for (std::size_t t = 0; t < budget; ++t) {
				if (t > 0 && (t & 15U) == 0U && std::chrono::steady_clock::now() >= deadline) {
					break;
				}
				const double p = (budget <= 1) ? 0.0
					: std::clamp(double(t) / double(budget), 0.0, 1.0 - 1e-6);
				pw::TetrisEnv sim = root_env;
				sim.set_seed(rng());
				const std::uint32_t lid = select(rid, sim, p, cfg.schedule.tau(p));
				max_depth = (std::max)(max_depth, arena[lid].depth);

				for (std::size_t s = 0; !sim.is_terminal() && s < cfg.rollout_max_depth; ++s) {
					sim.step(sim.rollout_action(rng));
				}
				const double r0 = sim.evaluate_p0();
				for (std::uint32_t cid = lid; cid != kInvalidNode; cid = arena[cid].parent) {
					TreeNode& u = arena[cid];
					u.belief.update(r0);
					u.n += 1;
				}
			}

			root_expanded = arena[rid].children.size();
			stats.clear();
			for (std::uint32_t cid : arena[rid].children) {
				const TreeNode& ch = arena[cid];
				stats.push_back(ActionStats{ ch.action, ch.n, ch.belief.ci95(), std::nullopt, ch.belief });
			}
			pw::detail::flush_tt_stats();
		}
	};

	Config cfg_{};
	std::vector<Worker> workers_;
};

// ============================================================================
//  TetrisDelegator —— 对外调度器（run / suggest / 配置属性）
// ============================================================================
export class TetrisDelegator {
public:
	struct GameState {
		int dySpawn;
		int upAtt;
		type_all_t<std::vector<Piece>> bag;
		type_all_t<TetrisNode> cur;
		type_all_t<TetrisMap> field;
		bool canHold;
		Piece hold;
		bool b2b;
		std::size_t combo;
		bool path_sd;

		GameState& operator=(const GameState& p) {
			dySpawn = p.dySpawn;
			upAtt = p.upAtt;
			bag = p.bag;
			cur = p.cur;
			field = p.field;
			canHold = p.canHold;
			hold = p.hold;
			b2b = p.b2b;
			combo = p.combo;
			path_sd = p.path_sd;
			return *this;
		}
	};

	struct OutInfo {
		std::optional<TetrisNode> migrate;
		std::optional<TetrisNode> landpoint;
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
	std::size_t search_sims_ = 0, search_expanded_ = 0;
	std::size_t search_root_ = 0;
	int search_depth_ = 0;

public:
	common::Property<unsigned int&> thread_num;
	common::Property<std::size_t&> search_budget;
	common::Property<std::size_t&> rollout_depth;
	common::Property<unsigned int&> search_seed;
	common::Property<double&> pw_coef;
	common::Property<double&> n0_max;
	common::Property<const NNUEEngine*&> nnue;

private:
	void bind_properties() {
		thread_num = common::Property<unsigned int&>{
			[this] { return cfg.thread_num; },
			[this](const unsigned int& v) {
				cfg.thread_num = v == 0u ? 1u : v;
				thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
			}
		};
		search_budget = common::Property<std::size_t&>{
			[this] { return cfg.search_budget; },
			[this](const std::size_t& v) { cfg.search_budget = v == 0u ? 1u : v; }
		};
		rollout_depth = common::Property<std::size_t&>{
			[this] { return cfg.rollout_depth; },
			[this](const std::size_t& v) { cfg.rollout_depth = v; }
		};
		search_seed = common::Property<unsigned int&>{
			[this] { return cfg.search_seed; },
			[this](const unsigned int& v) { cfg.search_seed = v; }
		};
		pw_coef = common::Property<double&>{
			[this] { return cfg.pw_coef; },
			[this](const double& v) { cfg.pw_coef = v <= 0.0 ? 1.0 : v; }
		};
		n0_max = common::Property<double&>{
			[this] { return cfg.n0_max; },
			[this](const double& v) { cfg.n0_max = v < 1.0 ? 1.0 : v; }
		};
		nnue = common::Property<const NNUEEngine*&>{
			[this]() -> const NNUEEngine*& { return cfg.nnue; },
			[this](const NNUEEngine* const& v) { cfg.nnue = v; }
		};
	}

	template <class F>
	void parallel_for(std::size_t n, F&& body) {
		if (n == 0) {
			return;
		}
		const std::size_t workers = (std::min)(static_cast<std::size_t>(cfg.thread_num), n);
		if (workers <= 1 || !thread_pool) {
			for (std::size_t i = 0; i < n; ++i) {
				body(i);
			}
			return;
		}
		std::vector<std::future<void>> pending;
		pending.reserve(workers);
		for (std::size_t w = 0; w < workers; ++w) {
			const std::size_t begin = n * w / workers;
			const std::size_t end = n * (w + 1) / workers;
			pending.push_back(thread_pool->enqueue([&body, begin, end]() {
				for (std::size_t i = begin; i < end; ++i) {
					body(i);
				}
				}));
		}
		for (auto& f : pending) {
			f.get();
		}
	}

public:
	explicit TetrisDelegator(const Config& _cfg) : cfg(_cfg) {
		if (cfg.thread_num == 0u) {
			cfg.thread_num = 1u;
		}
		thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
		bind_properties();
	}

	TetrisDelegator() noexcept = delete;
	TetrisDelegator(const TetrisDelegator&) noexcept = delete;
	TetrisDelegator& operator=(const TetrisDelegator& p) noexcept = delete;

	TetrisDelegator(TetrisDelegator&& p) noexcept
		: cfg(p.cfg),
		thread_pool(std::move(p.thread_pool)),
		searcher(std::move(p.searcher)),
		best_land_(std::move(p.best_land_)),
		best_is_hold_(p.best_is_hold_),
		root_actions_(std::move(p.root_actions_)),
		search_info_(std::move(p.search_info_)),
		search_sims_(p.search_sims_),
		search_root_(p.search_root_),
		search_depth_(p.search_depth_) {
		if (!thread_pool) {
			thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
		}
		bind_properties();
	}

	TetrisDelegator& operator=(TetrisDelegator&& p) noexcept {
		cfg = p.cfg;
		thread_pool = std::move(p.thread_pool);
		searcher = std::move(p.searcher);
		best_land_ = std::move(p.best_land_);
		best_is_hold_ = p.best_is_hold_;
		root_actions_ = std::move(p.root_actions_);
		search_info_ = std::move(p.search_info_);
		search_sims_ = p.search_sims_;
		search_root_ = p.search_root_;
		search_depth_ = p.search_depth_;
		if (!thread_pool) {
			thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
		}
		bind_properties();
		return *this;
	}

	static TetrisDelegator launch(const Config& cfg = { .thread_num = 1u }) {
		return TetrisDelegator{ cfg };
	}

	void run(const GameState& state, int limitTime, bool = false) {
		const TetrisMap& field = state.field();
		const TetrisNode& start = state.cur();
		std::vector<Piece> known(state.bag().begin(), state.bag().end());
		if (known.size() > 6) {
			known.resize(6);
		}

		pw::TetrisEnv env(field, start.type, state.hold, state.canHold, std::move(known),
			state.upAtt, state.b2b ? 1 : 0, static_cast<int>(state.combo),
			state.dySpawn, cfg.search_seed, cfg.nnue);

		TreeContext::Config sc{};
		sc.budget = cfg.search_budget;
		sc.rollout_max_depth = cfg.rollout_depth;
		sc.seed = cfg.search_seed;
		sc.schedule.pw_coef = cfg.pw_coef;
		sc.schedule.n0_max = cfg.n0_max;

		const auto t0 = std::chrono::steady_clock::now();
		const auto deadline = t0 + std::chrono::milliseconds((std::max)(0, limitTime));
		auto result = searcher.search(env, sc,
			[this](std::size_t n, auto&& body) { parallel_for(n, body); },
			cfg.thread_num, deadline);
		const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - t0).count();

		best_land_.reset();
		best_is_hold_ = false;
		root_actions_.clear();
		if (result.found) {
			best_land_ = result.best.land;
			best_is_hold_ = result.best.use_hold;
			root_actions_.reserve(result.roots.size());
			for (const auto& st : result.roots) {
				root_actions_.emplace_back(st.action.land, st.action.use_hold);
			}
		}
		search_sims_ = result.sims;
		search_expanded_ = result.expanded;
		search_root_ = result.root_expanded;
		search_depth_ = static_cast<int>(result.max_depth);
		search_info_ = std::format("hbts sims={} expanded={} root={} depth={} t={}ms",
			result.sims, result.expanded, result.root_expanded, result.max_depth, elapsed);
	}

	[[nodiscard]] std::size_t last_root_actions() const noexcept { return root_actions_.size(); }
	[[nodiscard]] std::size_t last_sims() const noexcept { return search_sims_; }
	[[nodiscard]] std::size_t last_expanded() const noexcept { return search_expanded_; }

	std::optional<std::vector<Oper>> suggest(const GameState& state, OutInfo& out_info) {
		auto& [dySpawn, upAtt, bag, cur, field, canHold, hold, b2b, combo, path_sd] = state;
		auto& [migrate, landpoint, info, nodeCounts, candidates, pathCost] = out_info;

		std::optional<TetrisNode> best_node = std::nullopt;
		bool ishold = false;
		candidates.clear();
		if (best_land_) {
			best_node = *best_land_;
			ishold = best_is_hold_;
			candidates.reserve(root_actions_.size());
			for (auto& [land, use_hold] : root_actions_) {
				candidates.emplace_back(land, use_hold);
			}
		}
		if (!best_node) {
			landpoint = std::nullopt;
			nodeCounts = search_expanded_;
			info = search_info_;
			return std::nullopt;
		}

		std::optional<std::vector<Oper>> path = std::nullopt;
		if (!ishold) {
			migrate = cur;
			landpoint = *best_node;
			path = Search::make_path(cur, *best_node, field, path_sd);
		}
		else {
			auto holdNode = TetrisNode::spawn(hold != Piece::None ? hold : bag()[0], &field(), dySpawn);
			migrate = holdNode;
			landpoint = *best_node;
			path = Search::make_path(holdNode, *best_node, field, path_sd);
			if (path) {
				path->insert(path->begin(), Oper::Hold);
			}
			else {
				path = std::vector<Oper>{ Oper::Hold, Oper::HardDrop };
			}
		}

		nodeCounts = search_expanded_;
		info = search_info_;
		return path;
	}
};
