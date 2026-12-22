// ============================================================================
//  Tetris:Core —— 搜索 / 评估 / 树 / 调度器
//
//  规则：本文件是模块分区接口单元，文件名保持 .h。
//  只导入需要的模块：基础分区、元编程、容器、同步、线程池、pdqsort、控制台。
// ============================================================================
export module Tetris:Core;

export import std;
import :Base;
import traits;
import tool.bitwise;
import tool.containers;
import tool.sync;
import tool.stack;
import pdqsort;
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
		filterLookUp<TetrisNodeMoveEx> checked(map);
		std::size_t amount = 0, cals = 0;

		if (first.y - map.roof >= 4) {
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
			if constexpr (index == 1) {
				if (lastRotate == true) {
					if (auto it = checked.get(target)) {
						queue[it->index].lastRotate = true;
					}
				}
			}
			if (fastMode && i > cals && target.open(map))
				return;
			if (!checked.contain(target)) {
				target.lastRotate = lastRotate;
				checked.set(target, amount, moves, false);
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
				if (auto next = TetrisNode::shift(cur, map, 0, -cur.getDrop(map))) { // Softdrop to bottom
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

export template<class TreeContext>
struct Evaluator {
	std::array<int, 12> combo_table = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };
	std::array<int, 5> clears = { 0, 0, 1, 2, 4 };
	TreeContext* context = nullptr;

	struct Reward {
		double value;
		int attack;
	};

	struct ValueEx;
	struct Value {
		template<class T>
		using match_type = std::enable_if_t<std::is_same_v<T, ValueEx>, ValueEx>;

		double value;
		int spike;

		static Value lowest() {
			return {
				std::numeric_limits<double>::lowest(),
				std::numeric_limits<int>::lowest()
			};
		}

		Value operator+(const Value& rhs) {
			return Value{
				value + rhs.value,
				spike + rhs.spike
			};
		}

		Value operator-(const Value& rhs) {
			return Value{
				value - rhs.value,
				spike - rhs.spike
			};
		}

		Value operator+(const Reward& rhs) {
			return Value{
				value + rhs.value,
				rhs.attack == -1 ? 0 : spike + rhs.attack
			};
		}

		Value& operator+=(const Reward& rhs) {
			value = value + rhs.value;
			spike = rhs.attack == -1 ? 0 : spike + rhs.attack;
			return *this;
		}

		bool operator!=(const Value& rhs) {
			return value != rhs.value || spike != rhs.spike;
		}

		void improve(const Value& new_result) {
			value = std::max(value, new_result.value);
			spike = std::max(spike, new_result.spike);
		}

		template<class T>
		operator T () {
			match_type<T> eval{};
			eval.spike = spike;
			eval.value = value;
			return eval;
		}
	};

	struct ValueEx : Value {
		double potential = 0.0;   // 节点自身静态势能基准 Phi(s) 【核心计算操作数】
		double q_reward = 0.0;    // DQN 累积折现动作奖励 sum gamma^t R_t
		double v_terminal = 0.0;  // 终态盘面健康度 Critic (gamma^D Phi_D)

		bool operator!=(const ValueEx& rhs) {
			return this->value != rhs.value || this->spike != rhs.spike /* || this->spike_value != rhs.spike_value*/;
		}

	};

	struct BoardWeights {
#define Factor * 6 //3
		/*
		double height[3] = {-10.4699 Factor, 0 Factor, 0 Factor};
		double holes = 0 Factor;
		double hole_lines = -23.3727 Factor;
		double cells_coveredness = -6.11707 Factor;
		double row_transition = -7.52108 Factor;
		double col_transition = -8.00883 Factor;
		double well_depth = -12.1257 Factor;
		double hole_depth = -4.91563 Factor;
		*/

		double height[3] = { -9.37017 Factor, 0 Factor, 0 Factor };
		double holes = 0 Factor;
		double hole_lines = -22.5436 Factor;
		double cells_coveredness = -15.8851 Factor;
		double row_transition = -11.7652 Factor;
		double col_transition = -12.645 Factor;
		double well_depth = -19.8315 Factor;
		double hole_depth = -14.8497 Factor;

#undef Factor
		double tslot[4] = { 50, 240, 480, 960 };

		static auto default_args() {
			BoardWeights p{
				.height = {-50, -50, -50},
				.holes = -50,
				.hole_lines = -50,
				.cells_coveredness = -50,
				.row_transition = -50,
				.col_transition = -50,
				.well_depth = -50,
				.hole_depth = -50,
				.tslot = {50, 50, 50, 50}
			};
			return p;
		}

		template<class T>
		static BoardWeights& from_vecparms(BoardWeights& weight, T& p) {
			weight.height[0] = p[0];
			weight.height[1] = p[1];
			weight.height[2] = p[2];
			weight.holes = p[3];
			weight.hole_lines = p[4];
			weight.cells_coveredness = p[5];
			weight.row_transition = p[6];
			weight.col_transition = p[7];
			weight.well_depth = p[8];
			weight.hole_depth = p[9];
			return weight;
		}


		static std::tuple<std::string_view, std::string_view> vecparms_desccription(int index) {
			static std::array description{
				std::tuple{"double height[3] = {", ", "},
				std::tuple{ "", ", " },
				std::tuple{ "", "};\n" },
				std::tuple{ "double holes = " , ";\n" },
				std::tuple{ "double hole_lines = " , ";\n" },
				std::tuple{ "double cells_coveredness = ", ";\n" },
				std::tuple{ "double row_transition = ", ";\n" },
				std::tuple{ "double col_transition = ", ";\n" },
				std::tuple{ "double well_depth = ",";\n" },
				std::tuple{ "double hole_depth = ",";\n" }
			};
			if (index < 0 || index >= description.size())
				return { "","" };
			return description[index];
		}

		BoardWeights backup() {
			return BoardWeights{
			.height = {-12, 0, 0},
			.holes = -16,
			.hole_lines = -48,
			.cells_coveredness = -16,
			.row_transition = -16,
			.col_transition = -16,
			.well_depth = -16,
			.hole_depth = -16,
			};

			/*
			clear: 11071811  parms:
			[
			  double height[3] = {-10.4699, 0, 0};
			  double holes = 0;
			  double hole_lines = -23.3727;
			  double cells_coveredness = -6.11707;
			  double row_transition = -7.52108;
			  double col_transition = -8.00883;
			  double well_depth = -12.1257;
			  double hole_depth = -4.91563;
			]
			*/

			/*
			clear: 23412091	 parms:
			[
			  double height[3] = {-9.37017, 0, 0};
			  double holes = 0;
			  double hole_lines = -22.5436;
			  double cells_coveredness = -15.8851;
			  double row_transition = -11.7652;
			  double col_transition = -12.645;
			  double well_depth = -19.8315;
			  double hole_depth = -14.8497;
			]
			*/
		}


	}board_weights;

	struct PlacementWeights {
		double b2b_clear = 500;
		double clear1 = 0; //-400;
		double clear2 = 0; //-375;
		double clear3 = 0; //-350;
		double clear4 = 240; //360;
		double tspin1 = 180; //120;
		double tspin2 = 640;
		double tspin3 = 910;
		double mini_tspin = -120;
		double perfect_clear = 1200;
		double combo_garbage = 140; //230;
		double spike = 0; //100;
		//
		double back_to_back = 500;
		double wasted_t = -350;
		double jeopardy = -300;// -300;
		double soft_drop = -20;

		static auto default_args() {
			PlacementWeights p{
				.b2b_clear = 50,
				.clear1 = 50,
				.clear2 = 50,
				.clear3 = 50,
				.clear4 = 50,
				.tspin1 = 50,
				.tspin2 = 50,
				.tspin3 = 50,
				.mini_tspin = 50,
				.perfect_clear = 250,
				.combo_garbage = 50,
				.spike = 50,
				.back_to_back = 50,
				.wasted_t = -50,
				.jeopardy = -50,
				.soft_drop = -5
			};

			return p;
		}

	} placement_weights;

	struct Result {
		int clear = 0;
		int combo = 0;
		bool b2b = false;
		int attack = 0;
		int alive = 1;
		int max_attack = 0;
		TSpinType tspin = TSpinType::None;
	};

	struct Evaluation {
		Value eval;
		Reward reward;
	};

	Evaluator(TreeContext* _ctx) :context(_ctx) {}

	double get_spike_factor() {
		return placement_weights.spike;
	}

	std::optional<TetrisNode> tslot_tsd(const TetrisMap& map) {
		for (auto x = 0; x < map.width - 2; x++) {
			const auto h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
			if (h1 <= h2 - 1 && map(x, h2) && !map(x, h2 + 1) && map(x, h2 + 2)) {
				return std::make_optional<TetrisNode>(Piece::T, x, h2, 2);
			}
		}
		for (auto x = 0; x < map.width - 2; x++) {
			const auto h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
			if (h1 <= h0 - 1 && map(x + 2, h0) && !map(x + 2, h0 + 1) && map(x + 2, h0 + 2)) {
				return std::make_optional<TetrisNode>(Piece::T, x, h0, 2);
			}
		}
		return std::nullopt;
	}

	std::optional<TetrisNode> tslot_tst(const TetrisMap& map) {
		for (auto x = 0; x < map.width - 2; x++) {
			const auto h0 = map.top[x] - 1, h1 = map.top[x + 1] - 1, h2 = map.top[x + 2] - 1;
			if (h0 <= h1 && h1 < h2) {
				if (map(x - 1, h1 + 1) == map(x - 1, h1 + 2) &&
					!map(x + 1, h1 - 1) &&
					!map(x + 2, h1) && !map(x + 2, h1 - 1) && !map(x + 2, h1 - 2) && !map(x + 2, h1 + 1) && map(x + 2, h1 + 2)
					) {
					return std::make_optional<TetrisNode>(Piece::T, x + 1, h1 - 2, 3);
				}
			}
			else if (h2 <= h1 && h1 < h0) {
				if (map(x + 3, h1 + 1) == map(x + 3, h1 + 2) &&
					!map(x + 1, h1 - 1) &&
					!map(x, h1) && !map(x, h1 - 1) && !map(x, h1 - 2) && !map(x, h1 + 1) && map(x, h1 + 2)
					) {
					return std::make_optional<TetrisNode>(Piece::T, x - 1, h1 - 2, 1);
				}
			}
		}
		return std::nullopt;
	}

	std::optional<TetrisNode> cave_tslot(const TetrisMap& map, const TetrisNode& piece) {
		auto node = piece.drop(map);
		auto x = node.x, y = node.y;
		if (node.rs == 1) {
			if (!map(x, y + 1) && map(x, y) && map(x, y + 2) && map(x + 2, y)) {
				return std::make_optional<TetrisNode>(Piece::T, x, y, 2);
			}
			else if (
				!map(x + 2, y) && !map(x + 3, y) && !map(x + 2, y - 1) &&
				map(x, y + 1) && map(x + 3, y + 1) && map(x + 1, y - 1) && map(x + 3, y - 1)
				) {
				return std::make_optional<TetrisNode>(Piece::T, x + 1, y - 1, 2);
			}
		}
		else if (node.rs == 3) {
			if (!map(x + 2, y + 1) && map(x, y) && map(x + 2, y + 2) && map(x + 2, y)) {
				return std::make_optional<TetrisNode>(Piece::T, x, y, 2);
			}
			else if (
				!map(x, y) && !map(x - 1, y) && !map(x, y - 1) &&
				map(x - 1, y + 1) && map(x - 1, y - 1) && map(x + 1, y - 1) && map(x + 2, y + 1)
				) {
				return std::make_optional<TetrisNode>(Piece::T, x - 1, y - 1, 2);
			}
		}
		return std::nullopt;
	};

	int getComboAtt(int combo) {
		const auto& comboCfg = combo_table;
		return comboCfg[std::min(comboCfg.size() - 1, static_cast<std::size_t>(std::max(0, combo)))];
	}

	int first_combo_accumulate_greater() {
		static int ret = [&]() {
			int i = 0, acc = 0;
			for (; i < combo_table.size() && acc < 6; i++) {
				acc += combo_table[i];
			}
			return i;
			}();
		return ret;
	}

	Result get(const Result& status, TetrisNode& lp, const TetrisMap& map, int clear, Piece next_node, int upAtt) {
		auto result = status;
		auto safe = getSafe(map, next_node);
		result.clear = clear;
		result.attack = 0;
		//get TSpinType
		if (lp.type == Piece::T && clear > 0 && lp.lastRotate) {
			lp.typeTSpin = lp.spin ? (clear == 1 && lp.mini ? TSpinType::TSpinMini : TSpinType::TSpin) : TSpinType::None;
		}
		result.tspin = lp.typeTSpin;
		result.b2b = (status.b2b && result.clear == 0) || result.clear == 4 || (result.clear != 0 && result.tspin != TSpinType::None);
		result.combo = result.clear > 0 ? result.combo + 1 : 0;
		bool b2b = result.b2b && status.b2b;
		if (result.clear) {
			switch (result.tspin) {
			case TSpinType::None:
				result.attack += clears[clear] + (clear == 4 ? b2b : 0); break;
			default:
				result.attack += clear * 2 - (result.tspin == TSpinType::TSpinMini) + b2b * (clear == 3 ? 2 : 1); break;
			}
			result.attack += getComboAtt(result.combo - 1);
			if (map.count == 0)
				result.attack += 6;
		}
		else
			result.max_attack = 0;
		result.max_attack = std::max(result.max_attack, result.attack);
		auto map_rise = result.clear > 0 ? 0 : upAtt;
		result.alive = safe < 0 ? 0 : (safe - map_rise <= 0 ? -1 : 1);
		return result;
	}

	Evaluation evalute(const TetrisNode& node, TetrisMap& _map, Piece hold, std::vector<Piece>* nexts,
		int index, int needSd, Result& status, Result& prev_status, int upAtt, int erase_piece) {

		TetrisMap* map_ptr = &_map;
		double transient_eval = 0, acc_eval = 0;

		transient_eval += (status.clear == 0 && upAtt > 0 && status.alive == -1) ? std::numeric_limits<double>::lowest() / 1e290 : 0;

		auto highest_point = _map.roof;
		transient_eval += board_weights.height[0] * highest_point;
		transient_eval += board_weights.height[1] * bitwise::max(highest_point - 10, 0);
		transient_eval += board_weights.height[2] * bitwise::max(highest_point - 15, 0);

		auto ts = std::max<int>(std::count(nexts->begin() + index, nexts->end(), Piece::T) + static_cast<int>(hold == Piece::T), 1);
		//ts -= static_cast<int>(node.type == Piece::T);

		/*if (_map.roof >= 15)
			ts = 0;*/

		if (ts > 0)
			map_ptr = new TetrisMap(_map);

		auto& map = *map_ptr;


		auto sigmoid = [](double x) -> double {
			return 1. / (1. + std::exp(-x));
			};


#ifndef CLASSIC
		for (auto i = 0; i < ts; i++) {
			auto lines = -1;
			std::optional<TetrisNode> piece;
			if (piece = tslot_tsd(map)) {
				lines = piece->fillRows(map, piece->x, piece->y, piece->rs);
			}
			else if (piece = tslot_tst(map)) {
				auto piece_cave = cave_tslot(map, *piece);
				if (piece_cave) {
					piece = piece_cave;
					lines = piece->fillRows(map, piece->x, piece->y, piece->rs);
				}
				else if (
					map(piece->x, piece->y) +
					map(piece->x, piece->y + 2) +
					map(piece->x + 2, piece->y) +
					map(piece->x + 2, piece->y + 2) >= 3
					&& !piece->check(map, piece->x, piece->y - 1)) {
					if (auto imperial = *piece; (imperial.rs ^= 2, true) && imperial.check(map) && imperial.getDrop(map) == 0) {
						piece = imperial;
					}
					lines = piece->fillRows(map, piece->x, piece->y, piece->rs);
				}
				else {
					piece = std::nullopt;
				}
			}
			else {
				break;
			}

			auto sign = 1;// 1 - 2 * (/*context->root->get_props()*/prev_status.b2b && !status.b2b);
			switch (lines)
			{
			case 0: [[fallthrough]];
			case 1:
				transient_eval += sign * board_weights.tslot[lines];
				goto detect_tspine_out;
			case 2: [[fallthrough]];
			case 3:
				transient_eval += sign * board_weights.tslot[lines];
				piece->attach(map);
				break;
			default:
				goto detect_tspine_out;
			}
		}
	detect_tspine_out:
#endif

		if (board_weights.well_depth != 0 || board_weights.hole_depth != 0) { //wells
			auto well_depth = 0, hole_depth = 0;
#define macro_row_bit(v, mask) (((2 << map.width) + 1 | (v) << 1) >> x & mask)
			for (auto x = 0; x < map.width; x++)
				for (auto y = map.roof - 1, cy = map.top[x]; y >= 0; y--) {
					auto c = 0, cu = 0, bits = 0;
					for (auto y1 = y; y1 >= 0; y1--) {
						if (y1 >= cy && macro_row_bit(map[y1], 7) == 5) {
							cu++;
							y--;
						}
						else if (y1 < cy && macro_row_bit(map[y1], 3) >> 1 == 0) {
							c++;
							y--;
						}
						else
							break;
					}
					well_depth += cu;
					hole_depth += c;
				}
#undef marco_row_bit
			transient_eval += board_weights.well_depth * well_depth;
			transient_eval += board_weights.hole_depth * hole_depth;
		}

		/*if (board_weights.bumpiness != 0) {
			auto bumpiness = 0;
			for (auto x = 0; x + 1 < map.width; x++) {
				 auto sq = std::abs(map.top[x] - map.top[x + 1]);
				 bumpiness += sq;
			}
			transient_eval += board_weights.bumpiness * bumpiness;
		}*/

		if (board_weights.row_transition != 0 || board_weights.col_transition != 0)
		{
			int row_trans = 0, col_trans = 0, row_bits = (1 << map.width) - 1;
#define macro_side_fill(v) (v | (1 << map.width - 1))
			for (int y = map.roof - 1; y >= 0; y--) {
				row_trans += BitCount(macro_side_fill(map[y]) ^ macro_side_fill(map[y] >> 1));
				col_trans += BitCount(map[y] ^ map[bitwise::min(y + 1, map.height - 1)]);
				row_trans += ~map(0, y) & 1;
				row_trans += ~map(map.width - 1, y) & 1;
			}
			col_trans += map.roof == map.height ? BitCount(map[map.height - 1] ^ row_bits) : map.width;
			col_trans += BitCount(map[0] ^ row_bits);
			row_trans += 2 * (map.height - map.roof);
#undef marco_side_fill
			transient_eval += board_weights.row_transition * row_trans;
			transient_eval += board_weights.col_transition * col_trans;
		}

		double covered = 0;
		{ //holes
			auto get_coveredcells_on = [&map](int hole_top_y, int hole_top_bits) {
				auto covered = 0, hy = map.roof;
				for (int y = hole_top_y; y < bitwise::min(hy, map.roof); y++) {
					int check = hole_top_bits & map[y];
					if (check == 0)
						break;
					covered += BitCount(check);
				}
				return covered;
				};

			auto holes = 0, cover_bits = 0, hole_lines = 0;
			for (int y = map.roof - 1; y >= 0; y--) {
				cover_bits |= map[y];
				int check = cover_bits ^ map[y];
				if (check != 0) {
					holes += BitCount(check);
					hole_lines++;
					covered += get_coveredcells_on(y + 1, check) * double(y + 1) / map.roof;
				}
			}

			transient_eval += board_weights.hole_lines * hole_lines;
			transient_eval += board_weights.holes * holes;
			transient_eval += board_weights.cells_coveredness * covered;
		}

		if (map_ptr != &_map) {
			delete map_ptr;
		}

#ifndef CLASSIC
		if (status.b2b)
			transient_eval += placement_weights.back_to_back;
#endif

		if (status.clear <= prev_status.clear && status.clear == 0) {
			double hy = node.mean_y() + 1;
			transient_eval += placement_weights.jeopardy * hy / (_map.roof + 1.);
		}

		//acc_value
		acc_eval += needSd * placement_weights.soft_drop;

		if (node.type == Piece::T) {
			if (!(node.typeTSpin == TSpinType::TSpin && status.clear > 1)) {
				acc_eval += placement_weights.wasted_t;
			}
		}

		/*if (prev_status.combo == 1 && status.clear == 0) {
			acc_eval += -100;
		}

		if (!(prev_status.clear > 0 && prev_status.b2b) && (status.clear > 0 && status.b2b) && status.combo < 6) {
			acc_eval += -150;
		}*/

		if (status.clear) [[unlikely]] {
			auto comboAtt = getComboAtt(status.combo - 1);
			acc_eval += comboAtt * placement_weights.combo_garbage * std::log2(status.combo);

			if (_map.count == 0)
				acc_eval += placement_weights.perfect_clear;
			if (status.b2b && prev_status.b2b)
				acc_eval += placement_weights.b2b_clear;
			switch (status.clear) {
			case 1:
				if (status.tspin == TSpinType::TSpin)
					acc_eval += placement_weights.tspin1;
				else if (status.tspin == TSpinType::TSpinMini)
					acc_eval += placement_weights.mini_tspin;
				else
					acc_eval += placement_weights.clear1;
				break;
			case 2:
				if (status.tspin == TSpinType::TSpin)
					acc_eval += placement_weights.tspin2;
				else
					acc_eval += placement_weights.clear2;
				break;
			case 3:
				if (status.tspin == TSpinType::TSpin)
					acc_eval += placement_weights.tspin3;
				else
					acc_eval += placement_weights.clear3;
				break;
			case 4:
				acc_eval += placement_weights.clear4;
				break;
			}
		}

		return {
			Value{transient_eval, 0},
			Reward{
#ifdef CLASSIC
			0
#else
			acc_eval
#endif
			, status.clear > 0 ? status.attack : -1}
		};
	}

	int getSafe(const TetrisMap& map, Piece next_node) {
		int safe = std::numeric_limits<int>::max();
		if (next_node != Piece::None) [[likely]] {
			safe = context->getNode(next_node).getDrop(map);
		}
		else {
			for (auto type = 0; type < 7; type++) {
				auto& virtualNode = context->getNode(static_cast<Piece>(type));
				auto dropDis = virtualNode.getDrop(map);
				safe = bitwise::min(dropDis, safe);
				if (safe == -1)
					break;
			}
		}
		return safe;
	}
};

//#define USE_MEMORY_BUFFER
// NOTE: legacy TreeMonitor / monitoring block 已移除（原本就被 HERE_FOJD 关掉，属死代码）。

export template< class T, bool condition>
using Activate = std::conditional_t<condition, T, std::type_identity<void>>;

export template<class TreeNode>
struct PolymorphicManager {
	static constexpr bool memory_buffer_enabled = false;
	struct Base {
		std::conditional_t<memory_buffer_enabled,
			std::pmr::unsynchronized_pool_resource,
			std::pmr::synchronized_pool_resource> pool;
		std::pmr::polymorphic_allocator<TreeNode> alloc;
	};

	struct diy_monotonic_buffer_resource : public std::pmr::monotonic_buffer_resource {
		using std::pmr::monotonic_buffer_resource::monotonic_buffer_resource;
		void* do_allocate(std::size_t bytes, std::size_t alignment) override {
			std::lock_guard guard(mtx);
			void* p = std::pmr::monotonic_buffer_resource::do_allocate(bytes, alignment);
			return p;
		}

		void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
			std::lock_guard guard(mtx);
			std::pmr::monotonic_buffer_resource::do_deallocate(p, bytes, alignment);
		}

		using mutex_type = atomic_shared_mutex<>;
		mutex_type mtx;
	};

	struct Extra { //memory resource pool
		const std::size_t nodes_reserved = 1000;
		std::vector<std::byte> buf;
		diy_monotonic_buffer_resource res;
	};

	struct Certain : Base, Activate<Extra, memory_buffer_enabled> {};
};

export template<class TreeNode, bool allocator_enabled = true>
class NodeMemoryAllocator : public Activate<typename PolymorphicManager<TreeNode>::Certain, allocator_enabled> {
public:
	static constexpr auto& memory_buffer_enabled = PolymorphicManager<TreeNode>::memory_buffer_enabled;
	NodeMemoryAllocator() {
		if constexpr (memory_buffer_enabled) {
			constexpr bool use_extra = false;
			this->buf.resize(sizeof(TreeNode) * this->nodes_reserved);
			InitClass(this->res, this->buf.data(), this->buf.size(), &this->pool);
			InitClass(this->alloc, &this->res);
		}
	}

	auto& get_alloc() {
		return this->alloc;
	}

	template<class... Args>
	TreeNode* alloc_node(Args&&... args) {
		TreeNode* ptr = nullptr;
		try {
			if constexpr (allocator_enabled) {
				ptr = get_alloc().template new_object<TreeNode>(std::forward<Args>(args)...);
			}
			else {
				ptr = new TreeNode(std::forward<Args>(args)...);
			}
		}
		catch (const std::bad_alloc& e) {
			if constexpr (true) {
				//std::osyncstream(std::cerr) << e.what() << "\n";
			}
		}
		return ptr;
	}

	void dealloc_node(TreeNode* ptr, int type = 0) {
		if constexpr (allocator_enabled) {
			get_alloc().delete_object(ptr);
		}
		else {
			delete ptr;
		}
		return;
	}
};

// ============================================================================
//  诊断追踪（默认关闭）
//
//  环境变量：
//    TETRIS_TRACE_FILE=<路径>   开启，每轮 getBest 写一条 turn 记录（JSONL）
//    TETRIS_TRACE_RUNS=1        额外记录每次扩展的搜索路径与最佳项替换采样
//
//  说明：这是诊断证据文件，不是用户可见消息，因此用独立 ofstream 而不是
//  utils::console（异步队列会干扰时序与吞吐测量）。
// ============================================================================
// 盘面安全项在价值里的权重（越大越保守；攻击为主，安全用来破等值）。
inline constexpr double tetris_board_weight = 0.01;

// 战略项（对齐人类打法的 b2b + powerstack 思路）：
//  - 保持 b2b（不消行、或消 4 行 / T-Spin）-> 奖励
//  - 打断 b2b（消 1~3 行且非 T-Spin）-> 重罚
//  - 无消行时，若盘面已“堆高且有井且顶面平整”-> 视为 powerstack 蓄爆，给奖励
inline constexpr double k_b2b_keep_bonus = 0.6;
inline constexpr double k_b2b_break_penalty = 1.2;
inline constexpr double k_powerstack_bonus = 0.4;

// “一击必杀”潜力：井深（可做 tetris）+ 待爆行（差一格满）+ 顶面平整度。
// 高算力的意义就是更深/更广地搜索能把潜力兑现成最大单次攻击的线路。
inline double burst_potential(const TetrisMap& map) {
	double well = 0.0;
	for (int x = 0; x < map.width; ++x) {
		const int left = x > 0 ? map.top[x - 1] : 20;
		const int right = x + 1 < map.width ? map.top[x + 1] : 20;
		const int lowest = (std::min)(left, right);
		if (lowest - map.top[x] >= 2) {
			well += static_cast<double>(lowest - map.top[x]);
		}
	}
	int ready_rows = 0;
	const int full = (1 << map.width) - 1;
	for (int y = 0; y < map.roof; ++y) {
		const int row = map[y] & full;
		if (row != full && std::popcount(static_cast<unsigned>(row)) == map.width - 1) {
			++ready_rows;
		}
	}
	double roughness = 0.0;
	for (int x = 0; x + 1 < map.width; ++x) {
		roughness += std::abs(map.top[x] - map.top[x + 1]);
	}
	const double flat = 1.0 / (1.0 + roughness);
	return well * 0.6 + ready_rows * 0.8 + flat;
}

inline constexpr double k_burst_weight = 0.06;
inline constexpr double k_max_hit_weight = 0.25;

inline double powerstack_metric(const TetrisMap& map) {
	int max_h = 0, min_h = 0x7fffffff;
	for (int x = 0; x < map.width; ++x) {
		max_h = (std::max)(max_h, map.top[x]);
		min_h = (std::min)(min_h, map.top[x]);
	}
	if (max_h < 8 || max_h - min_h < 2) {
		return 0.0;
	}
	double roughness = 0.0;
	for (int x = 0; x + 1 < map.width; ++x) {
		roughness += std::abs(map.top[x] - map.top[x + 1]);
	}
	const double flat = 1.0 - roughness / (static_cast<double>(map.width) * 3.0);
	return flat > 0.0 ? flat : 0.0;
}

namespace tetris_trace {

	inline const char* trace_path() {
		const char* path = std::getenv("TETRIS_TRACE_FILE");
		return (path != nullptr && *path != '\0') ? path : nullptr;
	}

	inline bool enabled() {
		static const bool on = trace_path() != nullptr;
		return on;
	}

	inline bool detail_enabled() {
		static const bool on = std::getenv("TETRIS_TRACE_RUNS") != nullptr;
		return on;
	}

	inline std::ofstream& out() {
		static std::ofstream file = [] {
			const char* path = trace_path();
			return std::ofstream(path != nullptr ? path : "tetris_trace.jsonl",
				std::ios::out | std::ios::trunc | std::ios::binary);
			}();
		return file;
	}

	inline void write(const std::string& line) {
		if (!enabled()) {
			return;
		}
		static std::mutex m;
		std::lock_guard guard(m);
		out() << line << '\n';
	}

	inline std::string num(double v) {
		char buf[48];
		std::snprintf(buf, sizeof(buf), "%.5g", v);
		return buf;
	}

	// JSON 字符串里只允许 ASCII 安全字符，info 是内部常量，直接透传即可。
	inline std::string escaped(const std::string& s) {
		std::string r;
		r.reserve(s.size());
		for (char c : s) {
			if (c == '"' || c == '\\') {
				r.push_back('\\');
			}
			r.push_back(c);
		}
		return r;
	}
}

export template<class TreeNode>
class TreeContext :
	public NodeMemoryAllocator<TreeNode>
{
	friend TreeNode;
public:
	using Evaluator = Evaluator<TreeContext>;
	using Result = std::tuple<TetrisNode*, bool>;
private:
	std::atomic<size_t> max_nodes{ 20000000 }; // can be overridden by env TETRIS_MAX_NODES
public:
	struct NodeDeleter {
		static void treeDelete(TreeContext* pThis, TreeNode* t) {
			if (t != nullptr) {
				auto get_last_branch = [](TreeNode* _node) {
					auto node = _node;
					while (!node->children.empty()) {
						auto& childs = node->children;
						auto it = childs.begin();
						while (it + 1 != childs.end() && (*it)->children.empty()) {
							++it;
						}
						node = *it;
					}
					if (node != _node) [[likely]] {
						node = node->parent;
					}
					return node;
					};
				while (!t->children.empty()) {
					auto node = get_last_branch(t);
					for (auto v : node->children) {
						pThis->dealloc_node(v);
					}
					node->children.clear();
				}
				pThis->dealloc_node(t);
			}
		}

		static void skip(TreeContext* pThis, TreeNode* _t) {}

		void operator()(TreeNode* p) {
			using pointer = decltype(&skip);
			static std::array<pointer, 2> callback{ treeDelete, skip };
			callback[static_cast<std::size_t>(forbidden)](pThis, p);
		}

		TreeContext* pThis;
		bool forbidden = false;
	};

	using NodeDeleter = NodeDeleter;
	std::unique_ptr<TreeNode, NodeDeleter> root;
	Evaluator evalutator{ this };
	bool isOpenHold = true;
	std::atomic<int> count = 0;
	std::vector<Piece> nexts;
	std::string info;
	std::vector<std::unique_ptr<lock_free_stack<TreeNode*>>> deads;
	TreeNode::mutex_type mtx;
	std::vector<TetrisNode> nodes;
	TreeNode::mutex_type only_mtx;
	std::atomic<bool> is_repropating = false;

	// 归一化基线：root 盘面的静态评估。
	double root_phi = 0.0;
	// 当前决策面对的对手屋顶高度（对手感知价值用）。
	double opp_roof = 0.0;

	bool changed = false;

	// ---- 诊断统计（只在开启 trace 时可观察；不影响搜索决策）----
	std::atomic<int> trace_best_idx{ -1 };          // 当前 root 最优子节点下标
	std::atomic<int> trace_best_flips{ 0 };         // 本次 run 内最优项被替换次数
	std::atomic<std::uint64_t> trace_expansions{ 0 };
	int trace_turn_id = 0;
	bool trace_has_last = false;
	TetrisNode trace_last_best{};

	TreeContext(bool delete_byself = false) :
		root(nullptr, NodeDeleter{ this, delete_byself })
	{
		for (int i = 0; i < 2; i++)
			deads.emplace_back(new lock_free_stack<TreeNode*>);
	};

	~TreeContext() {
		root.get_deleter() = get_delefn();
		root.reset(nullptr);
		return;
	}

	NodeDeleter get_delefn() {
		return NodeDeleter{ this };
	}

	void save(TreeNode* t, bool used) {
		if (true) {
			auto& dead = this->deads.front();
			while (!dead->empty()) {
				if (auto node = dead->pop(); node) {
					this->dealloc_node(*node);
				}
			}
		}
		while (true) {
			auto tree = t->list.pop();
			if (!tree)
				break;
			for (auto p : (*tree)->children) {
				if (p == nullptr)
					continue;
				if (p->cur == Piece::None) {
					auto k = nexts.size() - 1 - used;
					p->cur = nexts[k];
				}
			}
		}
	}

	using SaveFnCaller = self_args_func_t<&TreeContext::save>;

	template<class F = SaveFnCaller>
	TreeNode* createRoot(const TetrisNode& node, const TetrisMap& map, std::vector<Piece>& dp, Piece hold, bool canHold,
		int b2b, int combo, int dySpawn, F&& fn = [](auto...args) { return std::invoke(args...); }) {
		count = 0;
		auto queue = nexts;
		nexts = dp;
		nodes.clear();

		//debug_print(map, node.type, nexts, hold);
		for (auto i = 0; i < 7; i++)
			nodes.push_back(TetrisNode::spawn(static_cast<Piece>(i), &map, dySpawn));
		TreeNode* tree = this->alloc_node();
		if (tree) { //init for root
			tree->context = this;
			tree->cur = node.type;
			tree->map = map;
			tree->hold = hold;
			tree->isHoldLock = !canHold;
			std::memset(&tree->props, 0, sizeof tree->props);
			tree->props.status.alive = 1;
			tree->props.status.b2b = b2b;
			tree->props.status.combo = combo;
			tree->props.land_node.type = Piece::None;
			tree->props.land_node.typeTSpin = TSpinType::None;
		}
		else {
			throw std::runtime_error("can't create root");
		}

		// 归一化基线：root 盘面的静态评估（不含任何落子）。
		// 之后每个叶子的价值都按 (路径奖励 + 叶面静态评估 - root_phi) / depth 计算，
		// 使不同深度的节点评估可直接比较。
		{
			TetrisMap baseline_map = tree->map;
			auto baseline_status = tree->props.status;
			const auto baseline_node = TetrisNode::spawn(node.type, &baseline_map, dySpawn);
			root_phi = evalutator.evalute(baseline_node, baseline_map, hold, &nexts, 0, 0,
				baseline_status, baseline_status, 0, 0).eval.value;
		}

		return update(tree, queue, fn);
	}

	void debug_print(const TetrisMap& map, Piece cur, std::vector<Piece>& nexts, Piece hold) {
		std::ostringstream os;
		os << "{\n";
		os << " //TetrisMap map(" << map.width << ", " << map.height << ");\n";
		os << " map[{0}] = {";
		for (auto i = 0; i < map.roof; i++) {
			if (i != 0) {
				os << ", ";
			}
			os << map.data[i];
		}
		os << "};\n";
		os << " tn = TetrisNode::spawn(Piece::" << cur << ", &map, dySpawn);\n";
		os << " rS.displayBag = {";
		for (auto i = 0; i < nexts.size(); i++) {
			if (i != 0) {
				os << ", ";
			}
			os << "Piece::" << nexts[i];
		}
		os << "};\n";
		os << " hS.type = Piece::";
		if (hold == Piece::None) {
			os << "None";
		}
		else {
			os << hold;
		}
		os << ";\n";
		os << "}\n\n";
		utils::console("{}", os.str());
	}

	// root 子节点里 value 最大的下标（诊断用；不加锁，容忍瞬时读撕裂）。
	int argmax_child(double* out_value = nullptr) const {
		auto* node = root.get();
		if (node == nullptr || node->children.empty()) {
			if (out_value) *out_value = 0.0;
			return -1;
		}
		int best = 0;
		double best_v = node->children[0]->props.evaluation.value;
		for (int idx = 1; idx < static_cast<int>(node->children.size()); ++idx) {
			const double v = node->children[idx]->props.evaluation.value;
			if (v > best_v) {
				best_v = v;
				best = idx;
			}
		}
		if (out_value) *out_value = best_v;
		return best;
	}

	// HBTS-MCTS-Adaptive 的探索系数：搜索越久越偏利用。
	double adaptive_exploration() const {
		const double n = static_cast<double>(count.load(std::memory_order_relaxed));
		const double progress = n / (n + 200000.0);
		return 0.45 - 0.30 * progress;   // 0.45 → 0.15
	}

	// UCB 选择：同层价值先归一化，再加探索项，避免绝对值尺度被淹没。
	static TreeNode* ucb_select(TreeNode* parent, double exploration) {
		auto& childs = parent->children;
		double mn = std::numeric_limits<double>::max(), mx = std::numeric_limits<double>::lowest();
		for (auto* c : childs) {
			const double v = c->props.evaluation.value;
			mn = (std::min)(mn, v);
			mx = (std::max)(mx, v);
		}
		const double range = (mx - mn) > 1e-9 ? (mx - mn) : 1.0;
		const double parent_visits = static_cast<double>(parent->visits.load(std::memory_order_relaxed)) + 1.0;
		const double log_parent = std::log(parent_visits);

		TreeNode* chosen = childs.front();
		double best = std::numeric_limits<double>::lowest();
		for (auto* c : childs) {
			const double q = (c->props.evaluation.value - mn) / range;
			const double n = static_cast<double>(c->visits.load(std::memory_order_relaxed)) + 1.0;
			const double score = q + exploration * std::sqrt(log_parent / n);
			if (score > best) {
				best = score;
				chosen = c;
			}
		}
		return chosen;
	}

	void run(int upAtt, int thread_idx) {
		const bool detail = tetris_trace::detail_enabled();
		std::ostringstream path_os;
		int depth = 0;
		int i = 0, m = 0;
		TreeNode* branch = root.get();
		TreeNode* apex = branch;

		auto test_sorted = [](auto&& branch) {
			aver::verify(std::is_sorted(branch->children.begin(), branch->children.end(), TreeNode::TreeNodeCompare),
				"TreeNode children are not sorted");
			return;
			};

		const double exploration = adaptive_exploration();

		while (true) {
			std::shared_lock guard(branch->mtx);
			test_sorted(branch);
			branch->visits.fetch_add(1, std::memory_order_relaxed);
			if (branch->leaf || branch->children.empty())
				break;
			auto& childs = branch->children;
			auto* chosen = ucb_select(branch, exploration);
			if (detail) {
				const auto idx = static_cast<int>(std::find(childs.begin(), childs.end(), chosen) - childs.begin());
				path_os << (depth ? "," : "")
					<< "{\"i\":" << idx
					<< ",\"n\":" << childs.size()
					<< ",\"v\":" << tetris_trace::num(chosen->props.evaluation.value)
					<< ",\"vis\":" << chosen->visits.load(std::memory_order_relaxed)
					<< ",\"deep\":" << chosen->deepest.load(std::memory_order_relaxed)
					<< "}";
			}
			branch = chosen;
			upAtt = (upAtt - branch->props.status.attack) * (upAtt >= branch->props.status.attack);
			++i += (branch->parent->hold == Piece::None && branch->hold != Piece::None);
			switch (m) {
			case 0: apex = branch; m = 1; break;
			default: break;
			}
			++depth;
		}

		const int argmax_before = detail ? argmax_child() : -1;
		branch->extend(apex, i, upAtt, depth);

		if (detail) {
			double best_v = 0.0;
			const int argmax_after = argmax_child(&best_v);
			const auto seq = trace_expansions.fetch_add(1, std::memory_order_relaxed);
			if (argmax_after != argmax_before) {
				trace_best_flips.fetch_add(1, std::memory_order_relaxed);
			}
			std::ostringstream os;
			os << "{\"t\":\"expand\""
				<< ",\"turn\":" << trace_turn_id
				<< ",\"seq\":" << seq
				<< ",\"tid\":" << thread_idx
				<< ",\"depth\":" << depth
				<< ",\"ndx\":" << i
				<< ",\"path\":[" << path_os.str() << "]"
				<< ",\"leaf_kids\":" << branch->children.size()
				<< ",\"leaf_expanded\":" << (branch->leaf.load(std::memory_order_relaxed) ? 0 : 1)
				<< ",\"argmax_before\":" << argmax_before
				<< ",\"argmax_after\":" << argmax_after
				<< ",\"argmax_value\":" << tetris_trace::num(best_v)
				<< "}\n";
			tetris_trace::write(os.str());
		}
		return;
	}

	template<class F>
	TreeNode* update(TreeNode* node, std::vector<Piece>& queue, F&& outer_call) {
		TreeNode* last = nullptr;
		count = 0;
		info.clear();
		if (root == nullptr) {
			root.reset(node);
			goto end;
		}
		else if (*node == *root.get()) {
			info = "undo+";
			nexts.swap(queue);
			this->dealloc_node(node);
			goto end;
		}
		last = root.get();
		if (auto it = std::find_if(root->children.begin(), root->children.end(), [&](auto val) {return *node == *val; });
			it != root->children.end()) {
			info = "found";
			auto selected = *it;
			auto used_flag = selected->parent->hold == Piece::None && selected->hold != Piece::None;
			outer_call(&TreeContext::save, this, selected, used_flag);
			selected->parent = nullptr;
			root->children.erase(it);
			root.reset(selected);
			this->dealloc_node(node);
			node = nullptr;
			goto end;
		}
		else {
			info = "not found";
			root.reset(node);
			goto end;
		}
	end:
		deads.front().swap(deads.back());
		return last;
	}

	Result empty() {
		return { nullptr, false };
	}

	void test_sorted_all(TreeNode* _t) {
		auto test_sorted = [](auto&& branch) {
			aver::verify(std::is_sorted(branch->children.begin(), branch->children.end(), TreeNode::TreeNodeCompare),
				"TreeNode children are not sorted");
			return;
			};
		auto test_childs_is_unique = [](auto&& branch) {
			std::unordered_set<TetrisNode, TetrisNodeHash> nodes;
			for (auto& child : branch->children) {
				aver::verify(nodes.find(child->props.land_node) == nodes.end(), "duplicated land_node in TreeNode children");
				nodes.insert(child->props.land_node);
			}
			return;
			};
		trivail_vector<TreeNode*> queue;
		queue.emplace_back(_t);
		for (std::size_t i = 0; i < queue.size(); i++) {
			auto t = queue[i];
			if (t == nullptr)
				continue;
			else {
				for (auto v : t->children) {
					queue.emplace_back(v);
				}
			}
			test_sorted(t);
			test_childs_is_unique(t);
		}
		//std::osyncstream(std::cout) << queue.size() << " node:counts:" << count << "\n";
	}

	// 每轮搜索结束后的决策证据：root 全部子节点评估、当前最优、是否换将、树深。
	void trace_turn_dump(const Result& result, int upAtt) {
		if (!tetris_trace::enabled()) {
			return;
		}
		auto* node = root.get();
		if (node == nullptr) {
			return;
		}
		auto* best_land = std::get<0>(result);
		const bool is_hold = std::get<1>(result);

		int chosen_idx = -1;
		if (best_land != nullptr) {
			for (int idx = 0; idx < static_cast<int>(node->children.size()); ++idx) {
				if (node->children[idx]->props.land_node == *best_land) {
					chosen_idx = idx;
					break;
				}
			}
		}

		std::ostringstream os;
		os << "{\"t\":\"turn\""
			<< ",\"turn\":" << trace_turn_id
			<< ",\"info\":\"" << tetris_trace::escaped(info) << "\""
			<< ",\"nodes\":" << count.load()
			<< ",\"expansions\":" << trace_expansions.load()
			<< ",\"flips\":" << trace_best_flips.load()
			<< ",\"root_children\":" << node->children.size()
			<< ",\"root_deepest\":" << node->deepest.load()
			<< ",\"upAtt\":" << upAtt
			<< ",\"found\":" << (best_land != nullptr ? 1 : 0)
			<< ",\"chosen\":" << chosen_idx
			<< ",\"chosen_hold\":" << (is_hold ? 1 : 0);

		if (chosen_idx >= 0) {
			auto* c = node->children[chosen_idx];
			os << ",\"chosen_value\":" << tetris_trace::num(c->props.evaluation.value)
				<< ",\"chosen_spike\":" << c->props.evaluation.spike
				<< ",\"chosen_attack\":" << c->props.raw.reward.attack
				<< ",\"chosen_clear\":" << c->props.raw.reward.value
				<< ",\"chosen_vis\":" << c->visits.load(std::memory_order_relaxed)
				<< ",\"chosen_deep\":" << c->deepest.load(std::memory_order_relaxed)
				<< ",\"chosen_land\":{\"p\":\"" << to_string(c->props.land_node.type) << "\""
				<< ",\"x\":" << c->props.land_node.x
				<< ",\"y\":" << c->props.land_node.y
				<< ",\"rs\":" << c->props.land_node.rs << "}";
		}

		const bool changed = trace_has_last && best_land != nullptr && !(*best_land == trace_last_best);
		os << ",\"changed\":" << (changed ? 1 : 0);
		if (trace_has_last) {
			os << ",\"prev_land\":{\"p\":\"" << to_string(trace_last_best.type) << "\""
				<< ",\"x\":" << trace_last_best.x
				<< ",\"y\":" << trace_last_best.y
				<< ",\"rs\":" << trace_last_best.rs << "}";
		}

		os << ",\"children\":[";
		for (int idx = 0; idx < static_cast<int>(node->children.size()); ++idx) {
			auto* c = node->children[idx];
			if (idx != 0) {
				os << ",";
			}
			os << "{\"i\":" << idx
				<< ",\"p\":\"" << to_string(c->props.land_node.type) << "\""
				<< ",\"x\":" << c->props.land_node.x
				<< ",\"y\":" << c->props.land_node.y
				<< ",\"rs\":" << c->props.land_node.rs
				<< ",\"v\":" << tetris_trace::num(c->props.evaluation.value)
				<< ",\"sp\":" << c->props.evaluation.spike
				<< ",\"atk\":" << c->props.raw.reward.attack
				<< ",\"clr\":" << c->props.raw.reward.value
				<< ",\"vis\":" << c->visits.load(std::memory_order_relaxed)
				<< ",\"deep\":" << c->deepest.load(std::memory_order_relaxed)
				<< ",\"exp\":" << (c->leaf.load(std::memory_order_relaxed) ? 0 : 1)
				<< "}";
		}
		os << "]}\n";
		tetris_trace::write(os.str());

		trace_best_flips.store(0, std::memory_order_relaxed);
		trace_expansions.store(0, std::memory_order_relaxed);
		trace_turn_id++;
		trace_has_last = best_land != nullptr;
		if (best_land != nullptr) {
			trace_last_best = *best_land;
		}
	}

	Result getBest(int upAtt) {
		//test_sorted_all(root.get());
		auto result = root->pick(upAtt);
		trace_turn_dump(result, upAtt);
		return result;
	}

	std::vector<std::tuple<TetrisNode, bool>> get_candidates() {
		return root->get_candidates();
	}

	auto& getNode(Piece type) {
		return nodes[static_cast<int>(type)];
	}

	// =================================================================
	//  定深束搜索（beam search）——修复“价值随搜索深度膨胀”导致的决策漂移
	//
	//  规则：
	//    * 每一层把候选按“从 root 累计到该节点的价值”排序，只保留前 width 个；
	//    * 所有候选都在同一个固定深度（nexts.size()，即看满整包）上比较，
	//      因此价值是可比的，不会因为某个分支恰好被搜得更深而虚高；
	//    * width 越大，保留的候选集合是 width 小时的超集（同样的排序），
	//      所以最终最佳值单调不降 —— 算力越高，决策不会变差。
	// =================================================================
	struct BeamEntry {
		TreeNode* node = nullptr;
		// 只累计“落子奖励”（消行 / T-Spin / combo…），不累计中间盘面的静态评估，
		// 否则同一盘面的静态项会被重复计 6 次，目标函数被扭曲。
		double reward_sum = 0.0;
		double attack_sum = 0.0;
		double lines_sum = 0.0;
		int ndx = 0;        // 已消耗的 next 个数（换 hold 会多消耗一个）
		int upAtt = 0;      // 剩余垃圾行压力

		// 束搜索的排序分数：与树搜索一致，攻击优先，盘面质量做微小 tie-break。
		[[nodiscard]] double score() const {
			const double depth = static_cast<double>(node->props.depth);
			if (depth <= 0.0) {
				return 0.0;
			}
			const double attack_rate = attack_sum / depth;
			const double attack_eff = attack_sum / (lines_sum + 1.0);
			const double board_rate = (reward_sum + node->props.raw.eval.value) / depth;
			return attack_rate + 0.5 * attack_eff + board_rate * tetris_board_weight;
		}
	};

	struct BeamResult {
		std::vector<TetrisNode> plan;  // root → 最佳叶子的落点序列
		bool is_hold = false;          // 首步是否要换 hold
		double value = 0.0;
		int depth = 0;
		std::size_t nodes = 0;
		bool complete = false;

		// 根层每个落点的最佳分数（同一 board/当前块下与后续 bag 无关，
		// 因此可以跨“采样的后续 bag”求平均 —— Monte Carlo 期望值）。
		struct RootScore {
			TetrisNode land;
			bool is_hold = false;
			double score = 0.0;
		};
		std::vector<RootScore> roots;
		std::size_t sims = 0;   // MCTS 模拟次数
	};

	int mcts_up_att = 0;

	// 从 start 起用“贪心最优落点”把剩余步数走完（固定总视界 = nexts.size）。
	double rollout_value(TreeNode* start, int ndx, int up, int depth) {
		double acc = 0.0;
		TreeNode* cur = start;
		std::vector<TreeNode*> temp;
		const int max_depth = static_cast<int>(nexts.size());
		while (depth < max_depth && cur->cur != Piece::None) {
			auto&& result = cur->search(ndx, up);
			auto& produced = result.second.container;
			TreeNode* best = nullptr;
			for (auto* c : produced) {
				if (best == nullptr || c->props.evaluation.value > best->props.evaluation.value) {
					best = c;
				}
			}
			for (auto* c : produced) {
				if (c != best) {
					this->dealloc_node(c);
				}
			}
			if (best == nullptr) {
				break;
			}
			temp.push_back(best);
			acc += best->props.raw.reward.value
				+ 10.0 * static_cast<double>(best->props.status.attack);
			const int atk = best->props.status.attack;
			up = (up - atk) * (up >= atk);
			cur = best;
			++depth;
			++ndx;
		}
		const double board = (cur->props.raw.eval.value - root_phi)
			/ static_cast<double>((std::max)(1, max_depth));
		// 归一化到 ~O(1)，否则 UCB 的探索项（~1）会被几百量级的价值淹没。
		const double v = (acc + board) / 100.0;
		for (auto* n : temp) {
			this->dealloc_node(n);
		}
		return v;
	}

	// UCB 选择到叶子；必要时把叶子展开一次。
	TreeNode* select_leaf(std::vector<TreeNode*>& path, int& ndx, int& up, int& depth) {
		TreeNode* node = root.get();
		path.clear();
		path.push_back(node);
		ndx = 0;
		up = mcts_up_att;
		depth = 0;
		const int max_depth = static_cast<int>(nexts.size());
		while (!node->leaf && !node->children.empty()) {
			const double ln_n = std::log(static_cast<double>(node->mcts_visits) + 1.0);
			TreeNode* best = nullptr;
			double best_score = -1e18;
			for (auto* c : node->children) {
				const double mean = c->mcts_visits > 0 ? c->mcts_sum / c->mcts_visits : 0.0;
				const double n_eff = static_cast<double>(c->mcts_visits + c->mcts_pending) + 1.0;
				const double explore = 1.5 * std::sqrt(ln_n / n_eff);
				const double score = mean + explore;
				if (score > best_score) {
					best_score = score;
					best = c;
				}
			}
			if (best == nullptr) {
				break;
			}
			const bool used_hold = best->parent->hold == Piece::None && best->hold != Piece::None;
			best->mcts_pending++;
			node = best;
			path.push_back(node);
			ndx += 1 + (used_hold ? 1 : 0);
			const int atk = node->props.status.attack;
			up = (up - atk) * (up >= atk);
			++depth;
		}
		if (node->leaf && node->cur != Piece::None && depth < max_depth) {
			auto&& result = node->search(ndx, up);
			node->children = std::move(result.second.container);
			node->leaf = false;
		}
		return node;
	}

	// 真 MCTS：叶并行（一批叶子并行 rollout，主线程统一平均回溯）。
	template<class ParallelFor>
	BeamResult mcts_search(int upAtt, std::size_t workers, ParallelFor&& parallel_for,
		std::chrono::steady_clock::time_point deadline) {
		mcts_up_att = upAtt;
		BeamResult out{};
		auto* root_node = root.get();
		const std::size_t batch_size = (std::max)(std::size_t{ 1 }, workers);

		struct Item {
			TreeNode* leaf = nullptr;
			std::vector<TreeNode*> path;
			int ndx = 0, up = 0, depth = 0;
			double value = 0.0;
		};

		std::size_t sims = 0;
		while (std::chrono::steady_clock::now() < deadline) {
			std::vector<Item> batch(batch_size);
			for (auto& it : batch) {
				it.leaf = select_leaf(it.path, it.ndx, it.up, it.depth);
			}
			parallel_for(batch.size(), [&](std::size_t i) {
				auto& it = batch[i];
				it.value = rollout_value(it.leaf, it.ndx, it.up, it.depth);
				});
			for (auto& it : batch) {
				for (auto* n : it.path) {
					n->mcts_visits++;
					n->mcts_sum += it.value;
					if (n->mcts_pending > 0) {
						n->mcts_pending--;
					}
				}
			}
			sims += batch.size();
		}

		TreeNode* best = nullptr;
		for (auto* c : root_node->children) {
			if (best == nullptr || c->mcts_visits > best->mcts_visits) {
				best = c;
			}
		}
		if (best != nullptr) {
			out.plan = { best->props.land_node };
			out.is_hold = best->isHold;
			out.value = best->mcts_visits > 0 ? best->mcts_sum / static_cast<double>(best->mcts_visits) : 0.0;
			out.depth = 1;
			out.complete = true;
			out.nodes = static_cast<std::size_t>(count.load());
			out.sims = sims;
		}
		return out;
	}
	template<class ParallelFor>
	BeamResult beam_search(std::size_t width, int upAtt, ParallelFor&& parallel_for, int depth_limit = 0) {
		BeamResult out{};
		auto* root_node = root.get();
		const int max_depth = depth_limit > 0 ? (std::min)(depth_limit, static_cast<int>(nexts.size())) : static_cast<int>(nexts.size());
		const std::size_t start_count = static_cast<std::size_t>(count.load());

		std::vector<BeamEntry> frontier;
		frontier.push_back({ root_node, 0.0, 0.0, 0.0, 0, upAtt });

		for (int d = 1; d <= max_depth; ++d) {
			std::vector<std::vector<TreeNode*>> produced(frontier.size());
			parallel_for(frontier.size(), [&](std::size_t i) {
				auto&& result = frontier[i].node->search(frontier[i].ndx, frontier[i].upAtt);
				produced[i] = std::move(result.second.container);
				});

			std::vector<BeamEntry> next;
			for (std::size_t i = 0; i < frontier.size(); ++i) {
				for (auto* child : produced[i]) {
					const bool used_hold = frontier[i].node->hold == Piece::None && child->hold != Piece::None;
					const int attack = child->props.status.attack;
					next.push_back({
						child,
						frontier[i].reward_sum + child->props.raw.reward.value,
						frontier[i].attack_sum + static_cast<double>(child->props.status.attack),
						frontier[i].lines_sum + static_cast<double>(child->props.clear),
						frontier[i].ndx + 1 + (used_hold ? 1 : 0),
						(frontier[i].upAtt - attack) * (frontier[i].upAtt >= attack)
						});
				}
			}

			// 同一层内按 (路径奖励 + 盘面评估) 排序；确定性 tie-break 保证加宽是超集。
			pdqsort_branchless(next.begin(), next.end(), [](const BeamEntry& a, const BeamEntry& b) {
				const double sa = a.score();
				const double sb = b.score();
				if (sa != sb) return sa > sb;
				const auto& la = a.node->props.land_node;
				const auto& lb = b.node->props.land_node;
				if (la.type != lb.type) return enum_type_value(la.type) < enum_type_value(lb.type);
				if (la.x != lb.x) return la.x < lb.x;
				if (la.y != lb.y) return la.y < lb.y;
				return la.rs < lb.rs;
				});

			if (next.size() > width) {
				for (std::size_t i = width; i < next.size(); ++i) {
					this->dealloc_node(next[i].node);
				}
				next.resize(width);
			}

			// 只把留下来的节点挂进树，保证 NodeDeleter 能完整回收。
			for (auto& e : next) {
				e.node->parent->children.push_back(e.node);
			}

			if (next.empty()) {
				break;
			}
			frontier = std::move(next);
			out.depth = d;
		}

		out.nodes = static_cast<std::size_t>(count.load()) - start_count;
		out.complete = (out.depth == max_depth);

		if (!frontier.empty()) {
			auto* best = frontier.front().node;
			out.value = frontier.front().score();

			// 根层每个落点取“该子树里的最高分”，供跨样本平均。
			for (auto& entry : frontier) {
				TreeNode* first = entry.node;
				while (first->parent != nullptr && first->parent != root_node) {
					first = first->parent;
				}
				if (first->parent != root_node) {
					continue;
				}
				const auto& land = first->props.land_node;
				double score = entry.score();
				bool merged = false;
				for (auto& r : out.roots) {
					if (r.land == land) {
						if (score > r.score) {
							r.score = score;
						}
						merged = true;
						break;
					}
				}
				if (!merged) {
					out.roots.push_back({ land, first->isHold, score });
				}
			}
			for (TreeNode* n = best; n != nullptr && n->parent != nullptr; n = n->parent) {
				out.plan.push_back(n->props.land_node);
			}
			std::reverse(out.plan.begin(), out.plan.end());

			// 首步节点：深度为 1 的那个。
			TreeNode* first = best;
			while (first->parent != nullptr && first->parent != root_node) {
				first = first->parent;
			}
			out.is_hold = first->isHold;
		}
		return out;
	}
};

export class TreeNode {
	using TreeContext = TreeContext<TreeNode>;
	using Evaluator = Evaluator<TreeContext>;
	friend TreeContext;

	static constexpr double GAMMA = 1;// 0.95;

public:

	using mutex_type = //std::shared_mutex;
		atomic_shared_mutex<>;


	struct EvalArgs {
		TetrisNode land_node;
		std::size_t clear = 0;
		Evaluator::Result status;
		Evaluator::Evaluation raw;
		Evaluator::ValueEx evaluation;
		int needSd = 0;
		// 跨深度归一化所需：从 root 累计的（未折扣）奖励、以及当前深度。
		double reward_acc = 0.0;
		int depth = 0;
		// 攻击视角：累计发送攻击 / 累计消行（用于 attack 与攻击效率）。
		double attack_acc = 0.0;
		double lines_acc = 0.0;

		bool operator>(const EvalArgs& other) const {
			return this->evaluation.value > other.evaluation.value;
		}
	};


	static bool TreeNodeCompare(TreeNode* const& lhs, TreeNode* const& rhs) {
		return lhs->props > rhs->props;
	}

	static void sort_children(std::vector<TreeNode*>& childs) {
		pdqsort_branchless(childs.begin(), childs.end(), TreeNode::TreeNodeCompare);
	}

private:
	TreeNode* parent = nullptr;
	TreeContext* context = nullptr;
	TetrisMap map;
	mutex_type mtx;
	std::atomic<bool> leaf = true;
	std::atomic<bool> occupied = false;
	std::atomic<int> inflight{ 0 };
	std::atomic<int> visit_count{ 0 };
	// 诊断：被遍历/扩展的次数，以及子树里已展开的最大深度（相对本节点）。
	std::atomic<int> visits{ 0 };
	std::atomic<int> deepest{ 0 };
	// 真 MCTS：平均回溯的累计值与访问次数（只在主线程备份，故用普通字段）。
	int mcts_visits = 0;
	double mcts_sum = 0.0;
	int mcts_pending = 0;   // 并行虚拟损失占用
	std::atomic<bool> marked = false;
	bool isHold = false, isHoldLock = false;
	Piece cur = Piece::None, hold = Piece::None;
	EvalArgs props;
	std::vector<TreeNode*> children;
	lock_free_stack<TreeNode*> list;

public:
	struct Child_Res {
		TreeNode* node;
		std::vector<TreeNode*> container;
		Child_Res(TreeNode* _node) : node(_node), container({}) {
		}
		~Child_Res() {
		}
	};

	using expading_result = std::pair<bool, Child_Res>;

	auto& get_props() {
		return props;
	}

	TreeNode() {}

	template<class TetrisMap>
	TreeNode(TreeContext* _ctx, TreeNode* _parent, Piece _cur, TetrisMap&& _map, Piece _hold, bool _isHold, const EvalArgs& _props) :
		parent(_parent), context(_ctx), map(std::forward<TetrisMap>(_map)), isHold(_isHold), cur(_cur), hold(_hold), props(_props) {
	}

	bool operator==(TreeNode& p) {
		return cur == p.cur &&
			map == p.map &&
			hold == p.hold &&
			props.status.b2b == p.props.status.b2b &&
			props.status.combo == p.props.status.combo;
	}

	auto branches() {
		std::vector<TreeNode*> arr;
		for (auto& it : children) {
			if (it->leaf) arr.push_back(it);
		}
		return arr;
	}

	template<class T, class...Ts>
	TreeNode* generateChildNodeAll(Child_Res& carry, T&& nodes, Ts&&...ts) {
		for (auto& node : nodes) {
			generateChildNode(carry, node, std::forward<Ts>(ts)...);
		}
		return nullptr;
	}

	TreeNode* generateChildNode(Child_Res& carry, TetrisNode& land_node,
		bool _isHoldLock, Piece _hold, bool _isHold, int index, int upAtt) {
		auto next_node = (index >= context->nexts.size() ? Piece::None : context->nexts[index]);
		auto map_ = map;
		auto clear = land_node.attach(map_);
		auto status = context->evalutator.get(
			props.status, land_node, map_, clear, next_node, upAtt
		);
		TreeNode* new_tree = nullptr;
		if (status.alive != 0) {
			auto needSd = land_node.type != Piece::T ? land_node.step : (land_node.typeTSpin == TSpinType::None ? land_node.step : 0);
			int erase_piece;
			land_node.fillRows(map, land_node.x, land_node.y, land_node.rs, &erase_piece);
			auto raw = context->evalutator.evalute(
				land_node, map_, _hold, &context->nexts, index, needSd, status, props.status, upAtt, erase_piece
			);

			// ---- 跨深度公平化 ----
			// 路径上只累加“落子奖励”，叶子的静态盘面评估相对 root 只计一次，
			// 最后除以深度得到“每步平均收益”，不同深度的节点才可直接比较。
			const double reward_acc = props.reward_acc + raw.reward.value;
			const int depth = props.depth + 1;
			const double board_rate = (reward_acc + raw.eval.value - context->root_phi) / static_cast<double>(depth);
			// 攻击优先：主序是“每步平均攻击量”，盘面质量只作为次级 tie-break。
			const double attack_acc = props.attack_acc + static_cast<double>(status.attack);
			const double lines_acc = props.lines_acc + static_cast<double>(clear);
			const double attack_rate = attack_acc / static_cast<double>(depth);
			// 攻击效率（发送攻击 / 消行），+1 平滑避免 0 行时爆表；
			// 目标同时看“总攻击”和“攻击效率”，盘面质量只做极小的 tie-break。
			const double attack_eff = attack_acc / (lines_acc + 1.0);
			// 战略项：b2b 维持/打断 + 无消行时的 powerstack 蓄爆。
			double strategic = 0.0;
			const bool broke_b2b = props.status.b2b && clear > 0 && clear < 4
				&& status.tspin == TSpinType::None;
			if (status.b2b && clear == 0) {
				strategic += k_b2b_keep_bonus;
			}
			if (broke_b2b) {
				strategic -= k_b2b_break_penalty;
			}
			if (clear == 0) {
				strategic += k_powerstack_bonus * powerstack_metric(map_);
			}
			// “一击必杀”取向：单次最大攻击 + 盘面爆发潜力。
			strategic += k_max_hit_weight * static_cast<double>(status.max_attack);
			strategic += k_burst_weight * burst_potential(map_);
			const double normalized = attack_rate + 0.5 * attack_eff + board_rate * tetris_board_weight + strategic;

			Evaluator::ValueEx value{};
			value.value = normalized;
			value.spike = raw.reward.attack > 0 ? raw.reward.attack : 0;
			value.potential = raw.eval.value - context->root_phi;
			value.q_reward = reward_acc;

			EvalArgs props_{
				land_node,
				clear,
				status,
				raw,
				value,
				needSd,
				reward_acc,
				depth,
				attack_acc,
				lines_acc
			};
			new_tree = context->alloc_node(context, this, next_node, std::move(map_), _hold, _isHold, props_);
			if (!new_tree) goto end;
			new_tree->isHoldLock = _isHoldLock;
			context->count++;
			carry.container.push_back(new_tree);
		}
	end:
		return new_tree;
	}

	expading_result search(int ndx, int upAtt) {
		if (context->isOpenHold && !isHoldLock) {
			return search_hold(ndx, upAtt);
		}
		Child_Res carry(this);
		generateChildNodeAll(carry, Search::search(context->getNode(cur), map),
			false, hold, bool(isHold), ndx, upAtt);
		return expading_result{ ndx == context->nexts.size(), carry };
	}

	template<size_t select = 0>
	expading_result search_hold(int ndx, int upAtt) {
		Child_Res carry(this);
		if constexpr (select == 0) {
			if (hold == Piece::None) return search_hold<1>(ndx, upAtt);
			else return search_hold<2>(ndx, upAtt);
		}
		else if constexpr (select == 1) { //hold is none
			generateChildNodeAll(carry, Search::search(context->getNode(cur), map),
				false, hold, false, ndx, upAtt);
			if (std::size_t after = ndx; hold == Piece::None && after < context->nexts.size()) {
				auto take = context->nexts[after];
				if (take != cur) {
					generateChildNodeAll(carry, Search::search(context->getNode(take), map),
						false, cur, true, ndx + 1, upAtt);
				}
			}
		}
		else if constexpr (select == 2) { //has hold
			// 先尝试换 hold（cur != hold 时），再尝试直接用 cur。
			if (cur != hold) {
				generateChildNodeAll(carry, Search::search(context->getNode(hold), map),
					false, cur, true, ndx, upAtt);
			}
			generateChildNodeAll(carry, Search::search(context->getNode(cur), map),
				false, hold, false, ndx, upAtt);
		}
		return expading_result{ ndx == context->nexts.size(), carry };
	}


	static void modify_sorted_batch(std::vector<TreeNode*>& s, TreeNode* update_one, bool flag) {
		auto pos = std::find(s.begin(), s.end(), update_one);
		auto n = std::distance(s.begin(), pos);
		if (flag) {
			for (auto i = n; i + 1 < s.size(); ++i) {
				if (TreeNode::TreeNodeCompare(s[i + 1], s[i]))
					std::swap(s[i], s[i + 1]);
				else
					break;
			}
		}
		else {
			for (auto i = n; i > 0; --i) {
				if (TreeNode::TreeNodeCompare(s[i], s[i - 1]))
					std::swap(s[i], s[i - 1]);
				else
					break;
			}
		}
		return;
	}

	//#define USE_IS_BETTER
#ifdef USE_IS_BETTER
	bool is_better(const Evaluator::Value& lf, const Evaluator::Value& ri) {
		return lf.value < ri.value || lf.spike < ri.value;
	}
#endif

	void repropagate(TreeNode* start, std::vector<TreeNode*>* subs = nullptr) {
		//std::unique_lock guard(context->only_mtx);
		if (!start)
			return;
		context->is_repropating = true;
		auto node = start;
		auto assign_subs = [this](TreeNode* self, std::vector<TreeNode*>* src) {
			std::unique_lock lk(self->mtx, std::defer_lock);
			lk.lock();
			if (self == this && src) {
				self->children.swap(*src);
			}
			return lk;
			};
		for (std::unique_lock held = assign_subs(node, subs); node; node = node->parent) {
			TreeNode* parent = node->parent;
			if (node->children.empty()) {
				break;
			}
			if (node == start) {
				sort_children(node->children);
			}

			auto& it = node;
			// 子节点评估已经过“每步平均”归一化，父节点直接取最大值即可，
			// 不能再用 + it->props.raw.reward（那会把不同深度的价值再次叠加）。
			Evaluator::ValueEx improved = it->children.front()->props.evaluation;
			for (auto c = it->children.begin() + 1; c != it->children.end(); ++c) {
				improved.improve((*c)->props.evaluation);
			}

			if (node->props.evaluation != improved || node == start) {
				std::unique_lock upper(parent ? parent->mtx : context->mtx);
				node->props.evaluation = improved;
				if (parent) {
					sort_children(parent->children);
				}
				held = std::move(upper);
			}
			else {
				break;
			}
		}
	}

	void prune_death_path(TreeNode*& it) {
		for (std::unique_lock base(it->mtx); it; it = it->parent) {
			std::unique_lock guard(it->parent ? it->parent->mtx : it->context->mtx);
			if (it->parent) {
				std::erase(it->parent->children, it);
				it->context->count--;
				it->context->deads.back()->push(it);
				if (it->parent->children.empty()) {
					base = std::move(guard);
				}
				else {
					it = it->parent;
					break;
				}
			}
		}
	}

	bool extend(TreeNode* apex, int ndx, int upAtt, int depth) {
		bool result = false, expected = false;
		while (!occupied.compare_exchange_strong(expected, true)) {
			if (expected) {
				return false;
			}
		}
		if (auto it = this; leaf && cur != Piece::None) {
			// 诊断：统计访问次数与“子树已展开深度”（相对本节点）。
			visits.fetch_add(1, std::memory_order_relaxed);
			{
				int k = 0;
				for (TreeNode* n = this; n != nullptr; n = n->parent, ++k) {
					const int cand = depth - k;
					if (cand <= 0) {
						break;
					}
					int old = n->deepest.load(std::memory_order_relaxed);
					while (cand > old &&
						!n->deepest.compare_exchange_weak(old, cand, std::memory_order_relaxed)) {
					}
				}
			}
			if (auto&& [tail, carray] = search(ndx, upAtt); true) {
				/*if (visit_count > 0) {
					std::exit(-1);
				}*/
				/*sort_children(carray.container);
				{
					std::unique_lock lock(it->mtx);
					children.swap(carray.container);
				}*/
				if (carray.container.empty()) {
					prune_death_path(it);
				}
				else if (tail) {
					apex->list.push(it);
				}
				result = true;
				repropagate(it, &carray.container);
			}
			leaf = false;
			//visit_count++;
			goto out;
		}
		else {
			goto out;
		}
	out:
		occupied = false;
		return result;
	}


	std::vector<std::tuple<TetrisNode, bool>> get_candidates() {
		std::vector<std::tuple<TetrisNode, bool>> candidates;
		if (children.empty())
			return candidates;
		TreeNode* tree = this;
		while (!tree->children.empty()) {
			tree = tree->children.front();
			if (tree->props.land_node.type != Piece::None)
				candidates.emplace_back(tree->props.land_node, tree->isHold);
		}
		return candidates;
	}

	TreeContext::Result pick(int upAtt) {
		TreeNode* backup = nullptr;
		auto& childs = children;
		for (auto mv : childs) {
			if (upAtt == 0 || std::all_of(mv->map.top + 3, mv->map.top + 7, [&](auto h) {
				return upAtt - mv->props.status.attack + h <= 20;
				})) {
				backup = mv;
				break;
			}
			if (backup == nullptr)
				backup = mv;
			else if (prefer_select(backup, mv))
				backup = mv;
		}

		if (backup == nullptr) {
			return context->empty();
		}
		return { &backup->props.land_node, backup->isHold };
	}

	static bool prefer_select(const TreeNode* lhs, const TreeNode* rhs) {
		if (lhs->props.evaluation.spike == 0 && rhs->props.evaluation.spike == 0) {
			return lhs->props.raw.reward.attack < rhs->props.raw.reward.attack;
		}
		else if (lhs->props.evaluation.spike < rhs->props.evaluation.spike) {
			return true;
		}
		else
			return false;
	}
};


export class TetrisDelegator {
public:
	using TreeContext_t = TreeContext<TreeNode>;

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
		int opp_roof = 0;   // 对手盘面屋顶高度（对手感知）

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
			opp_roof = p.opp_roof;
			return *this;
		}
	};

	struct OutInfo {
		std::optional<TetrisNode> migrate;
		std::optional<TetrisNode> landpoint;
		std::string info;
		std::size_t nodeCounts;
		std::vector<std::tuple<TetrisNode, bool>> candidates;
		int pathCost;
	};

	struct Config {
		bool use_static = false;
		bool delete_byself = true;
		unsigned int thread_num = 1;
		unsigned int beam_width = 0;   // >0 = 固定宽度单次束搜索（对照实验）
		unsigned int mc_width = 128;  // 迭代加深的固定宽度（每层成本 ~ 半个预算，线程数可换来更深一层）
		unsigned int mc_seed = 0;      // MC 采样种子（不同 bot 用不同值，避免样本相关）
	};

	struct EvalArgs {
		using Eval = Evaluator<TreeContext_t>;
		Eval::BoardWeights board_weights;
		Eval::PlacementWeights placement_weights;

		static EvalArgs default_args() {
			return{
				Eval::BoardWeights::default_args(),
				Eval::PlacementWeights::default_args()
			};
		}
	};

private:
	Config cfg;
	std::optional<EvalArgs> eval_args;
	std::unique_ptr<TreeContext_t> context;
	std::unique_ptr<async::thread_pool> thread_pool;
	bool eval_args_freshed;

	// 首回合标定后整局复用的束宽（0 = 尚未标定）。
	std::size_t calibrated_width_ = 0;

	// 最近一次束搜索的决策与统计（供 suggest 使用）。
	std::vector<TetrisNode> beam_plan_;
	bool beam_is_hold_ = false;
	std::size_t beam_nodes_ = 0;
	std::size_t beam_width_ = 0;
	int beam_depth_ = 0;
	std::string beam_info_;

public:
	// =================================================================
	// 统一配置面：全部由 common::Property 管理（替代旧的 set_xxx / get_xxx）
	//     bot.thread_num = 4;                  // 写入
	//     unsigned n = bot.thread_num;         // 读取
	// =================================================================

	// 计算线程数（写入会重建线程池）。
	common::Property<unsigned int&> thread_num;
	// 是否复用已有的搜索树。
	common::Property<bool&> use_static;
	// 删除树时是否由自身负责。
	common::Property<bool&> delete_byself;
	// 评估权重。
	common::Property<EvalArgs&> board_weights;
	// 束宽：>0 时使用固定宽度（确定性实验用），0 表示走 Monte Carlo 采样。
	common::Property<unsigned int&> beam_width;
	// MC 采样时每个样本的束宽（越大单样本越准，但同样预算下样本数越少）。
	common::Property<unsigned int&> mc_width;
	// MC 采样种子（对抗/对照实验里给两个 bot 不同值）。
	common::Property<unsigned int&> mc_seed;

private:
	// 属性持有 lambda，移动之后必须重新绑定到新对象。
	void bind_properties() {
		thread_num = common::Property<unsigned int&>{
			[this] { return cfg.thread_num; },
			[this](const unsigned int& v) {
				cfg.thread_num = v == 0u ? 1u : v;
				thread_pool = std::make_unique<async::thread_pool>(cfg.thread_num);
			}
		};

		use_static = common::Property<bool&>{
			[this] { return cfg.use_static; },
			[this](const bool& v) { cfg.use_static = v; }
		};

		delete_byself = common::Property<bool&>{
			[this] { return cfg.delete_byself; },
			[this](const bool& v) {
				cfg.delete_byself = v;
				if (context) context->root.get_deleter().forbidden = v;
			}
		};

		board_weights = common::Property<EvalArgs&>{
			[this] { return eval_args ? *eval_args : EvalArgs::default_args(); },
			[this](const EvalArgs& v) {
				eval_args = v;
				eval_args_freshed = true;
			}
		};

		beam_width = common::Property<unsigned int&>{
			[this] { return cfg.beam_width; },
			[this](const unsigned int& v) { cfg.beam_width = v; }
		};

		mc_seed = common::Property<unsigned int&>{
			[this] { return cfg.mc_seed; },
			[this](const unsigned int& v) { cfg.mc_seed = v; }
		};

		mc_width = common::Property<unsigned int&>{
			[this] { return cfg.mc_width; },
			[this](const unsigned int& v) { cfg.mc_width = v == 0u ? 1u : v; }
		};
	}

	struct Task_manage {
		std::atomic<bool> complete;
		std::atomic<unsigned int> count;

		Task_manage(unsigned int task_count) :complete(false), count(task_count) {}

		void arrive() {
			--count;
			if (count.load() == 0) {
				complete = true;
				complete.notify_one();
			}
		}

		void wait() {
			complete.wait(false);
		}
	};

	TetrisDelegator(const Config& _cfg, const std::optional<EvalArgs>& _eval_args = EvalArgs{}) :
		cfg(_cfg),
		eval_args(_eval_args),
		context(std::make_unique<TreeContext<TreeNode>>(cfg.delete_byself)),
		thread_pool(std::make_unique<async::thread_pool>(cfg.thread_num)),
		eval_args_freshed(true)
	{
		bind_properties();
	}

public:
	TetrisDelegator() noexcept = delete;
	TetrisDelegator(const TetrisDelegator&) noexcept = delete;
	TetrisDelegator& operator=(const TetrisDelegator& p) noexcept = delete;

	TetrisDelegator(TetrisDelegator&& p) noexcept {
		cfg = p.cfg;
		eval_args.swap(p.eval_args);
		context.swap(p.context);
		thread_pool.swap(p.thread_pool);
		eval_args_freshed = p.eval_args_freshed;
		bind_properties();
	}

	TetrisDelegator& operator=(TetrisDelegator&& p) noexcept {
		cfg = p.cfg;
		eval_args.swap(p.eval_args);
		context.swap(p.context);
		thread_pool.swap(p.thread_pool);
		eval_args_freshed = p.eval_args_freshed;
		bind_properties();
		return *this;
	}

	static TetrisDelegator launch(const Config& cfg = { .use_static = true, .delete_byself = true, .thread_num = 1 }) {
		return TetrisDelegator{ cfg };
	}

	void run(const GameState& state, int limitTime, bool suppress_monitor_print = false) {
		auto& [dySpawn, upAtt, bag, cur, field, canHold, hold, b2b, combo, path_sd, opp_roof_in] = state;
		const unsigned int thread_num = cfg.thread_num;

#ifdef  CLASSIC
		auto dp = std::vector<Piece>();
		context->isOpenHold = false;
#else
		auto dp = std::vector(bag->begin(), bag->end());
#endif

		if (eval_args_freshed) {
			eval_args_freshed = false;
			if (eval_args) {
				context->evalutator.board_weights = eval_args->board_weights;
				context->evalutator.placement_weights = eval_args->placement_weights;
			}
		}

		context->opp_roof = static_cast<double>(opp_roof_in);

		beam_plan_.clear();
		beam_is_hold_ = false;
		beam_nodes_ = 0;
		beam_width_ = 0;
		beam_depth_ = 0;
		beam_info_.clear();

		// ---- 对照实验通道：固定宽度束搜索（cfg.beam_width > 0）----
		if (cfg.beam_width != 0) {
			auto parallel_for = [&](std::size_t n, auto&& body) {
				if (n == 0) {
					return;
				}
				if (thread_num <= 1 || n <= 2) {
					for (std::size_t i = 0; i < n; ++i) {
						body(i);
					}
					return;
				}
				std::vector<std::future<void>> pending;
				pending.reserve(n);
				for (std::size_t i = 0; i < n; ++i) {
					pending.push_back(thread_pool->enqueue([&body, i]() { body(i); }));
				}
				for (auto& f : pending) {
					f.get();
				}
				};

			context->root.reset(nullptr);
			context->createRoot(cur, field, dp, hold, canHold, b2b, static_cast<int>(combo), dySpawn);
			auto result = context->beam_search(cfg.beam_width, upAtt, parallel_for);
			if (result.depth > 0) {
				beam_plan_ = std::move(result.plan);
				beam_is_hold_ = result.is_hold;
				beam_nodes_ = result.nodes;
				beam_width_ = cfg.beam_width;
				beam_depth_ = result.depth;
				beam_info_ = std::format("beam w={} d={} v={:.1f}", cfg.beam_width, result.depth, result.value);
			}
			return;
		}

		// ---- Monte Carlo over the unknown future bag ----
		// 规则上只能看到 6 步（displayBag）；第 7 步之后是未知的 7-bag 排列。
		// 每次采样一个后续 bag 排列，跑一次定视界束搜索，把“根层每个落点的分数”累加，
		// 最后按平均分选首步 —— 算力越多，采样越多，期望值方差越小。
		auto parallel_for = [&](std::size_t n, auto&& body) {
			if (n == 0) {
				return;
			}
			const std::size_t workers = (std::min)(static_cast<std::size_t>(thread_num), n);
			if (workers <= 1) {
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
			};

		// ????????????????????????????
		// 100ms ?????400ms ?? 6 ? ?? ???????????????
		const std::size_t width = cfg.beam_width != 0 ? cfg.beam_width : cfg.mc_width;
		const auto budget = std::chrono::milliseconds(limitTime);
		const auto t_start = std::chrono::steady_clock::now();
		const int max_depth = static_cast<int>(dp.size());
		for (int depth = 1; depth <= max_depth; ++depth) {
			if (std::chrono::steady_clock::now() - t_start >= budget) {
				break;
			}
			context->root.reset(nullptr);
			context->createRoot(cur, field, dp, hold, canHold, b2b, static_cast<int>(combo), dySpawn);
			auto result = context->beam_search(width, upAtt, parallel_for, depth);
			const auto used = std::chrono::steady_clock::now() - t_start;
			if (used > budget) {
				break;   // ??????????????????
			}
			if (result.depth > 0) {
				beam_plan_ = std::move(result.plan);
				beam_is_hold_ = result.is_hold;
				beam_nodes_ = result.nodes;
				beam_width_ = width;
				beam_depth_ = result.depth;
				beam_info_ = std::format("id w={} d={} v={:.1f} t={}ms", width, result.depth, result.value,
					static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(used).count()));
			}
		}
		return;
	}

	std::size_t last_beam_width() const { return beam_width_; }
	std::size_t last_beam_depth() const { return static_cast<std::size_t>(beam_depth_); }

	std::optional<std::vector<Oper>> suggest(const GameState& state, OutInfo& out_info) {
		auto& [dySpawn, upAtt, bag, cur, field, canHold, hold, b2b, combo, path_sd, opp_roof_in] = state;
		auto& [migrate, landpoint, info, nodeCounts, candidates, pathCost] = out_info;

		std::optional<TetrisNode> best_node = std::nullopt;
		bool ishold = false;
		if (!beam_plan_.empty()) {
			best_node = beam_plan_.front();
			ishold = beam_is_hold_;
			candidates.clear();
			candidates.reserve(beam_plan_.size());
			for (auto& land : beam_plan_) {
				candidates.emplace_back(land, false);
			}
		}
		else {
			auto&& [node, hold_flag] = context->getBest(upAtt);
			if (node != nullptr) {
				best_node = *node;
				ishold = hold_flag;
			}
			candidates = context->get_candidates();
		}
		std::optional<std::vector<Oper>> path = std::nullopt;

#ifdef TIMER_MEASURE
		Timer timer;
#endif
		if (!best_node) {
			landpoint = std::nullopt;
			goto end;
		}
		if (!ishold) {
			migrate = cur, landpoint = *best_node;
			//#ifndef  CLASSIC
#ifdef TIMER_MEASURE
			timer.reset();
#endif
			path = Search::make_path(cur, *best_node, field, path_sd);
#ifdef TIMER_MEASURE
			pathCost = timer.elapsed<Timer::us>();
#endif
			//#endif
		}
		else {
			auto holdNode = TetrisNode::spawn(hold != Piece::None ? hold : bag()[0], &field(), dySpawn);
			migrate = holdNode, landpoint = *best_node;
			//#ifndef  CLASSIC
#ifdef TIMER_MEASURE
			timer.reset();
#endif
			path = Search::make_path(holdNode, *best_node, field, path_sd);
#ifdef TIMER_MEASURE
			pathCost = timer.elapsed<Timer::us>();
#endif
			if (path) {
				path->insert(path->begin(), Oper::Hold);
			}
			else {
				path = std::vector<Oper>{ Oper::Hold, Oper::HardDrop };
			}
			//#endif
		}
	end:
		if (!beam_plan_.empty()) {
			nodeCounts = beam_nodes_;
			info = beam_info_;
		}
		else {
			nodeCounts = context->count;
			info = context->info;
		}
		return path;
	}
};