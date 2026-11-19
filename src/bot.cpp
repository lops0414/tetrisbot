// ============================================================================
//  bot_demo —— 双人对战演示 / 自动演示
//
//  规则：
//    * 本文件是普通 TU（import 使用方），只允许 import，不得 include 任何头文件。
//    * 一切打印走 utils::console（异步 + 格式化），禁止直接用 std::cout / std::cerr。
//    * 一切断言走 aver::verify。
// ============================================================================
import std;

import Tetris;
import utils.console;
import utils.aver;

struct EvalArgs {
	using Evaluator = Evaluator<TreeContext<TreeNode>>;
	Evaluator::BoardWeights board_weights;
	Evaluator::PlacementWeights placement_weights;
};

class MyTetris : public TetrisGame {
public:

	using TetrisGame::map;
	using TetrisGame::dySpawn;
	using TetrisGame::gd;
	using TetrisGame::restart;

	void init(const EvalArgs& args) {
		restart();
		evalArgs = args;
	}

	void drawField_with(std::ostream& os) {
		auto upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0;
		auto& points = gd.pieceChanges;
		auto it = points.begin();
		auto h = map.height >= 20 ? 19 : map.height - 1;
		for (int y = h; y >= 0; --y) {//draw field
			os << std::setw(2) << y << " ";
			for (int x = 0; x < map.width; x++)
			{
				if (it != points.end() && it->y == y && it->x == x) {
					if (map(it->x, it->y))
						os << "//";
					++it;
				}
				else {
					os << (map(x, y) == 1 ? (map.colorDatas[y][x] == Piece::Trash ? "||" : "[]") : "  ");
				}
			}
			if (y < upAtt) os << "#";
			else os << " ";
			os << "\n";
		}

		{
			std::ostringstream out;

			out << tn.type << " ";
			for (auto& one : rS.displayBag)
				out << to_string(one);
			out << "[";
			if (hS.type != Piece::None)
				out << hS.type;
			out << "]";

			os << "  " << std::left << std::setw(map.width * 2 + 1 + 3) << out.str() << "\033[0K\n";
		}

		os << "  piece:" << std::setw(map.width * 2 + 1) << gd.pieces << "\033[0K\n";
		os << "  info:" << std::left << std::setw(map.width * 2 + 1) << info << "\033[0K\n";
		os << "  attack:" << std::setw(map.width * 2 + 1) << gd.attack << "\033[0K\n";
		os << "  nodes:" << std::setw(map.width * 2 + 1) << nodeCounts << "\033[0K\n";
	};

	void Draw() {
		std::ostringstream os;

		auto drawField = [&]() {
			auto& points = gd.pieceChanges;
			auto it = points.begin();
			auto h = map.height >= 20 ? 19 : map.height - 1;
			for (int y = h; y >= 0; --y) {//draw field
				if (y < 10)
					os << " ";
				os << y << " ";
				for (int x = 0; x < map.width; x++)
				{
					if (it != points.end() && it->y == y && it->x == x) [[unlikely]] {
						if (map(it->x, it->y))
							os << "//";
						++it;
						}
					else [[likely]] {
						os << (map(x, y) == 1 ? "[]" : "  ");
						}
				}
				os << "\n";
			}
			};

		auto drawStatus = [&]() {
			os << "\n";
			os << tn.type << " ";
			for (auto& one : rS.displayBag)
				os << to_string(one);
			os << "[";
			if (hS.type != Piece::None)
				os << hS.type;
			os << "]";
			os << " found:" << nodeCounts << "\033[0K\n";
			os << "b2b:" << (gd.b2b > 0) << " combo:" << gd.combo
				<< " clear_lines:" << gd.clear << " pieces:" << gd.pieces << "\033[0K\n";
#ifdef SHOW_PATH
			os << *migrate << " -> " << *landpoint << "\033[0K\n";
			os << "[" << pathCost << "us] path:" << pathStr << "\033[0K\n";
#endif
			os << gd.clearTextInfo << "\033[0K\n";
			if (!info.empty())
				os << "info:" << info << "\033[0K\n";
			};

		drawField();
		drawStatus();

		utils::console("{}", os.str());
	}

	const TetrisNode& cur() {
		return tn;
	}

	void callBot(const int limitTime) {
		caculateBot(tn, map, limitTime);
		auto action = getStep();
		playPath(action);
	}

	void caculateBot(const TetrisNode& start, const TetrisMap& field, const int limitTime) {
		auto dp = std::vector(rS.displayBag.begin(), rS.displayBag.begin() + 6);
		state = TetrisDelegator::GameState{
			.dySpawn = dySpawn,
			.upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0,
			.bag = dp,
			.cur = start,
			.field = &field,
			.canHold = hS.able,
			.hold = hS.type,
			.b2b = !!gd.b2b,
			.combo = gd.combo,
			.path_sd = false,
			.opp_roof = opponent != nullptr ? opponent->field_roof() : 0
		};
		bot.run(state, limitTime);
	}

	void caculateBot(const int limitTime) {
		caculateBot(tn, map, limitTime);
	}

	std::optional<std::vector<Oper>> getStep() {
		TetrisDelegator::OutInfo tag{};
		state.upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0;
		auto path = bot.suggest(state, tag);
		if (!path) {
			path = std::vector<Oper>{ Oper::HardDrop };
		}
		//pull information
		nodeCounts = tag.nodeCounts;
		info = tag.info;
		migrate = tag.migrate;
		landpoint = tag.landpoint;
		pathCost = tag.pathCost;
		return *path;
	}

	void lock_simple() {
		auto [pieceChanges, clear] = tn.attachs(map);
		std::sort(pieceChanges.begin(), pieceChanges.end(), [](auto& lhs, auto& rhs) {
			return lhs.y == rhs.y ? lhs.x < rhs.x : lhs.y > rhs.y; });
		for (auto it = pieceChanges.begin(); !clear.empty() && it != pieceChanges.end(); ) {
			auto dec = 0;
			auto del = false;
			for (auto n : clear) {
				if (it->y == n) {
					del = true;
					break;
				}
				else if (it->y > n) dec++;
			}
			if (del) it = pieceChanges.erase(it);
			else {
				if (it == pieceChanges.begin() && dec == 0) break;
				it->y -= dec; ++it;
			}
		}
		gd.pieceChanges = std::move(pieceChanges);
		gd.clear += clear.size();
		gd.pieces++;
		tn = gen_piece(rS.getOne());
	}

	void playPath(const std::optional<std::vector<Oper>>& path) {
		if (path) {
#ifdef SHOW_PATH
			pathStr = to_string(*path);
#endif
			for (auto& i : *path) {
				opers(i);
			}
		}
		else {
			opers(Oper::HardDrop);
		}
	}

	void setOpponent(TetrisGame* player) {
		opponent = player;
	}

	std::string pathStr, info;
	int nodeCounts{}, pathCost{};
	std::optional<TetrisNode> migrate, landpoint;
	EvalArgs evalArgs;
	TetrisDelegator::GameState state{};
	TetrisDelegator bot = TetrisDelegator::launch({
		.use_static = true,
		.delete_byself = true,
		.thread_num = 1u
		});
};

int main() {
	enum class Method :int { Battle = 1, Demo };
	constexpr Method run_method = static_cast<Method>(1);
	if constexpr (run_method == Method::Battle) {
		struct Player {
			MyTetris unit{};
			std::size_t wins{ 0 };
		}player[2];

		auto render_field = [&]() {
			std::stringstream os[2];
			player[0].unit.drawField_with(os[0]);
			player[1].unit.drawField_with(os[1]);
			std::string frame = "\033[1;1H";
			for (std::string line; std::getline(os[0], line);) {
				frame += line;
				std::getline(os[1], line);
				frame += "\t" + line + "\n";
			}
			utils::console("{}", frame);
		};

		//set args
		player[0].unit.bot.thread_num = 1;
		player[1].unit.bot.thread_num = 2;

		player[0].unit.setOpponent(&player[1].unit);
		player[1].unit.setOpponent(&player[0].unit);

		auto matches = 1000, cal_time = 100;
		const char* sign = "\\|/-";
		int idx = 0;
		bool render = true;

		struct CursorManage {
			CursorManage() { utils::console("\033[?25l"); }
			~CursorManage() { utils::console("\033[?25h"); }
		} cursor;

		utils::console("\033[2J\033[1;1H");
		auto make_action = [](auto&& player, auto time) {
			player.unit.caculateBot(time);
			auto action = player.unit.getStep();
			player.unit.playPath(action);
			};

		constexpr bool par_turn = true;
		for (auto i = 0; i < matches; i++) {
			for (auto& p : player) {
				p.unit.restart();
			}
			while (!player[0].unit.gd.deaded && !player[1].unit.gd.deaded) {
				if constexpr (par_turn) {
					std::vector<std::future<void>> exec;
					for (auto& p : player) {
						exec.emplace_back(std::async(std::launch::async, [&]() { p.unit.caculateBot(cal_time); }));
					}
					for (auto& task : exec) {
						task.get();
					}
					for (auto& p : player) {
						auto action = p.unit.getStep();
						p.unit.playPath(action);
					}
				}
				else {
					for (auto& p : player) {
						make_action(p, cal_time);
					}
				}
				if (render) render_field();
				else utils::console("\033[1;1H");

				utils::console("{}", sign[idx]);
				utils::console(" process: {}/{}\033[0K\n", i, matches);
				utils::console("\033[0Kplayer@1  use  {} thread{} won: {}  {}\033[0K\n",
					static_cast<unsigned>(player[0].unit.bot.thread_num),
					(!render ? std::format("found nodes : {}", player[0].unit.nodeCounts) : std::string{}),
					player[0].wins, player[0].unit.gd.clearTextInfo);
				utils::console("\033[0Kplayer@2  use  {} thread{} won: {}  {}\033[0K\n",
					static_cast<unsigned>(player[1].unit.bot.thread_num),
					(!render ? std::format("found nodes : {}", player[1].unit.nodeCounts) : std::string{}),
					player[1].wins, player[1].unit.gd.clearTextInfo);
				idx++;
				idx &= 3;
			}
			player[0].wins += player[1].unit.gd.deaded;
			player[1].wins += player[0].unit.gd.deaded;
		}
		utils::console("\033[2J\033[1;1H");
		utils::console("total games: {}\n 1 thread won: {}\n 2 thread won: {}\n",
			matches, player[0].wins, player[1].wins);
	}
	else if constexpr (run_method == Method::Demo) {
		MyTetris unit{};
		auto time = 100;
		unit.bot.thread_num = 4;
		while (true) {
			unit.caculateBot(time);
			auto action = unit.getStep();
			unit.playPath(action);
			utils::console("\033[1;1H");
			unit.Draw();
		}
	}
	return 0;
}