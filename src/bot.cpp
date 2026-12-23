// ============================================================================
//  bot_demo —— 双人对战 / 自动演示（精简版，全打印走 utils::console）
// ============================================================================
import std;
import Tetris;
import utils.console;
import utils.aver;

class MyTetris : public TetrisGame {
public:
	using TetrisGame::map;
	using TetrisGame::dySpawn;
	using TetrisGame::gd;
	using TetrisGame::restart;

	void drawField_with(std::ostream& os) const {
		const int upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0;
		const auto& pts = gd.pieceChanges;
		auto it = pts.begin();
		for (int y = (std::min)(19, map.height - 1); y >= 0; --y) {
			os << std::setw(2) << y << " ";
			for (int x = 0; x < map.width; ++x) {
				if (it != pts.end() && it->y == y && it->x == x) { os << (map(x, y) ? "//" : "  "); ++it; }
				else os << (map(x, y) ? (map.colorDatas[y][x] == Piece::Trash ? "||" : "[]") : "  ");
			}
			os << (y < upAtt ? "#\n" : " \n");
		}
		std::ostringstream out;
		out << tn.type << ' ';
		for (auto p : rS.displayBag) out << to_string(p);
		out << '[' << (hS.type != Piece::None ? to_string(hS.type) : "") << ']';
		os << "  " << std::left << std::setw(24) << out.str() << "\033[0K\n"
			<< "  piece:" << std::setw(21) << gd.pieces << "\033[0K\n"
			<< "  info:" << std::left << std::setw(21) << info << "\033[0K\n"
			<< "  attack:" << std::setw(21) << gd.attack << "\033[0K\n"
			<< "  nodes:" << std::setw(21) << nodeCounts << "\033[0K\n";
	}

	void caculateBot(int limitTime) {
		std::vector<Piece> dp(rS.displayBag.begin(), rS.displayBag.begin() + (std::min)(std::size_t{ 6 }, rS.displayBag.size()));
		state = TetrisDelegator::GameState{
			.dySpawn = dySpawn,
			.upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0,
			.bag = std::move(dp), .cur = tn, .field = &map,
			.canHold = hS.able, .hold = hS.type, .b2b = gd.b2b > 0, .combo = gd.combo, .path_sd = false
		};
		bot.run(state, limitTime);
	}

	void stepBot(int limitTime) {
		caculateBot(limitTime);
		TetrisDelegator::OutInfo tag{};
		state.upAtt = std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0;
		auto path = bot.suggest(state, tag);
		nodeCounts = static_cast<int>(tag.nodeCounts);
		info = std::move(tag.info);
		if (path && !path->empty()) for (Oper op : *path) opers(op);
		else opers(Oper::HardDrop);
	}

	void setOpponent(TetrisGame* p) noexcept { opponent = p; }

	std::string info;
	int nodeCounts = 0;
	TetrisDelegator::GameState state{};
	TetrisDelegator bot = TetrisDelegator::launch({ .thread_num = 1u });
};

int main() {
	struct Player { MyTetris unit{}; std::size_t wins = 0; } player[2];
	player[0].unit.bot.thread_num = 1;
	player[1].unit.bot.thread_num = 2;
	player[0].unit.setOpponent(&player[1].unit);
	player[1].unit.setOpponent(&player[0].unit);

	struct CursorGuard {
		CursorGuard() { utils::console("\033[?25l\033[2J\033[1;1H"); }
		~CursorGuard() { utils::console("\033[?25h"); }
	} cursor;

	constexpr int matches = 1000, cal_time = 100;
	const char* spin = "\\|/-";
	for (int i = 0, idx = 0; i < matches; ++i) {
		for (auto& p : player) p.unit.restart();
		while (!player[0].unit.gd.deaded && !player[1].unit.gd.deaded) {
			auto f0 = std::async(std::launch::async, [&] { player[0].unit.caculateBot(cal_time); });
			auto f1 = std::async(std::launch::async, [&] { player[1].unit.caculateBot(cal_time); });
			f0.get(); f1.get();
			for (auto& p : player) {
				TetrisDelegator::OutInfo tag{};
				auto path = p.unit.bot.suggest(p.unit.state, tag);
				p.unit.nodeCounts = static_cast<int>(tag.nodeCounts);
				p.unit.info = std::move(tag.info);
				if (path && !path->empty()) for (Oper op : *path) p.unit.opers(op);
				else p.unit.opers(Oper::HardDrop);
			}
			std::stringstream os0, os1;
			player[0].unit.drawField_with(os0);
			player[1].unit.drawField_with(os1);
			std::string frame = "\033[1;1H";
			for (std::string l0, l1; std::getline(os0, l0); ) {
				std::getline(os1, l1);
				frame += l0 + "\t" + l1 + "\n";
			}
			utils::console("{}{} process: {}/{}\033[0K\np1({}) won: {} {}\033[0K\np2({}) won: {} {}\033[0K\n",
				frame, spin[idx++ & 3], i, matches,
				static_cast<unsigned>(player[0].unit.bot.thread_num), player[0].wins, player[0].unit.gd.clearTextInfo,
				static_cast<unsigned>(player[1].unit.bot.thread_num), player[1].wins, player[1].unit.gd.clearTextInfo);
		}
		player[0].wins += player[1].unit.gd.deaded;
		player[1].wins += player[0].unit.gd.deaded;
	}
	utils::console("\033[2J\033[1;1Htotal games: {}\n1-thread won: {}\n2-thread won: {}\n",
		matches, player[0].wins, player[1].wins);
	return 0;
}
