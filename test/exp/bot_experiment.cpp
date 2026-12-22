// ============================================================================
//  bot_experiment —— 搜索收敛性 / 胜负的最小实验台（诊断用，不是单元测试）
//
//  仿 src/bot.cpp 的 Method::Demo 分支：就是跑真 bot 的 run/suggest/playPath，
//  只是去掉渲染，并支持固定种子与不同算力，便于做同分布对比。
//
//  用法：
//    bot_experiment --mode single --ms 100 --pieces 300 --seed 12345
//    bot_experiment --mode single --ms 200 --pieces 300 --seed 12345 --out r200.jsonl
//    bot_experiment --mode duel --a-ms 100 --b-ms 200 --matches 40 --seed 1000
//    bot_experiment --mode duel --a-threads 1 --b-threads 2 --matches 40 --seed 1000
//    bot_experiment --mode single --ms 100 --pieces 300 --budget 1600
//    bot_experiment --mode duel --a-budget 1600 --b-budget 800 --matches 40 --seed 1000
// ============================================================================
import std;

import Tetris;
import utils.console;
import utils.aver;
import utils.fatal_trap;

namespace {

struct Options {
	std::string mode = "single";
	int ms = 100;
	int a_ms = 100, b_ms = 100;
	bool a_ms_set = false, b_ms_set = false;
	int a_threads = 1, b_threads = 1;
	int budget = 1600;      // 每回合模拟次数上限（仍受 --ms 时间预算截断）
	int a_budget = 1600, b_budget = 1600;
	bool a_budget_set = false, b_budget_set = false;
	int pieces = 300;
	int matches = 20;
	unsigned seed = 12345u;
	std::string out;
	bool trace = false;
	bool complete = false;
	int complete_depth = 0;
};

Options parse(int argc, char** argv) {
	Options o;
	for (int i = 1; i < argc; ++i) {
		const std::string k = argv[i];
		auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string{}; };
		if (k == "--mode") o.mode = next();
		else if (k == "--ms") o.ms = std::stoi(next());
		else if (k == "--a-ms") { o.a_ms = std::stoi(next()); o.a_ms_set = true; }
		else if (k == "--b-ms") { o.b_ms = std::stoi(next()); o.b_ms_set = true; }
		else if (k == "--a-threads") o.a_threads = std::stoi(next());
		else if (k == "--b-threads") o.b_threads = std::stoi(next());
		else if (k == "--budget") o.budget = std::stoi(next());
		else if (k == "--a-budget") { o.a_budget = std::stoi(next()); o.a_budget_set = true; }
		else if (k == "--b-budget") { o.b_budget = std::stoi(next()); o.b_budget_set = true; }
		else if (k == "--pieces") o.pieces = std::stoi(next());
		else if (k == "--matches") o.matches = std::stoi(next());
		else if (k == "--seed") o.seed = static_cast<unsigned>(std::stoul(next()));
		else if (k == "--out") o.out = next();
		else if (k == "--trace") o.trace = true;
		else if (k == "--complete") o.complete = true;
		else if (k == "--complete-depth") o.complete_depth = std::stoi(next());
		else utils::console("unknown option: {}\n", k);
	}
	if (!o.a_ms_set) o.a_ms = o.ms;
	if (!o.b_ms_set) o.b_ms = o.ms;
	if (!o.a_budget_set) o.a_budget = o.budget;
	if (!o.b_budget_set) o.b_budget = o.budget;
	return o;
}

// 与 src/bot.cpp 的 MyTetris 等价，只是不画图。
class HeadlessBot : public TetrisGame {
public:
	using TetrisGame::map;
	using TetrisGame::dySpawn;
	using TetrisGame::gd;
	using TetrisGame::tn;
	using TetrisGame::restart;

	void caculateBot(const TetrisNode& start, const TetrisMap& field, const int limitTime) {
		// 规则：bag 只能看 6 步，不做任何越界预测。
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
			.path_sd = false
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
			fallbacks++;
		}
		nodeCounts = static_cast<int>(tag.nodeCounts);
		info = tag.info;
		migrate = tag.migrate;
		landpoint = tag.landpoint;
		pathCost = tag.pathCost;
		return *path;
	}

	void playPath(const std::optional<std::vector<Oper>>& path) {
		if (path) {
			for (auto& i : *path) {
				if (!opers(i)) {
					op_failures++;   // 计划中的操作执行失败 → 实际落点会偏离计划
				}
			}
		}
		else {
			if (!opers(Oper::HardDrop)) {
				op_failures++;
			}
		}
	}

	void setOpponent(TetrisGame* player) { opponent = player; }

	TetrisDelegator::GameState state{};
	TetrisDelegator bot = TetrisDelegator::launch({
		.thread_num = 1u
		});

	int nodeCounts{}, pathCost{}, fallbacks{}, op_failures{};
	std::string info;
	std::optional<TetrisNode> migrate, landpoint;

	// 记录每步决策，用于离线对比同一发牌序列下不同算力的选择。
	struct MoveRecord {
		int turn;
		std::string piece;
		Piece type;
		int x, y, rs;
		int nodes;
		std::size_t clears;
		std::size_t pieces_placed;
		bool dead;
		std::string tree_info;
		int hold_used;
		// 本步实际造成的攻击与消行（攻击效率 = 攻击 / 消行）。
		std::size_t attack = 0;
		std::size_t clear_delta = 0;
	};
	std::vector<MoveRecord> moves;
};

std::string land_text(const std::optional<TetrisNode>& n) {
	if (!n) {
		return "-";
	}
	return std::format("{}{},{},{}", to_string(n->type), n->x, n->y, n->rs);
}

int run_single(const Options& o) {
	std::ofstream out;
	if (!o.out.empty()) {
		out.open(o.out, std::ios::out | std::ios::trunc | std::ios::binary);
	}

	HeadlessBot b;
	b.bot.thread_num = static_cast<unsigned>(o.a_threads);
	b.bot.search_budget = static_cast<std::size_t>(o.a_budget);
	b.bot.complete_placements = o.complete;
	b.bot.complete_depth = static_cast<unsigned>(std::max(0, o.complete_depth));
	b.restart(o.seed);

	for (int turn = 0; turn < o.pieces && !b.gd.deaded; ++turn) {
		const Piece cur_piece = b.tn.type;
		const std::size_t prev_attack = b.gd.attack;
		const std::size_t prev_clear = b.gd.clear;
		b.caculateBot(o.ms);
		auto step = b.getStep();
		const auto land = b.landpoint;
		const bool hold_used = step && !step->empty() && step->front() == Oper::Hold;
		b.playPath(step);

		HeadlessBot::MoveRecord rec{
			turn, to_string(cur_piece), land ? land->type : Piece::None,
			land ? land->x : -1, land ? land->y : -1, land ? land->rs : -1,
			b.nodeCounts, b.gd.clear, b.gd.pieces, b.gd.deaded, b.info, hold_used ? 1 : 0,
			b.gd.attack - prev_attack, b.gd.clear - prev_clear
		};
		b.moves.push_back(rec);

		if (out) {
			// 统一走 utils::console（自带格式化）；wait() 保证异步队列落盘后再继续。
			utils::console(out,
				"{{\"t\":\"move\",\"turn\":{},\"piece\":\"{}\",\"land\":\"{}\",\"nodes\":{},\"clears\":{},\"placed\":{},\"dead\":{},\"atk\":{},\"lines\":{},\"info\":\"{}\"}}\n",
				turn, rec.piece, land_text(land), rec.nodes,
				rec.clears, rec.pieces_placed, rec.dead ? 1 : 0, rec.attack, rec.clear_delta, rec.tree_info).wait();
		}
	}

	const double eff = b.gd.clear == 0 ? 0.0 : static_cast<double>(b.gd.attack) / static_cast<double>(b.gd.clear);
	utils::console("[single] seed={} ms={} threads={} pieces={} clears={} attack={} eff={:.3f} dead={} avg_nodes={} fallbacks={} op_failures={}\n",
		o.seed, o.ms, o.a_threads, b.gd.pieces, b.gd.clear, b.gd.attack, eff, b.gd.deaded ? 1 : 0,
		b.moves.empty() ? 0 : (std::accumulate(b.moves.begin(), b.moves.end(), 0,
			[](int acc, const auto& m) { return acc + m.nodes; }) / static_cast<int>(b.moves.size())),
		b.fallbacks, b.op_failures);

	if (out) {
		utils::console(out,
			"{{\"t\":\"summary\",\"mode\":\"single\",\"seed\":{},\"ms\":{},\"threads\":{},\"pieces\":{},\"clears\":{},\"attack\":{},\"eff\":{:.4f},\"dead\":{}}}\n",
			o.seed, o.ms, o.a_threads, b.gd.pieces, b.gd.clear, b.gd.attack, eff, b.gd.deaded ? 1 : 0).wait();
	}
	return 0;
}

int run_duel(const Options& o) {
	std::ofstream out;
	if (!o.out.empty()) {
		out.open(o.out, std::ios::out | std::ios::trunc | std::ios::binary);
	}

	int wins_a = 0, wins_b = 0, draws = 0;
	std::size_t a_attack_all = 0, b_attack_all = 0, a_clear_all = 0, b_clear_all = 0;
	std::size_t a_turns_all = 0, b_turns_all = 0;
	for (int m = 0; m < o.matches; ++m) {
		const unsigned seed = o.seed + static_cast<unsigned>(m);

		HeadlessBot a, b;
		a.bot.thread_num = static_cast<unsigned>(o.a_threads);
		b.bot.thread_num = static_cast<unsigned>(o.b_threads);
		a.bot.search_budget = static_cast<std::size_t>(o.a_budget);
		b.bot.search_budget = static_cast<std::size_t>(o.b_budget);
		a.bot.complete_placements = o.complete;
		b.bot.complete_placements = o.complete;
		a.bot.complete_depth = static_cast<unsigned>(std::max(0, o.complete_depth));
		b.bot.complete_depth = static_cast<unsigned>(std::max(0, o.complete_depth));
		a.bot.search_seed = 1;
		b.bot.search_seed = 2;
		a.restart(seed);
		b.restart(seed);
		// 真实对战：互相发垃圾行（与 src/bot.cpp 的 Battle 模式一致）。
		a.setOpponent(&b);
		b.setOpponent(&a);

		int turn = 0;
		for (; turn < o.pieces && !a.gd.deaded && !b.gd.deaded; ++turn) {
			// 逐回合交替先手：避免“A 总是先手”把 A 的垃圾提前压给 B，造成系统性偏差。
			const bool a_first = (turn % 2 == 0);
			auto step_a = [&]() {
				a.caculateBot(o.a_ms);
				a.playPath(a.getStep());
				};
			auto step_b = [&]() {
				b.caculateBot(o.b_ms);
				b.playPath(b.getStep());
				};
			if (a_first) {
				step_a();
				if (a.gd.deaded) break;
				step_b();
			}
			else {
				step_b();
				if (b.gd.deaded) break;
				step_a();
			}
		}

		int w = 0; // 1=A, 2=B, 0=draw
		// 胜负：先看谁先死；都没死（到达手数上限）时按“发送攻击”再按消行判定，
		// 与目标一致（攻击优先），避免用消行数误判高攻击效率的一方。
		auto stronger = [](const HeadlessBot& x, const HeadlessBot& y) {
			if (x.gd.attack != y.gd.attack) return x.gd.attack > y.gd.attack;
			return x.gd.clear > y.gd.clear;
			};
		if (a.gd.deaded && !b.gd.deaded) w = 2;
		else if (b.gd.deaded && !a.gd.deaded) w = 1;
		else if (a.gd.attack == b.gd.attack && a.gd.clear == b.gd.clear) w = 0;
		else w = stronger(a, b) ? 1 : 2;

		if (w == 1) ++wins_a;
		else if (w == 2) ++wins_b;
		else ++draws;

		a_attack_all += a.gd.attack;
		b_attack_all += b.gd.attack;
		a_clear_all += a.gd.clear;
		b_clear_all += b.gd.clear;
		a_turns_all += static_cast<std::size_t>(turn);
		b_turns_all += static_cast<std::size_t>(turn);

		if (out) {
			utils::console(out,
				"{{\"t\":\"match\",\"match\":{},\"seed\":{},\"winner\":\"{}\",\"a_clears\":{},\"b_clears\":{},\"a_attack\":{},\"b_attack\":{},\"a_dead\":{},\"b_dead\":{},\"turns\":{},\"a_w\":{},\"b_w\":{}}}\n",
				m, seed, w == 1 ? "A" : (w == 2 ? "B" : "D"),
				a.gd.clear, b.gd.clear, a.gd.attack, b.gd.attack,
				a.gd.deaded ? 1 : 0, b.gd.deaded ? 1 : 0, turn, a.bot.last_root_actions(), b.bot.last_root_actions()).wait();
		}
	}

	const double a_eff = a_clear_all == 0 ? 0.0 : static_cast<double>(a_attack_all) / static_cast<double>(a_clear_all);
	const double b_eff = b_clear_all == 0 ? 0.0 : static_cast<double>(b_attack_all) / static_cast<double>(b_clear_all);
	const double a_atk_per_turn = a_turns_all == 0 ? 0.0 : static_cast<double>(a_attack_all) / static_cast<double>(a_turns_all);
	const double b_atk_per_turn = b_turns_all == 0 ? 0.0 : static_cast<double>(b_attack_all) / static_cast<double>(b_turns_all);

	utils::console("[duel] A(ms={},thr={}) vs B(ms={},thr={}) matches={} -> A:{} B:{} draw:{} | atk A={}/B={} eff A={:.3f}/B={:.3f} atkPerTurn A={:.3f}/B={:.3f}\n",
		o.a_ms, o.a_threads, o.b_ms, o.b_threads, o.matches, wins_a, wins_b, draws,
		a_attack_all, b_attack_all, a_eff, b_eff, a_atk_per_turn, b_atk_per_turn);

	if (out) {
		utils::console(out,
			"{{\"t\":\"duel_summary\",\"a_ms\":{},\"b_ms\":{},\"a_threads\":{},\"b_threads\":{},\"matches\":{},\"a_wins\":{},\"b_wins\":{},\"draws\":{},\"a_attack\":{},\"b_attack\":{},\"a_eff\":{:.4f},\"b_eff\":{:.4f}}}\n",
			o.a_ms, o.b_ms, o.a_threads, o.b_threads, o.matches, wins_a, wins_b, draws,
			a_attack_all, b_attack_all, a_eff, b_eff).wait();
	}
	return 0;
}

}  // namespace

int main(int argc, char** argv) {
	utils::fatal::Install();
	utils::log().prefix = "[exp] ";
	utils::log().cout_color = "";

	const Options o = parse(argc, argv);
	utils::console("mode={} ms={} a_ms={} b_ms={} threads={}/{} pieces={} matches={} seed={}\n",
		o.mode, o.ms, o.a_ms, o.b_ms, o.a_threads, o.b_threads, o.pieces, o.matches, o.seed);

	if (o.mode == "duel") {
		return run_duel(o);
	}
	return run_single(o);
}