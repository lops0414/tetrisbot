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

extern "C" void ref_stage6a();
extern "C" void ref_stage6b();
extern "C" void ref_stage6c();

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
	std::string nnue_path;
	std::string gen_data;
	int games = 1;
	std::string stage;
	int expand_depth = 0;
	int expand_samples = 3;
	bool no_hold = false;
	int eval_games = 0;
	int eval_budget = 400;
	std::string live_out;
	bool eval_garbage = true;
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
		else if (k == "--nnue") o.nnue_path = next();
		else if (k == "--gen-data") o.gen_data = next();
		else if (k == "--games") o.games = std::stoi(next());
		else if (k == "--stage6a") o.stage = "6a";
		else if (k == "--stage6b") o.stage = "6b";
		else if (k == "--stage6c") o.stage = "6c";
		else if (k == "--expand-depth") o.expand_depth = std::stoi(next());
		else if (k == "--expand-samples") o.expand_samples = std::stoi(next());
		else if (k == "--no-hold") o.no_hold = true;
		else if (k == "--eval-games") o.eval_games = std::stoi(next());
		else if (k == "--eval-budget") o.eval_budget = std::stoi(next());
		else if (k == "--live-out") o.live_out = next();
		else if (k == "--eval-sprint") o.eval_garbage = false;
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

int run_single(const Options& o, const NNUEEngine* nn = nullptr) {
	std::ofstream out;
	if (!o.out.empty()) {
		out.open(o.out, std::ios::out | std::ios::trunc | std::ios::binary);
	}

	HeadlessBot b;
	pw::reset_legal_stats();
	b.bot.thread_num = static_cast<unsigned>(o.a_threads);
	b.bot.search_budget = static_cast<std::size_t>(o.a_budget);
	b.bot.nnue = nn;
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
	utils::console("[single] seed={} ms={} threads={} pieces={} clears={} attack={} eff={:.3f} dead={} avg_nodes={} last_sims={} last_expanded={} fallbacks={} op_failures={}\n",
		o.seed, o.ms, o.a_threads, b.gd.pieces, b.gd.clear, b.gd.attack, eff, b.gd.deaded ? 1 : 0,
		b.moves.empty() ? 0 : (std::accumulate(b.moves.begin(), b.moves.end(), 0,
			[](int acc, const auto& m) { return acc + m.nodes; }) / static_cast<int>(b.moves.size())),
		b.bot.last_sims(), b.bot.last_expanded(), b.fallbacks, b.op_failures);
	{
		const auto [calls, acts] = pw::legal_stats();
		utils::console("legal_calls={} legal_actions={} ", calls, acts);
	}

	if (out) {
		utils::console(out,
			"{{\"t\":\"summary\",\"mode\":\"single\",\"seed\":{},\"ms\":{},\"threads\":{},\"pieces\":{},\"clears\":{},\"attack\":{},\"eff\":{:.4f},\"dead\":{}}}\n",
			o.seed, o.ms, o.a_threads, b.gd.pieces, b.gd.clear, b.gd.attack, eff, b.gd.deaded ? 1 : 0).wait();
	}
	return 0;
}

int run_duel(const Options& o, const NNUEEngine* nn = nullptr) {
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
		a.bot.search_seed = 1;
		b.bot.search_seed = 2;
		a.bot.nnue = nn;
		b.bot.nnue = nn;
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

int run_gen_data(const Options& o, const NNUEEngine* nn) {
	NNUEEngine writer;
	if (!writer.open_writer(o.gen_data)) {
		utils::console("gen-data open failed: {} ", o.gen_data);
		return 1;
	}
	struct StepRec {
		std::vector<pw::TetrisEnv::SampleSnap> cands;
		std::size_t chosen = 0;
		float reward = 0.0f;
	};
	std::uint32_t gid = 0;
	auto flush_episode = [&](const std::vector<StepRec>& traj, float terminal) {
		float G = terminal;
		for (int t = static_cast<int>(traj.size()) - 1; t >= 0; --t) {
			G = traj[t].reward + 0.92f * G;
			const float real_v = std::clamp(G / 6.0f, -5.0f, 5.0f);
			const auto& cs = traj[t].cands;
			if (cs.size() < 2) continue;
			const float chosen = cs[traj[t].chosen].mcts_v;
			++gid;
			for (const auto& sn : cs) {
				const float anchored = real_v + (sn.mcts_v - chosen);
				const float vt = std::clamp(0.5f * anchored + 0.5f * sn.mcts_v, -5.0f, 5.0f);
				writer.write_sample(sn.rows, sn.cur, sn.hold, sn.nq, sn.b2b, sn.cmb, sn.pend, sn.mh, sn.meta, vt, sn.pol, gid);
			}
		}
	};
	auto record_step = [&](TreeContext& tree, pw::TetrisEnv& env, std::vector<StepRec>& traj) -> int {
		TreeContext::Config cfg{};
		cfg.budget = static_cast<std::size_t>(o.a_budget);
		cfg.seed = o.seed + gid;
		auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::hours(1));
		if (!result.found || result.roots.empty()) return 0;
		std::size_t sv = 0;
		for (const auto& st : result.roots) sv += st.visits;
		StepRec rec{};
		if (result.roots.size() >= 2 && sv) {
			const double base = env.acc_base();
			const std::size_t K = (std::min)(std::size_t(16), result.roots.size());
			for (std::size_t k = 0; k < K; ++k) {
				auto copy = env;
				copy.step(result.roots[k].action);
				if (result.roots[k].action == result.best) rec.chosen = k;
				const float mv = static_cast<float>(std::clamp((result.roots[k].ci.mean - base) / 10.0, -5.0, 5.0));
				rec.cands.push_back(copy.make_snap(mv, static_cast<float>(result.roots[k].visits) / static_cast<float>(sv)));
			}
		}
		const auto pre_sent = env.total_sent(), pre_can = env.total_canceled(), pre_b2b = env.b2b_hits();
		const int sent = env.step_and_get_sent(result.best);
		rec.reward = static_cast<float>(env.total_sent() - pre_sent)
			+ 0.85f * static_cast<float>(env.total_canceled() - pre_can)
			+ (env.b2b_hits() > pre_b2b ? 0.35f : 0.0f);
		traj.push_back(std::move(rec));
		return sent;
	};
	auto make_known = [&](std::mt19937& rng) {
		std::array<Piece, 7> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
		std::shuffle(bag.begin(), bag.end(), rng);
		return std::vector<Piece>(bag.begin(), bag.end());
	};
	for (int g = 0; g < o.games; ++g) {
		std::mt19937 rng(static_cast<unsigned>(o.seed + g));
		const int mode = g % 3;
		if (mode == 1) {
			auto k1 = make_known(rng), k2 = k1;
			const Piece c1 = k1.front(); k1.erase(k1.begin());
			const Piece c2 = k2.front(); k2.erase(k2.begin());
			TetrisMap m1(10, 40), m2(10, 40);
			pw::TetrisEnv p1(m1, c1, Piece::None, true, k1, 0, 0, 0, 0, o.seed + g, nn);
			pw::TetrisEnv p2(m2, c2, Piece::None, true, k2, 0, 0, 0, 0, o.seed + g + 1, nn);
			TreeContext t1, t2;
			std::vector<StepRec> tr1, tr2;
			for (int s = 0; s < o.pieces && !p1.is_terminal() && !p2.is_terminal(); ++s) {
				const int s1 = record_step(t1, p1, tr1), s2 = record_step(t2, p2, tr2);
				if (s1 > 0) p2.receive_garbage(s1);
				if (s2 > 0) p1.receive_garbage(s2);
			}
			const float b1 = p1.is_terminal() ? -10.0f : (p2.is_terminal() ? 8.0f : (p1.net() >= p2.net() ? 2.0f : -2.0f));
			const float b2 = p2.is_terminal() ? -10.0f : (p1.is_terminal() ? 8.0f : (p2.net() >= p1.net() ? 2.0f : -2.0f));
			flush_episode(tr1, b1); flush_episode(tr2, b2);
		}
		else {
			TetrisMap map(10, 40);
			if (mode == 2) {
				for (int y = 0; y < 8; ++y) {
					std::uint64_t row = 0;
					for (int x = 0; x < 10; ++x) if ((rng() % 100) < 70) row |= 1ULL << x;
					map.set_row(y, row);
				}
				map.update();
			}
			auto known = make_known(rng);
			const Piece cur = known.front(); known.erase(known.begin());
			pw::TetrisEnv env(map, cur, Piece::None, true, known, 0, 0, 0, 0, o.seed + g, nn);
			TreeContext tree;
			std::vector<StepRec> traj;
			for (int s = 0; s < o.pieces && !env.is_terminal(); ++s) {
				const int sent = record_step(tree, env, traj);
				if (mode == 2 && sent > 0 && !env.is_terminal()) env.receive_garbage(sent);
			}
			flush_episode(traj, env.is_terminal() ? -10.0f : 1.0f);
		}
	}
	const auto total = writer.close_writer();
	utils::console("gen-data samples={} groups={} path={} ", total, gid, o.gen_data);
	return 0;
}

std::vector<Piece> make_bag(std::mt19937& rng) {
	std::array<Piece, 7> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	std::shuffle(bag.begin(), bag.end(), rng);
	return std::vector<Piece>(bag.begin(), bag.end());
}

int run_eval(const Options& o, const NNUEEngine* nn) {
	double sum_app = 0, sum_b2b = 0, sum_t2 = 0, sum_t3 = 0, sum_combo = 0, sum_pc = 0, sum_holes = 0, sum_mh = 0, sum_burst = 0, sum_cancel = 0;
	int survived = 0;
	std::ofstream live;
	if (!o.live_out.empty()) live.open(o.live_out, std::ios::out | std::ios::trunc);
	for (int g = 0; g < o.eval_games; ++g) {
		std::mt19937 rng(static_cast<unsigned>(o.seed + g));
		auto bag = make_bag(rng);
		const Piece cur = bag.front();
		bag.erase(bag.begin());
		TetrisMap map(10, 40);
		pw::TetrisEnv env(map, cur, Piece::None, true, bag, 0, 0, 0, 0, o.seed + g, nn);
		TreeContext tree;
		TreeContext::Config cfg{};
		cfg.budget = static_cast<std::size_t>(o.eval_budget);
		cfg.seed = o.seed + g;
		while (!env.is_terminal() && env.pieces() < 300) {
			auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
				std::chrono::steady_clock::now() + std::chrono::hours(1));
			if (!result.found) break;
			const int sent = env.step_and_get_sent(result.best);
			if (o.eval_garbage && sent > 0 && !env.is_terminal()) env.receive_garbage(sent);
			if (live) {
				const auto rows = env.rows20();
				const auto nq = env.next_ids();
				live << "{\"game\":" << g << ",\"move\":" << env.pieces() << ",\"rows\":[";
				for (int y = 0; y < 20; ++y) live << (y ? "," : "") << rows[y];
				live << "],\"cur\":" << pw::piece_id(env.current_piece())
					<< ",\"hold\":" << pw::piece_id(env.hold_piece())
					<< ",\"nq\":[" << int(nq[0]) << "," << int(nq[1]) << "," << int(nq[2])
					<< "," << int(nq[3]) << "," << int(nq[4]) << "]"
					<< ",\"atk\":" << env.total_attack()
					<< ",\"sent\":" << env.total_sent()
					<< ",\"app\":" << env.app()
					<< ",\"b2b\":" << env.b2b_pct()
					<< ",\"t2\":" << env.t2()
					<< ",\"t3\":" << env.t3()
					<< ",\"combo\":" << env.max_combo()
					<< ",\"holes\":" << env.holes()
					<< ",\"mh\":" << env.max_height() << "}" << std::endl;
				live.flush();
			}
		}
		const double app = env.app();
		const double b2b = env.b2b_pct();
		const double t2 = env.pieces() ? 100.0 * double(env.t2()) / double(env.pieces()) : 0.0;
		const double t3 = env.pieces() ? 100.0 * double(env.t3()) / double(env.pieces()) : 0.0;
		sum_app += app; sum_b2b += b2b; sum_t2 += t2; sum_t3 += t3;
		sum_combo += double(env.max_combo()); sum_pc += double(env.pc_count());
		sum_holes += double(env.holes()); sum_mh += double(env.max_height());
		sum_burst += double(env.max_attack()); sum_cancel += env.cancel_rate();
		if (!env.is_terminal()) ++survived;
		utils::console("EVAL game={} pcs={} atk={} sent={} app={:.4f} b2b={:.2f} t2_100={:.2f} t3_100={:.2f} t4={} pc={} combo={} burst={} cancel={:.3f} holes={} mh={} dead={} ",
			g, env.pieces(), env.total_attack(), env.total_sent(), app, b2b, t2, t3,
			env.tetrises(), env.pc_count(), env.max_combo(), env.max_attack(), env.cancel_rate(), env.holes(), env.max_height(), env.is_terminal() ? 1 : 0);
	}
	const double n = (std::max)(1, o.eval_games);
	utils::console("EVAL_SUMMARY games={} app={:.4f} b2b={:.2f} t2_100={:.2f} t3_100={:.2f} combo={:.2f} pc={:.2f} burst={:.2f} cancel={:.3f} holes={:.2f} mh={:.2f} survival={:.3f} ",
		o.eval_games, sum_app / n, sum_b2b / n, sum_t2 / n, sum_t3 / n,
		sum_combo / n, sum_pc / n, sum_burst / n, sum_cancel / n, sum_holes / n, sum_mh / n, double(survived) / n);
	return 0;
}

int run_stage6a(const Options& o, const NNUEEngine* nn) {
	std::mt19937 rng(o.seed);
	auto known = make_bag(rng);
	const Piece cur = known.front(); known.erase(known.begin());
	TetrisMap map(10, 40);
	pw::TetrisEnv env(map, cur, Piece::None, true, known, 0, 0, 0, 0, o.seed, nn);
	TreeContext tree;
	TreeContext::Config cfg{};
	cfg.budget = 1600; cfg.seed = o.seed;
	const int limit = (o.pieces == 300) ? 150 : o.pieces;
	while (!env.is_terminal() && env.pieces() < static_cast<std::size_t>(limit)) {
		auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::hours(1));
		if (!result.found) break;
		const int sent = env.step_and_get_sent(result.best);
		if (sent >= 4 || (result.best.land.lastRotate && result.best.land.spin)) {
			utils::console("6A pcs={} sent={} atk={} app={:.4f} t2={} t3={} b2b={} pc={} ",
				env.pieces(), sent, env.total_attack(), env.app(), env.t2(), env.t3(), env.b2b_hits(), env.pc_count());
		}
	}
	utils::console("=== Stage 6A pcs={} atk={} sent={} can={} app={:.4f} b2b%={:.1f} t1/2/3={}/{}/{} 4L={} pc={} ",
		env.pieces(), env.total_attack(), env.total_sent(), env.total_canceled(), env.app(),
		env.b2b_pct(), env.t1(), env.t2(), env.t3(), env.tetrises(), env.pc_count());
	utils::console("tt_hit={:.2f}% ", pw::eval_tt_hit_rate());
	return 0;
}

int run_stage6b(const Options& o, const NNUEEngine* nn) {
	std::mt19937 rng(o.seed);
	auto k1 = make_bag(rng), k2 = k1;
	const Piece c1 = k1.front(); k1.erase(k1.begin());
	const Piece c2 = k2.front(); k2.erase(k2.begin());
	TetrisMap m1(10, 40), m2(10, 40);
	pw::TetrisEnv a(m1, c1, Piece::None, true, k1, 0, 0, 0, 0, o.seed, nn);
	pw::TetrisEnv b(m2, c2, Piece::None, true, k2, 0, 0, 0, 0, o.seed + 1, nn);
	TreeContext ta, tb;
	TreeContext::Config ca{}; ca.budget = 1600; ca.seed = o.seed;
	TreeContext::Config cb{}; cb.budget = static_cast<std::size_t>(o.b_budget); cb.seed = o.seed + 1;
	for (int t = 0; t < 250 && !a.is_terminal() && !b.is_terminal(); ++t) {
		auto ra = ta.search(a, ca, [](std::size_t, auto&& fn) { fn(0); }, 1, std::chrono::steady_clock::now() + std::chrono::hours(1));
		auto rb = tb.search(b, cb, [](std::size_t, auto&& fn) { fn(0); }, 1, std::chrono::steady_clock::now() + std::chrono::hours(1));
		if (!ra.found || !rb.found) break;
		const int sa = a.step_and_get_sent(ra.best);
		const int sb = b.step_and_get_sent(rb.best);
		if (sa > 0) b.receive_garbage(sa);
		if (sb > 0) a.receive_garbage(sb);
	}
	utils::console("=== Stage 6B A(pcs={} atk={} sent={} app={:.4f}) B(pcs={} atk={} sent={} app={:.4f}) ",
		a.pieces(), a.total_attack(), a.total_sent(), a.app(),
		b.pieces(), b.total_attack(), b.total_sent(), b.app());
	utils::console("tt_hit={:.2f}% ", pw::eval_tt_hit_rate());
	return 0;
}

int run_stage6c(const Options& o, const NNUEEngine* nn) {
	std::mt19937 rng(o.seed);
	TetrisMap map(10, 40);
	for (int y = 0; y < 8; ++y) {
		std::uint64_t row = 0;
		for (int x = 0; x < 10; ++x) if ((rng() % 100) < 70) row |= (1ULL << x);
		map.set_row(y, row);
	}
	map.update();
	auto known = make_bag(rng);
	const Piece cur = known.front(); known.erase(known.begin());
	pw::TetrisEnv env(map, cur, Piece::None, true, known, 0, 0, 0, 0, o.seed, nn);
	TreeContext tree;
	TreeContext::Config cfg{};
	cfg.budget = 1600; cfg.seed = o.seed;
	for (int t = 0; t < 250 && !env.is_terminal(); ++t) {
		auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::hours(1));
		if (!result.found) break;
		const int sent = env.step_and_get_sent(result.best);
		if (sent > 0) env.receive_garbage(sent);
	}
	utils::console("=== Stage 6C pcs={} atk={} sent={} app={:.4f} b2b%={:.1f} t1/2/3={}/{}/{} 4L={} pc={} dead={} ",
		env.pieces(), env.total_attack(), env.total_sent(), env.app(), env.b2b_pct(),
		env.t1(), env.t2(), env.t3(), env.tetrises(), env.pc_count(), env.is_terminal());
	utils::console("tt_hit={:.2f}% ", pw::eval_tt_hit_rate());
	return 0;
}

void expand_rec(pw::TetrisEnv env, int depth, bool hold, std::size_t& nodes) {
	if (depth <= 0) return;
	std::vector<pw::TetrisEnv::Action> actions;
	env.fill_legal_actions(actions);
	for (const auto& a : actions) {
		if (!hold && a.use_hold) continue;
		auto child = env;
		child.step(a);
		++nodes;
		expand_rec(std::move(child), depth - 1, hold, nodes);
	}
}

int run_expand(const Options& o) {
	for (int d = 1; d <= o.expand_depth; ++d) {
		std::size_t total_nodes = 0, hold_actions = 0, dup_lands = 0;
		double total_ms = 0.0;
		for (int s = 0; s < o.expand_samples; ++s) {
			std::mt19937 rng(static_cast<unsigned>(o.seed + s));
			auto bag = make_bag(rng);
			const Piece cur = bag.front();
			bag.erase(bag.begin());
			TetrisMap map(10, 40);
			pw::TetrisEnv env(map, cur, Piece::None, !o.no_hold, bag, 0, 0, 0, 0, o.seed + s);
			std::size_t nodes = 0;
			if (d == 1) {
				std::vector<pw::TetrisEnv::Action> root_actions;
				env.fill_legal_actions(root_actions);
				std::set<std::uint64_t> keys;
				for (const auto& a : root_actions) {
					if (a.use_hold) ++hold_actions;
					const std::uint64_t key = (static_cast<std::uint64_t>(pw::piece_id(a.land.type)) << 40)
						| (static_cast<std::uint64_t>(a.use_hold ? 1 : 0) << 48)
						| (static_cast<std::uint64_t>(a.land.lastRotate ? 1 : 0) << 49)
						| (static_cast<std::uint64_t>(a.land.x + 16) << 32)
						| (static_cast<std::uint64_t>(a.land.y + 16) << 16)
						| static_cast<std::uint64_t>(a.land.rs);
					if (!keys.insert(key).second) ++dup_lands;
				}
			}
			const auto t0 = std::chrono::steady_clock::now();
			expand_rec(env, d, !o.no_hold, nodes);
			const auto t1 = std::chrono::steady_clock::now();
			total_nodes += nodes;
			total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
		}
		utils::console("expand depth={} hold={} samples={} nodes={} hold_actions={} dup_lands={} ms/sample={:.2f} ",
			d, o.no_hold ? 0 : 1, o.expand_samples, total_nodes, hold_actions, dup_lands,
			total_ms / o.expand_samples);
	}
	return 0;
}

int main(int argc, char** argv) {
	utils::fatal::Install();
	utils::log().prefix = "[exp] ";
	utils::log().cout_color = "";

	const Options o = parse(argc, argv);
	utils::console("mode={} ms={} a_ms={} b_ms={} threads={}/{} pieces={} matches={} seed={}\n",
		o.mode, o.ms, o.a_ms, o.b_ms, o.a_threads, o.b_threads, o.pieces, o.matches, o.seed);

	NNUEEngine nnue;
	const NNUEEngine* nn = nullptr;
	if (!o.nnue_path.empty()) {
		if (nnue.load(o.nnue_path)) {
			nn = &nnue;
			utils::console("nnue loaded: {} ", o.nnue_path);
		}
		else {
			utils::console("nnue load failed: {} ", o.nnue_path);
		}
	}
	if (o.eval_games > 0) return run_eval(o, nn);
	if (o.expand_depth > 0) return run_expand(o);
	if (o.stage == "6a") { ref_stage6a(); return 0; }
	if (o.stage == "6b") { ref_stage6b(); return 0; }
	if (o.stage == "6c") { ref_stage6c(); return 0; }
	if (!o.gen_data.empty()) {
		return run_gen_data(o, nn);
	}
	if (o.mode == "duel") {
		return run_duel(o, nn);
	}
	return run_single(o, nn);
}