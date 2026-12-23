// ============================================================================
//  bot_experiment —— 全核并行数据采样 / 量化评估 / 对战实验台
// ============================================================================
import std;
import Tetris;
import utils.concurrency;
import utils.console;
import utils.aver;
import utils.fatal_trap;

extern "C" void ref_stage6a();
extern "C" void ref_stage6b();
extern "C" void ref_stage6c();

namespace {

struct Options {
	std::string mode = "single", out, nnue_path, gen_data, stage, live_out;
	int ms = 100, a_ms = 100, b_ms = 100, a_threads = 1, b_threads = 1;
	int threads = 0; // 0 = 自动全核并行
	int budget = 1600, a_budget = 1600, b_budget = 1600;
	int pieces = 300, matches = 20, games = 1, eval_games = 0, eval_budget = 400;
	int expand_depth = 0, expand_samples = 3;
	unsigned seed = 12345u;
	bool no_hold = false, eval_garbage = true, messy_eval = false;
	bool a_ms_set = false, b_ms_set = false, a_bgt_set = false, b_bgt_set = false;
};

Options parse(int argc, char** argv) {
	Options o;
	for (int i = 1; i < argc; ++i) {
		const std::string_view k = argv[i];
		auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
		if (k == "--mode") o.mode = next();
		else if (k == "--ms") o.ms = std::stoi(next());
		else if (k == "--a-ms") { o.a_ms = std::stoi(next()); o.a_ms_set = true; }
		else if (k == "--b-ms") { o.b_ms = std::stoi(next()); o.b_ms_set = true; }
		else if (k == "--a-threads") o.a_threads = std::stoi(next());
		else if (k == "--b-threads") o.b_threads = std::stoi(next());
		else if (k == "--threads") o.threads = std::stoi(next());
		else if (k == "--budget") o.budget = std::stoi(next());
		else if (k == "--a-budget") { o.a_budget = std::stoi(next()); o.a_bgt_set = true; }
		else if (k == "--b-budget") { o.b_budget = std::stoi(next()); o.b_bgt_set = true; }
		else if (k == "--pieces") o.pieces = std::stoi(next());
		else if (k == "--matches") o.matches = std::stoi(next());
		else if (k == "--seed") o.seed = static_cast<unsigned>(std::stoul(next()));
		else if (k == "--out") o.out = next();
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
		else if (k == "--eval-messy") o.messy_eval = true;
	}
	if (!o.a_ms_set) o.a_ms = o.ms;
	if (!o.b_ms_set) o.b_ms = o.ms;
	if (!o.a_bgt_set) o.a_budget = o.budget;
	if (!o.b_bgt_set) o.b_budget = o.budget;
	if (o.threads <= 0) o.threads = static_cast<int>((std::max)(1u, std::thread::hardware_concurrency()));
	return o;
}

std::vector<Piece> make_bag(std::mt19937& rng) {
	std::array<Piece, 7> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	std::shuffle(bag.begin(), bag.end(), rng);
	return { bag.begin(), bag.end() };
}

class HeadlessBot : public TetrisGame {
public:
	using TetrisGame::map; using TetrisGame::dySpawn; using TetrisGame::gd; using TetrisGame::tn; using TetrisGame::restart;
	TetrisDelegator::GameState state{};
	TetrisDelegator bot = TetrisDelegator::launch({ .thread_num = 1u });
	int nodeCounts = 0, fallbacks = 0, op_failures = 0;
	std::string info;
	std::optional<TetrisNode> landpoint;

	void caculateBot(int ms) {
		std::vector<Piece> dp(rS.displayBag.begin(), rS.displayBag.begin() + 6);
		state = { dySpawn, std::holds_alternative<Modes::versus>(gm) ? std::get<Modes::versus>(gm).trashLinesCount : 0,
			std::move(dp), tn, &map, hS.able, hS.type, gd.b2b > 0, gd.combo, false };
		bot.run(state, ms);
	}
	void stepBot(int ms) {
		caculateBot(ms);
		TetrisDelegator::OutInfo tag{};
		auto path = bot.suggest(state, tag);
		nodeCounts = static_cast<int>(tag.nodeCounts);
		info = std::move(tag.info);
		landpoint = tag.landpoint;
		if (!path || path->empty()) { ++fallbacks; if (!opers(Oper::HardDrop)) ++op_failures; return; }
		for (Oper op : *path) if (!opers(op)) ++op_failures;
	}
	void setOpponent(TetrisGame* p) noexcept { opponent = p; }
};

int run_single(const Options& o, const NNUEEngine* nn) {
	HeadlessBot b;
	pw::reset_legal_stats();
	b.bot.thread_num = static_cast<unsigned>(o.a_threads);
	b.bot.search_budget = static_cast<std::size_t>(o.a_budget);
	b.bot.nnue = nn;
	b.restart(o.seed);
	std::size_t total_nodes = 0;
	int turns = 0;
	for (; turns < o.pieces && !b.gd.deaded; ++turns) {
		b.stepBot(o.ms);
		total_nodes += static_cast<std::size_t>(b.nodeCounts);
	}
	const double eff = b.gd.clear ? double(b.gd.attack) / double(b.gd.clear) : 0.0;
	const auto [calls, acts] = pw::legal_stats();
	utils::console("[single] seed={} ms={} threads={} pieces={} clears={} attack={} eff={:.3f} dead={} avg_nodes={} fallbacks={} op_failures={} legal_calls={} legal_actions={}\n",
		o.seed, o.ms, o.a_threads, b.gd.pieces, b.gd.clear, b.gd.attack, eff, b.gd.deaded ? 1 : 0,
		turns ? total_nodes / static_cast<std::size_t>(turns) : 0, b.fallbacks, b.op_failures, calls, acts);
	return 0;
}

int run_duel(const Options& o, const NNUEEngine* nn) {
	int wa = 0, wb = 0, dr = 0;
	std::size_t aa = 0, ba = 0, ac = 0, bc = 0;
	for (int m = 0; m < o.matches; ++m) {
		HeadlessBot a, b;
		a.bot.thread_num = static_cast<unsigned>(o.a_threads); b.bot.thread_num = static_cast<unsigned>(o.b_threads);
		a.bot.search_budget = static_cast<std::size_t>(o.a_budget); b.bot.search_budget = static_cast<std::size_t>(o.b_budget);
		a.bot.search_seed = 1; b.bot.search_seed = 2;
		a.bot.nnue = nn; b.bot.nnue = nn;
		a.restart(o.seed + static_cast<unsigned>(m)); b.restart(o.seed + static_cast<unsigned>(m));
		a.setOpponent(&b); b.setOpponent(&a);
		for (int t = 0; t < o.pieces && !a.gd.deaded && !b.gd.deaded; ++t) {
			if ((t & 1) == 0) { a.stepBot(o.a_ms); if (!a.gd.deaded) b.stepBot(o.b_ms); }
			else { b.stepBot(o.b_ms); if (!b.gd.deaded) a.stepBot(o.a_ms); }
		}
		if (a.gd.deaded && !b.gd.deaded) ++wb;
		else if (b.gd.deaded && !a.gd.deaded) ++wa;
		else if (a.gd.attack != b.gd.attack) (a.gd.attack > b.gd.attack ? ++wa : ++wb);
		else ++dr;
		aa += a.gd.attack; ba += b.gd.attack; ac += a.gd.clear; bc += b.gd.clear;
	}
	utils::console("[duel] matches={} -> A:{} B:{} draw:{} | atk A={}/B={} eff A={:.3f}/B={:.3f}\n",
		o.matches, wa, wb, dr, aa, ba, ac ? double(aa) / ac : 0.0, bc ? double(ba) / bc : 0.0);
	return 0;
}

// 全核局级并行训练数据采样：Sprint / 1v1 / Cheese / TST课程 混合 + True G_t 回填
int run_gen_data(const Options& o, const NNUEEngine* nn) {
	NNUEEngine writer;
	if (!writer.open_writer(o.gen_data)) {
		utils::console("gen-data open failed: {}\n", o.gen_data);
		return 1;
	}
	const auto t0 = std::chrono::steady_clock::now();
	std::atomic<std::uint32_t> gid{ 0 };
	std::atomic<int> next_game{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 }, total_inh_nodes{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, o.games));

	struct StepRec { std::vector<pw::TetrisEnv::SampleSnap> cands; std::size_t chosen = 0; float reward = 0.0f; };

	auto flush_episode = [&](const std::vector<StepRec>& traj, float terminal) {
		float G = terminal;
		for (int t = static_cast<int>(traj.size()) - 1; t >= 0; --t) {
			G = traj[t].reward + 0.92f * G;
			const float real_v = std::clamp(G / 6.0f, -5.0f, 5.0f);
			const auto& cs = traj[t].cands;
			if (cs.size() < 2) continue;
			const float chosen = cs[traj[t].chosen].mcts_v;
			const std::uint32_t my_gid = gid.fetch_add(1, std::memory_order_relaxed) + 1;
			for (const auto& sn : cs) {
				const float anchored = real_v + (sn.mcts_v - chosen);
				const float vt = std::clamp(0.5f * anchored + 0.5f * sn.mcts_v, -5.0f, 5.0f);
				writer.write_sample(sn.rows, sn.cur, sn.hold, sn.nq, sn.b2b, sn.cmb, sn.pend, sn.mh, sn.meta, vt, sn.pol, my_gid);
			}
		}
	};

	auto record_step = [&](TreeContext& tree, pw::TetrisEnv& env, std::vector<StepRec>& traj, std::uint64_t step_seed) -> int {
		StaticSearchContext cfg{ static_cast<std::size_t>(o.a_budget), 0, step_seed, {} };
		auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::hours(1));
		total_sims.fetch_add(result.sims, std::memory_order_relaxed);
		total_inh_nodes.fetch_add(result.inherited_nodes, std::memory_order_relaxed);
		if (!result.found || result.roots.empty()) return 0;
		std::size_t sv = 0;
		for (const auto& st : result.roots) sv += st.visits;
		StepRec rec{};
		if (result.roots.size() >= 2 && sv) {
			const std::size_t K = (std::min)(std::size_t{ 12 }, result.roots.size());
			rec.cands.reserve(K + 4);
			// 温度锐化策略分布（visits^1.35），压低 MCTS 随机探索尾部噪声，大幅提升 Policy 收敛精度
			double sharp_sum = 0.0;
			double sharp_w[16]{};
			for (std::size_t k = 0; k < K; ++k) {
				sharp_w[k] = std::pow(static_cast<double>((std::max)(std::size_t{ 1 }, result.roots[k].visits)), 1.35);
				sharp_sum += sharp_w[k];
			}
			for (std::size_t k = 0; k < K; ++k) {
				auto copy = env;
				copy.step(result.roots[k].action);
				if (result.roots[k].action == result.best) rec.chosen = k;
				// result.roots[k].ci.mean 已是跨深度公平归一化值（不再混入历史累计 acc_eval_）
				const float mv = static_cast<float>(std::clamp(result.roots[k].ci.mean / 2.5, -5.0, 5.0));
				rec.cands.push_back(copy.make_snap(mv, static_cast<float>(sharp_w[k] / sharp_sum)));
			}
			// OOD 负样本注入：与搜索树采用完全相同的 evaluate_fair(root_board, root_prior_rate) 口径
			pw::TetrisEnv::Action raw[160];
			const int rn = env.enumerate_raw_actions(raw, 160);
			int added_neg = 0;
			std::uint64_t h = step_seed * 0x9E3779B97F4A7C15ULL + 17ULL;
			for (int tries = 0; tries < 16 && added_neg < 4 && rn > 0; ++tries) {
				h = TetrisMap::splitmix64(h);
				const auto& neg = raw[h % static_cast<unsigned>(rn)];
				bool in_roots = false;
				for (std::size_t k = 0; k < K; ++k) if (result.roots[k].action == neg) { in_roots = true; break; }
				if (in_roots) continue;
				auto copy = env;
				copy.reset_search_path();
				copy.step(neg);
				const double neg_v = copy.evaluate_fair(result.root_board, result.root_prior_rate);
				const float mv = static_cast<float>(std::clamp(neg_v / 2.5, -5.0, 5.0));
				rec.cands.push_back(copy.make_snap(mv, 0.0f));
				++added_neg;
			}
		}
		const auto pre_sent = env.total_sent(), pre_can = env.total_canceled(), pre_b2b = env.b2b_hits(),
			pre_t1 = env.t1(), pre_t2 = env.t2(), pre_t3 = env.t3(), pre_t4 = env.tetrises(),
			pre_pc = env.pc_count(), pre_wt = env.waste_t(), pre_wi = env.waste_i(),
			pre_cts = env.compound_tslots(), pre_atk = env.total_attack();
		const bool pre_b2b_on = env.b2b_active();
		const int pre_holes = env.holes();
		// 开局前 10 步按 Top-3 (visits^1.5) 轻度温度采样，显著提升棋盘多样性并防止 NNUE 陷入单一开局局部最优；
		// 训练标签仍严格记录完整 MCTS 策略与价值，丝毫不降质量！
		pw::TetrisEnv::Action exec_act = result.best;
		if (env.pieces() < 10 && result.roots.size() >= 2) {
			const std::size_t ek = (std::min)(std::size_t{ 3 }, result.roots.size());
			double ew[3]{}, esum = 0.0;
			for (std::size_t k = 0; k < ek; ++k) {
				if (result.roots[k].defense.lethal_now || result.roots[k].all_dead) continue;
				ew[k] = std::pow(static_cast<double>((std::max)(std::size_t{ 1 }, result.roots[k].visits)), 1.5);
				esum += ew[k];
			}
			if (esum > 0.0) {
				const double u = (static_cast<double>(TetrisMap::splitmix64(step_seed ^ 0x517CC1B727220A95ULL) >> 11)
					* (1.0 / 9007199254740992.0)) * esum;
				double acc_u = 0.0;
				for (std::size_t k = 0; k < ek; ++k) {
					acc_u += ew[k];
					if (u <= acc_u && ew[k] > 0.0) { exec_act = result.roots[k].action; break; }
				}
			}
		}
		const int sent = env.step_and_get_sent(exec_act);
		const float step_atk = static_cast<float>(env.total_attack() - pre_atk);
		const int step_burned = env.last_burned();
		const int post_holes = env.holes();
		const bool broke_b2b_clean = pre_b2b_on && !env.b2b_active() && post_holes <= 2 && env.max_height() < env.critical_height() - 3;
		const float burst_eff = (step_atk > 0.0f && step_burned > 0) ? (step_atk / static_cast<float>(step_burned)) : 0.0f;
		// 全 12 项门禁精准对齐 RL 奖励：重赏 T3/复合T-Slot/PC/单发10+爆发/B2B，强惩罚造洞与洁净态断 B2B
		rec.reward = static_cast<float>(env.total_sent() - pre_sent)
			+ 0.90f * static_cast<float>(env.total_canceled() - pre_can)
			+ (env.b2b_hits() > pre_b2b ? 1.40f : 0.0f)
			- (broke_b2b_clean ? 1.20f : 0.0f)
			+ (env.t1() > pre_t1 ? 0.35f : 0.0f)
			+ (env.t2() > pre_t2 ? 3.20f : 0.0f)
			+ (env.t3() > pre_t3 ? 8.50f : 0.0f)
			+ (env.compound_tslots() > pre_cts ? 3.20f : 0.0f)
			+ (env.tetrises() > pre_t4 ? 1.35f : 0.0f)
			+ (env.pc_count() > pre_pc ? 7.50f : 0.0f)
			+ (step_atk >= 10.0f ? 4.00f : 0.0f)
			+ 0.25f * (std::min)(burst_eff, 6.0f)
			- (post_holes > pre_holes ? 0.35f * static_cast<float>(post_holes - pre_holes) : 0.0f)
			+ (post_holes < pre_holes ? 0.30f * static_cast<float>(pre_holes - post_holes) : 0.0f)
			- (env.waste_t() > pre_wt ? 0.85f : 0.0f)
			- (env.waste_i() > pre_wi ? 0.25f : 0.0f);
		traj.push_back(std::move(rec));
		return sent;
	};

	auto episode_gate_bonus = [](const pw::TetrisEnv& e) -> float {
		if (e.is_terminal()) return -10.0f;
		float b = 1.5f;
		const double t2_100 = e.pieces() ? 100.0 * double(e.t2()) / double(e.pieces()) : 0.0;
		if (e.b2b_pct() >= 58.0) b += 2.5f;
		if (t2_100 >= 7.5) b += 2.5f;
		if (e.t3() >= 1) b += 3.5f;
		if (e.compound_tslots() >= 2) b += 2.5f;
		if (e.pc_count() >= 1) b += 4.0f;
		if (e.max_attack() >= 10) b += 2.5f;
		if (e.holes() <= 3) b += 2.5f;
		else b -= 0.55f * static_cast<float>(e.holes() - 3);
		return std::clamp(b, -8.0f, 16.0f);
	};

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(nw);
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			TreeContext t1, t2;
			for (;;) {
				const int g = next_game.fetch_add(1, std::memory_order_relaxed);
				if (g >= o.games) break;
				t1.reset(); t2.reset();
				std::mt19937 rng(static_cast<unsigned>(o.seed + g * 7919u));
				const int mode = g % 4; // 0=纯净PC/TST/DT攻坚, 1=1v1对战, 2=乱洞Cheese生存, 3=自攻垃圾评估镜像
				if (mode == 1) {
					auto k1 = make_bag(rng), k2 = k1;
					const Piece c1 = k1.front(); k1.erase(k1.begin());
					const Piece c2 = k2.front(); k2.erase(k2.begin());
					TetrisMap m1(10, 40), m2(10, 40);
					pw::TetrisEnv p1(m1, c1, Piece::None, true, k1, 0, 0, 0, kDefaultDySpawn, o.seed + g * 131ULL, nn);
					pw::TetrisEnv p2(m2, c2, Piece::None, true, k2, 0, 0, 0, kDefaultDySpawn, o.seed + g * 131ULL + 1, nn);
					std::vector<StepRec> tr1, tr2;
					tr1.reserve(o.pieces); tr2.reserve(o.pieces);
					for (int s = 0; s < o.pieces && !p1.is_terminal() && !p2.is_terminal(); ++s) {
						const int s1 = record_step(t1, p1, tr1, o.seed + g * 10007ULL + s * 2ULL);
						const int s2 = record_step(t2, p2, tr2, o.seed + g * 10007ULL + s * 2ULL + 1ULL);
						if (s1 > 0) p2.receive_garbage(s1);
						if (s2 > 0) p1.receive_garbage(s2);
					}
					const float b1 = p1.is_terminal() ? -10.0f : (episode_gate_bonus(p1) + (p2.is_terminal() ? 5.0f : (p1.net() >= p2.net() ? 1.5f : -1.0f)));
					const float b2 = p2.is_terminal() ? -10.0f : (episode_gate_bonus(p2) + (p1.is_terminal() ? 5.0f : (p2.net() >= p1.net() ? 1.5f : -1.0f)));
					flush_episode(tr1, b1); flush_episode(tr2, b2);
				}
				else {
					TetrisMap map(10, 40);
					if (mode == 2) {
						for (int y = 0; y < 8; ++y) {
							const int hole = static_cast<int>(rng() % 10);
							map.set_row(y, 0x3FFULL & ~(1ULL << hole));
						}
						map.update();
					}
					auto known = make_bag(rng);
					const Piece cur = known.front(); known.erase(known.begin());
					pw::TetrisEnv env(map, cur, Piece::None, true, known, 0, 0, 0, kDefaultDySpawn, o.seed + g * 131ULL, nn, mode == 2);
					std::vector<StepRec> traj;
					traj.reserve(o.pieces);
					for (int s = 0; s < o.pieces && !env.is_terminal(); ++s) {
						const int sent = record_step(t1, env, traj, o.seed + g * 10007ULL + s);
						if ((mode == 2 || mode == 3) && sent > 0 && !env.is_terminal()) env.receive_garbage(sent);
					}
					flush_episode(traj, episode_gate_bonus(env));
				}
			}
		}));
	}
	for (auto& f : futs) f.get();

	const auto total = writer.close_writer();
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	utils::console("gen-data samples={} groups={} sims={} inh_nodes={} threads={} time={:.2f}s sims/s={:.0f} path={}\n",
		total, gid.load(), total_sims.load(), total_inh_nodes.load(), nw, sec, sec > 0 ? double(total_sims.load()) / sec : 0.0, o.gen_data);
	return 0;
}

// 全核局级并行量化评估（game 0 同步输出实时盘面到 live_out 供前端观看）
int run_eval(const Options& o, const NNUEEngine* nn) {
	struct GameRes {
		std::size_t pcs = 0, atk = 0, sent = 0, s1 = 0, s2 = 0, s3 = 0, t4 = 0;
		std::size_t t0 = 0, t1 = 0, t2_raw = 0, t3_raw = 0, wt = 0, wi = 0, ctslot = 0;
		std::size_t pc = 0, combo = 0, burst = 0, inh_nodes = 0, inh_steps = 0;
		double app = 0, b2b = 0, t2 = 0, t3 = 0, cancel = 0, apl = 0, apbc = 0;
		int holes = 0, mh = 0;
		bool dead = false;
	};
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<GameRes> res(static_cast<std::size_t>(o.eval_games));
	std::atomic<int> next_g{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, o.eval_games));

	std::ofstream live;
	if (!o.live_out.empty()) live.open(o.live_out, std::ios::out | std::ios::trunc);
	std::mutex live_mtx;

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(nw);
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			TreeContext tree;
			for (;;) {
				const int g = next_g.fetch_add(1, std::memory_order_relaxed);
				if (g >= o.eval_games) break;
				tree.reset();
				std::mt19937 rng(static_cast<unsigned>(o.seed + g));
				auto bag = make_bag(rng);
				const Piece cur = bag.front(); bag.erase(bag.begin());
				TetrisMap map(10, 40);
				pw::TetrisEnv env(map, cur, Piece::None, true, bag, 0, 0, 0, kDefaultDySpawn, o.seed + g, nn, o.messy_eval);
				StaticSearchContext cfg{ static_cast<std::size_t>(o.eval_budget), 0, static_cast<std::uint64_t>(o.seed + g), {} };
				std::size_t g_inh_nodes = 0, g_inh_steps = 0;
				while (!env.is_terminal() && env.pieces() < static_cast<std::size_t>(o.pieces)) {
					auto r = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
						std::chrono::steady_clock::now() + std::chrono::hours(1));
					total_sims.fetch_add(r.sims, std::memory_order_relaxed);
					if (r.inherited_nodes > 0) { g_inh_nodes += r.inherited_nodes; ++g_inh_steps; }
					if (!r.found) break;
					const int sent = env.step_and_get_sent(r.best);
					if (o.eval_garbage && sent > 0 && !env.is_terminal()) env.receive_garbage(sent);
					if (g == 0 && live) {
						const auto rows = env.rows20();
						const auto nq = env.next_ids();
						std::ostringstream js;
						js << "{\"game\":" << g << ",\"move\":" << env.pieces() << ",\"rows\":[";
						for (int y = 0; y < 20; ++y) js << (y ? "," : "") << rows[y];
						js << "],\"cur\":" << pw::piece_id(env.current_piece())
							<< ",\"hold\":" << pw::piece_id(env.hold_piece())
							<< ",\"nq\":[" << int(nq[0]) << "," << int(nq[1]) << "," << int(nq[2]) << "," << int(nq[3]) << "," << int(nq[4]) << "]"
							<< ",\"atk\":" << env.total_attack() << ",\"sent\":" << env.total_sent()
							<< ",\"cancel\":" << env.cancel_rate() << ",\"app\":" << env.app()
							<< ",\"b2b\":" << env.b2b_pct()
							<< ",\"s1\":" << env.single() << ",\"s2\":" << env.double_clear()
							<< ",\"s3\":" << env.triple() << ",\"t4\":" << env.tetrises()
							<< ",\"t0\":" << env.t0() << ",\"t1\":" << env.t1()
							<< ",\"t2\":" << env.t2() << ",\"t3\":" << env.t3()
							<< ",\"wt\":" << env.waste_t() << ",\"wi\":" << env.waste_i()
							<< ",\"ctslot\":" << env.compound_tslots()
							<< ",\"apl\":" << env.apl() << ",\"apbc\":" << env.apbc()
							<< ",\"burned\":" << env.burned_cells() << ",\"inh\":" << r.inherited_nodes
							<< ",\"pc\":" << env.pc_count()
							<< ",\"burst\":" << env.max_attack() << ",\"combo\":" << env.max_combo()
							<< ",\"holes\":" << env.holes() << ",\"mh\":" << env.max_height()
							<< ",\"crit_h\":" << env.critical_height() << ",\"spawn_y\":" << env.spawn_y()
							<< ",\"pend\":" << env.pending_garbage() << "}\n";
						std::lock_guard lk(live_mtx);
						live << js.str();
						live.flush();
					}
				}
				GameRes gr{};
				gr.pcs = env.pieces(); gr.atk = env.total_attack(); gr.sent = env.total_sent();
				gr.app = env.app(); gr.b2b = env.b2b_pct();
				gr.t2 = gr.pcs ? 100.0 * double(env.t2()) / double(gr.pcs) : 0.0;
				gr.t3 = gr.pcs ? 100.0 * double(env.t3()) / double(gr.pcs) : 0.0;
				gr.s1 = env.single(); gr.s2 = env.double_clear(); gr.s3 = env.triple(); gr.t4 = env.tetrises();
				gr.t0 = env.t0(); gr.t1 = env.t1(); gr.t2_raw = env.t2(); gr.t3_raw = env.t3();
				gr.wt = env.waste_t(); gr.wi = env.waste_i(); gr.ctslot = env.compound_tslots();
				gr.apl = env.apl(); gr.apbc = env.apbc();
				gr.inh_nodes = g_inh_nodes; gr.inh_steps = g_inh_steps;
				gr.pc = env.pc_count(); gr.combo = env.max_combo();
				gr.burst = env.max_attack(); gr.cancel = env.cancel_rate();
				gr.holes = env.holes(); gr.mh = env.max_height(); gr.dead = env.is_terminal();
				res[static_cast<std::size_t>(g)] = gr;
			}
		}));
	}
	for (auto& f : futs) f.get();

	double sum_app = 0, sum_b2b = 0, sum_t2 = 0, sum_t3 = 0, sum_combo = 0, sum_pc = 0, sum_holes = 0, sum_mh = 0, sum_burst = 0, sum_cancel = 0;
	double sum_apl = 0, sum_apbc = 0, sum_s1 = 0, sum_s2 = 0, sum_s3 = 0, sum_t4 = 0, sum_t0 = 0, sum_t1 = 0, sum_t2r = 0, sum_t3r = 0, sum_wt = 0, sum_wi = 0, sum_cts = 0, sum_inh = 0;
	int survived = 0;
	for (int g = 0; g < o.eval_games; ++g) {
		const auto& r = res[static_cast<std::size_t>(g)];
		sum_app += r.app; sum_b2b += r.b2b; sum_t2 += r.t2; sum_t3 += r.t3;
		sum_combo += double(r.combo); sum_pc += double(r.pc);
		sum_holes += double(r.holes); sum_mh += double(r.mh);
		sum_burst += double(r.burst); sum_cancel += r.cancel;
		sum_apl += r.apl; sum_apbc += r.apbc;
		sum_s1 += double(r.s1); sum_s2 += double(r.s2); sum_s3 += double(r.s3); sum_t4 += double(r.t4);
		sum_t0 += double(r.t0); sum_t1 += double(r.t1); sum_t2r += double(r.t2_raw); sum_t3r += double(r.t3_raw);
		sum_wt += double(r.wt); sum_wi += double(r.wi); sum_cts += double(r.ctslot);
		sum_inh += r.pcs ? double(r.inh_nodes) / double(r.pcs) : 0.0;
		if (!r.dead) ++survived;
		utils::console("EVAL game={} pcs={} atk={} sent={} app={:.4f} b2b={:.2f} apl={:.3f} apbc={:.3f} s1={} s2={} s3={} t4={} t0={} t1={} t2={} t3={} wt={} wi={} ctslot={} t2_100={:.2f} t3_100={:.2f} pc={} combo={} burst={} cancel={:.3f} holes={} mh={} inh={:.1f} dead={}\n",
			g, r.pcs, r.atk, r.sent, r.app, r.b2b, r.apl, r.apbc, r.s1, r.s2, r.s3, r.t4, r.t0, r.t1, r.t2_raw, r.t3_raw, r.wt, r.wi, r.ctslot,
			r.t2, r.t3, r.pc, r.combo, r.burst, r.cancel, r.holes, r.mh, r.pcs ? double(r.inh_nodes) / double(r.pcs) : 0.0, r.dead ? 1 : 0);
	}
	const double n = (std::max)(1, o.eval_games);
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	utils::console("EVAL_SUMMARY games={} app={:.4f} b2b={:.2f} t2_100={:.2f} t3_100={:.2f} combo={:.2f} pc={:.2f} burst={:.2f} cancel={:.3f} holes={:.2f} mh={:.2f} survival={:.3f} apl={:.3f} apbc={:.3f} s1={:.2f} s2={:.2f} s3={:.2f} t4={:.2f} t0={:.2f} t1={:.2f} t2={:.2f} t3={:.2f} wt={:.2f} wi={:.2f} ctslot={:.2f} inh={:.1f} time={:.2f}s sims/s={:.0f}\n",
		o.eval_games, sum_app / n, sum_b2b / n, sum_t2 / n, sum_t3 / n, sum_combo / n, sum_pc / n,
		sum_burst / n, sum_cancel / n, sum_holes / n, sum_mh / n, double(survived) / n,
		sum_apl / n, sum_apbc / n, sum_s1 / n, sum_s2 / n, sum_s3 / n, sum_t4 / n,
		sum_t0 / n, sum_t1 / n, sum_t2r / n, sum_t3r / n, sum_wt / n, sum_wi / n, sum_cts / n, sum_inh / n,
		sec, sec > 0 ? double(total_sims.load()) / sec : 0.0);
	return 0;
}

void expand_rec(const pw::TetrisEnv& env, int depth, bool hold, std::size_t& nodes) {
	if (depth <= 0) return;
	pw::TetrisEnv::Action acts[32];
	const int n = env.fill_legal_actions_buf(acts, nullptr, 32);
	for (int i = 0; i < n; ++i) {
		if (!hold && acts[i].use_hold) continue;
		auto child = env;
		child.step(acts[i]);
		++nodes;
		expand_rec(child, depth - 1, hold, nodes);
	}
}

int run_expand(const Options& o) {
	for (int d = 1; d <= o.expand_depth; ++d) {
		std::size_t total_nodes = 0;
		double total_ms = 0.0;
		for (int s = 0; s < o.expand_samples; ++s) {
			std::mt19937 rng(static_cast<unsigned>(o.seed + s));
			auto bag = make_bag(rng);
			const Piece cur = bag.front(); bag.erase(bag.begin());
			TetrisMap map(10, 40);
			pw::TetrisEnv env(map, cur, Piece::None, !o.no_hold, bag, 0, 0, 0, kDefaultDySpawn, o.seed + s);
			std::size_t nodes = 0;
			const auto t0 = std::chrono::steady_clock::now();
			expand_rec(env, d, !o.no_hold, nodes);
			total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
			total_nodes += nodes;
		}
		utils::console("expand depth={} hold={} samples={} nodes={} ms/sample={:.2f}\n",
			d, o.no_hold ? 0 : 1, o.expand_samples, total_nodes, total_ms / o.expand_samples);
	}
	return 0;
}

}  // namespace

int main(int argc, char** argv) {
	utils::fatal::Install();
	utils::log().prefix = "[exp] ";
	utils::log().cout_color = "";

	const Options o = parse(argc, argv);
	NNUEEngine nnue;
	const NNUEEngine* nn = nullptr;
	if (!o.nnue_path.empty()) {
		if (nnue.load(o.nnue_path)) { nn = &nnue; utils::console("nnue loaded: {}\n", o.nnue_path); }
		else utils::console("nnue load failed: {}\n", o.nnue_path);
	}
	if (o.eval_games > 0) return run_eval(o, nn);
	if (o.expand_depth > 0) return run_expand(o);
	if (o.stage == "6a") { ref_stage6a(); return 0; }
	if (o.stage == "6b") { ref_stage6b(); return 0; }
	if (o.stage == "6c") { ref_stage6c(); return 0; }
	if (!o.gen_data.empty()) return run_gen_data(o, nn);
	if (o.mode == "duel") return run_duel(o, nn);
	return run_single(o, nn);
}
