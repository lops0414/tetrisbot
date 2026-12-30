// ============================================================================
//  bot_experiment —— 全核并行数据采样 / 量化评估 / ZZZ 对抗 & AlphaZero 1v1 擂台
//  严格遵循 RULE-12：100% 纯 PW-HBTS 搜索架构（零 Beam Search）
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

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
	std::string mode = "single", out, nnue_path, opp_nnue_path, gen_data, stage, live_out, weights_spec, opp_weights_spec;
	std::string genome_path, opp_genome_path;
	std::string zzz_dll = "misamino_fix\\zzz_toj_v08.dll";
	std::string zzz_worker = "bin-x86\\Release\\zzz_worker_x86.exe";
	int ms = 100, a_ms = 100, b_ms = 100, eval_ms = 0, a_threads = 1, b_threads = 1;
	int threads = 0; // 0 = 自动全核并行
	int budget = 1600, a_budget = 1600, b_budget = 1600;
	int pieces = 300, matches = 20, games = 1, eval_games = 0, eval_budget = 400;
	int zzz_level = 8;
	int expand_depth = 0, expand_samples = 3;
	unsigned seed = 12345u;
	bool no_hold = false, eval_garbage = true, messy_eval = false;
	bool imitate_zzz = true, dagger_zzz = true, can180 = true, leaf_only_nnue = false;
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
		else if (k == "--eval-ms") o.eval_ms = std::stoi(next());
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
		else if (k == "--opp-nnue") o.opp_nnue_path = next();
		else if (k == "--zzz-dll") o.zzz_dll = next();
		else if (k == "--zzz-worker") o.zzz_worker = next();
		else if (k == "--zzz-level") o.zzz_level = std::stoi(next());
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
		else if (k == "--imitate-zzz") o.imitate_zzz = true;
		else if (k == "--no-imitate-zzz") o.imitate_zzz = false;
		else if (k == "--no-dagger-zzz") o.dagger_zzz = false;
		else if (k == "--no-180") o.can180 = false;
		else if (k == "--leaf-only-nnue") o.leaf_only_nnue = true;
		else if (k == "--w") o.weights_spec = next();
		else if (k == "--opp-w") o.opp_weights_spec = next();
		else if (k == "--genome") o.genome_path = next();
		else if (k == "--opp-genome") o.opp_genome_path = next();
	}
	if (!o.a_ms_set) o.a_ms = o.ms;
	if (!o.b_ms_set) o.b_ms = o.ms;
	if (!o.a_bgt_set) o.a_budget = o.budget;
	if (!o.b_bgt_set) o.b_budget = o.budget;
	if (o.threads <= 0) o.threads = static_cast<int>((std::max)(1u, std::thread::hardware_concurrency()));
	return o;
}

struct GenomeConfig {
	pw::Weights w{};
	pw::SearchParams sp{};
	pw::Schedule sched{};
	bool has_custom_w = false;
};

void apply_genome_kv(GenomeConfig& g, std::string_view k, double dv) noexcept {
	auto scale_i = [](int v, double s) noexcept { return static_cast<int>(std::llround(double(v) * s)); };
	auto to_i = [](double v) noexcept { return static_cast<int>(std::llround(v)); };
	auto& w = g.w;
	auto& sp = g.sp;
	auto& sc = g.sched;

	// ---- A) 评估正交组缩放（兼容 --w 与 JSON 基因组） ----
	if (k == "g_height") {
		w.height_safe = scale_i(w.height_safe, dv);
		w.height_cheese = scale_i(w.height_cheese, dv);
		w.height_critical = scale_i(w.height_critical, dv);
		w.height_over_mid = scale_i(w.height_over_mid, dv);
		w.height_over_crit = scale_i(w.height_over_crit, dv);
		w.spawn_over_warn = scale_i(w.spawn_over_warn, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_htrans") {
		w.transition_safe = scale_i(w.transition_safe, dv);
		w.transition_critical = scale_i(w.transition_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_vtrans") {
		w.vert_trans_safe = scale_i(w.vert_trans_safe, dv);
		w.vert_trans_cheese = scale_i(w.vert_trans_cheese, dv);
		w.vert_trans_critical = scale_i(w.vert_trans_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_secwell") {
		w.sec_well_safe = scale_i(w.sec_well_safe, dv);
		w.sec_well_cheese = scale_i(w.sec_well_cheese, dv);
		w.sec_well_critical = scale_i(w.sec_well_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_open_well") { w.open_well_bonus = scale_i(w.open_well_bonus, dv); g.has_custom_w = true; }
	else if (k == "open_well_bonus") { w.open_well_bonus = to_i(dv); g.has_custom_w = true; }
	else if (k == "g_cav") {
		w.cavities_safe = scale_i(w.cavities_safe, dv);
		w.cavities_cheese = scale_i(w.cavities_cheese, dv);
		w.cavities_critical = scale_i(w.cavities_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_hlines") {
		w.hole_lines_safe = scale_i(w.hole_lines_safe, dv);
		w.hole_lines_cheese = scale_i(w.hole_lines_cheese, dv);
		w.hole_lines_critical = scale_i(w.hole_lines_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_blk") {
		w.blocker_safe = scale_i(w.blocker_safe, dv);
		w.blocker_cheese = scale_i(w.blocker_cheese, dv);
		w.blocker_critical = scale_i(w.blocker_critical, dv);
		w.extra_blocker_safe = scale_i(w.extra_blocker_safe, dv);
		w.extra_blocker_cheese = scale_i(w.extra_blocker_cheese, dv);
		w.extra_blocker_critical = scale_i(w.extra_blocker_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_overhang") {
		w.overhangs_safe = scale_i(w.overhangs_safe, dv);
		w.overhangs_cheese = scale_i(w.overhangs_cheese, dv);
		w.overhangs_critical = scale_i(w.overhangs_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_garb") {
		w.garb_blk_safe = scale_i(w.garb_blk_safe, dv);
		w.garb_blk_cheese = scale_i(w.garb_blk_cheese, dv);
		w.garb_blk_critical = scale_i(w.garb_blk_critical, dv);
		w.garb_open_safe = scale_i(w.garb_open_safe, dv);
		w.garb_open_cheese = scale_i(w.garb_open_cheese, dv);
		w.garb_open_critical = scale_i(w.garb_open_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_garb_blk") {
		w.garb_blk_safe = scale_i(w.garb_blk_safe, dv);
		w.garb_blk_cheese = scale_i(w.garb_blk_cheese, dv);
		w.garb_blk_critical = scale_i(w.garb_blk_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_garb_open") {
		w.garb_open_safe = scale_i(w.garb_open_safe, dv);
		w.garb_open_cheese = scale_i(w.garb_open_cheese, dv);
		w.garb_open_critical = scale_i(w.garb_open_critical, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_tslot") {
		for (int i = 0; i < 4; ++i) {
			w.tslot_safe[i] = scale_i(w.tslot_safe[i], dv);
			w.tslot_cheese[i] = scale_i(w.tslot_cheese[i], dv);
		}
		w.compound_tslot_bonus = scale_i(w.compound_tslot_bonus, dv);
		w.compound_bridge_bonus = scale_i(w.compound_bridge_bonus, dv);
		w.tst_setup_bonus = scale_i(w.tst_setup_bonus, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_tvalley") {
		w.t_valley_safe = scale_i(w.t_valley_safe, dv);
		w.t_valley_cheese = scale_i(w.t_valley_cheese, dv);
		g.has_custom_w = true;
	}
	else if (k == "t_partial_overhang_relief") { w.t_partial_overhang_relief = to_i(dv); g.has_custom_w = true; }
	else if (k == "mini_b2b_bonus") { w.mini_b2b_bonus = to_i(dv); g.has_custom_w = true; }
	else if (k == "g_ts1") {
		w.ts_action_safe[0] = scale_i(w.ts_action_safe[0], dv);
		w.ts_action_cheese[0] = scale_i(w.ts_action_cheese[0], dv);
		g.has_custom_w = true;
	}
	else if (k == "g_hold") {
		w.hold_t_reserve = scale_i(w.hold_t_reserve, dv);
		w.hold_i_reserve = scale_i(w.hold_i_reserve, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_atk") {
		w.sent_weight = scale_i(w.sent_weight, dv);
		w.canceled_bonus = scale_i(w.canceled_bonus, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_tspin") {
		for (int i = 0; i < 3; ++i) {
			w.ts_action_safe[i] = scale_i(w.ts_action_safe[i], dv);
			w.ts_action_cheese[i] = scale_i(w.ts_action_cheese[i], dv);
		}
		g.has_custom_w = true;
	}
	else if (k == "g_tetris") { w.tetris_bonus = scale_i(w.tetris_bonus, dv); g.has_custom_w = true; }
	else if (k == "g_b2b") {
		w.b2b_hit_safe = scale_i(w.b2b_hit_safe, dv);
		w.b2b_hit_cheese = scale_i(w.b2b_hit_cheese, dv);
		w.b2b_break_safe = scale_i(w.b2b_break_safe, dv);
		w.b2b_break_cheese = scale_i(w.b2b_break_cheese, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_combo") {
		w.combo_safe = scale_i(w.combo_safe, dv);
		w.combo_cheese = scale_i(w.combo_cheese, dv);
		w.combo_tetris = scale_i(w.combo_tetris, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_clear_pen") {
		for (int i = 0; i < 3; ++i) w.safe_clear[i] = scale_i(w.safe_clear[i], dv);
		g.has_custom_w = true;
	}
	else if (k == "g_dirty_clear") {
		for (int i = 0; i < 3; ++i) w.dirty_clear[i] = scale_i(w.dirty_clear[i], dv);
		g.has_custom_w = true;
	}
	else if (k == "g_waste") {
		w.t_penalty_safe = scale_i(w.t_penalty_safe, dv);
		w.t_penalty_cheese = scale_i(w.t_penalty_cheese, dv);
		w.i_penalty = scale_i(w.i_penalty, dv);
		g.has_custom_w = true;
	}
	else if (k == "g_pend") { w.pending_penalty = scale_i(w.pending_penalty, dv); g.has_custom_w = true; }
	else if (k == "leaf_b2b_bonus") { w.leaf_b2b_bonus = to_i(dv); g.has_custom_w = true; }
	else if (k == "leaf_combo_bonus") { w.leaf_combo_bonus = to_i(dv); g.has_custom_w = true; }
	else if (k == "soft_drop_scale") {
		w.soft_drop_base = scale_i(w.soft_drop_base, dv);
		w.soft_drop_step = scale_i(w.soft_drop_step, dv);
		w.soft_drop_cap = scale_i(w.soft_drop_cap, dv);
		g.has_custom_w = true;
	}
	// ---- B) 节奏与爆发超参 (SearchParams::tempo / burst) ----
	else if (k == "burst_lin") sp.burst_lin = std::clamp(dv, 0.0, 2.0);
	else if (k == "burst_quad") sp.burst_quad = std::clamp(dv, 0.0, 0.25);
	else if (k == "tempo_dry_start") sp.tempo_dry_start = std::clamp(to_i(dv), 4, 12);
	else if (k == "tempo_dry_lin") sp.tempo_dry_lin = std::clamp(dv, 0.0, 3.5);
	else if (k == "tempo_dry_quad") sp.tempo_dry_quad = std::clamp(dv, 0.0, 1.5);
	else if (k == "tempo_atk_pen") sp.tempo_atk_pen = std::clamp(dv, 0.0, 3.5);
	// ---- C) NNUE 融合门控 (SearchParams::nn_*) ----
	else if (k == "nn_heur_leaf_scale") sp.nn_heur_leaf_scale = std::clamp(dv, 0.30, 1.50);
	else if (k == "nn_leaf_pol_scale") sp.nn_leaf_pol_scale = std::clamp(dv, 0.0, 2.0);
	else if (k == "nn_leaf_val_scale") sp.nn_leaf_val_scale = std::clamp(dv, 0.0, 6.0);
	else if (k == "nn_leaf_cap") sp.nn_leaf_cap = std::clamp(dv, 0.0, 8.0);
	else if (k == "nn_prior_heur_w") sp.nn_prior_heur_w = std::clamp(dv, 0.05, 1.0);
	else if (k == "nn_prior_pol_w") sp.nn_prior_pol_w = std::clamp(dv, 0.0, 4.0);
	else if (k == "nn_prior_val_w") sp.nn_prior_val_w = std::clamp(dv, 0.0, 4.0);
	else if (k == "nn_root_pol_scale") sp.nn_root_pol_scale = std::clamp(dv, 0.0, 2.0);
	else if (k == "nn_root_pol_cap") sp.nn_root_pol_cap = std::clamp(dv, 0.0, 4.0);
	else if (k == "nn_max_depth") sp.nn_max_depth = std::clamp(to_i(dv), 0, 5);
	else if (k == "nn_horizon_enable") sp.nn_horizon_enable = (dv >= 0.5);
	// ---- D) 纯 PW-HBTS 搜索超参（严格遵守 RULE-12 / RULE-15 边界） ----
	else if (k == "spread_c") sp.spread_c = std::clamp(dv, 0.0, 0.80);
	else if (k == "bv_w_base") sp.bv_w_base = std::clamp(dv, 0.30, 0.92);
	else if (k == "bv_w_prog") sp.bv_w_prog = std::clamp(dv, 0.0, 0.45);
	else if (k == "getbest_bv_w") sp.getbest_bv_w = std::clamp(dv, 0.40, 1.0);
	else if (k == "d0_min_top_cap") sp.d0_min_top_cap = std::clamp(to_i(dv), 6, 60);
	else if (k == "d0_check_lim") sp.d0_check_lim = std::clamp(to_i(dv), 2, 12);
	else if (k == "d1_min_top_cap") sp.d1_min_top_cap = std::clamp(to_i(dv), 2, 20);
	else if (k == "d1_check_lim") sp.d1_check_lim = std::clamp(to_i(dv), 1, 8);
	else if (k == "d2_min_top_cap") sp.d2_min_top_cap = std::clamp(to_i(dv), 1, 12);
	else if (k == "d2_check_lim") sp.d2_check_lim = std::clamp(to_i(dv), 1, 6);
	else if (k == "inherit_n_cap") sp.inherit_n_cap = std::clamp(to_i(dv), 2, 24);
	// ---- E) C7/C10 Schedule 超参（强制保留完备下界：anytime_eps>=0.03, pw_pow>=0.16） ----
	else if (k == "omega") sc.omega = std::clamp(dv, 0.25, 1.40);
	else if (k == "kappa0") sc.kappa0 = std::clamp(dv, 0.20, 6.0);
	else if (k == "anytime_eps") sc.anytime_eps_coef = std::clamp(dv, 0.03, 0.60);
	else if (k == "pw_d0_c") sc.pw_d0_c = std::clamp(dv, 0.80, 3.0);
	else if (k == "pw_d0_pow") sc.pw_d0_pow = std::clamp(dv, 0.16, 0.50);
	else if (k == "pw_d1_c") sc.pw_d1_c = std::clamp(dv, 0.75, 2.5);
	else if (k == "pw_d1_pow") sc.pw_d1_pow = std::clamp(dv, 0.16, 0.45);
	else if (k == "pw_d2_c") sc.pw_d2_c = std::clamp(dv, 0.70, 2.2);
	else if (k == "pw_d2_pow") sc.pw_d2_pow = std::clamp(dv, 0.16, 0.42);
	else if (k == "pw_d3_c") sc.pw_d3_c = std::clamp(dv, 0.70, 2.0);
	else if (k == "pw_d3_pow") sc.pw_d3_pow = std::clamp(dv, 0.16, 0.40);
}

GenomeConfig load_genome(const std::string& genome_path, const std::string& inline_spec) {
	GenomeConfig g{};
	if (!genome_path.empty()) {
		std::ifstream ifs(genome_path);
		if (ifs) {
			std::ostringstream ss;
			ss << ifs.rdbuf();
			const std::string txt = ss.str();
			// 支持扁平 JSON ("key": 1.23) 或 key=value 文本格式
			std::size_t i = 0;
			while (i < txt.size()) {
				const std::size_t q1 = txt.find('"', i);
				if (q1 == std::string::npos) break;
				const std::size_t q2 = txt.find('"', q1 + 1);
				if (q2 == std::string::npos) break;
				const std::string key = txt.substr(q1 + 1, q2 - q1 - 1);
				std::size_t colon = q2 + 1;
				while (colon < txt.size() && (txt[colon] == ' ' || txt[colon] == '\t' || txt[colon] == '\r' || txt[colon] == '\n')) ++colon;
				if (colon < txt.size() && txt[colon] == ':') {
					std::size_t vpos = colon + 1;
					while (vpos < txt.size() && (txt[vpos] == ' ' || txt[vpos] == '\t' || txt[vpos] == '\r' || txt[vpos] == '\n')) ++vpos;
					if (vpos < txt.size() && (txt[vpos] == '-' || txt[vpos] == '+' || (txt[vpos] >= '0' && txt[vpos] <= '9'))) {
						char* endp = nullptr;
						const double val = std::strtod(txt.c_str() + vpos, &endp);
						if (endp && endp > txt.c_str() + vpos) {
							apply_genome_kv(g, key, val);
							i = static_cast<std::size_t>(endp - txt.c_str());
							continue;
						}
					}
					else if (txt.compare(vpos, 4, "true") == 0) {
						apply_genome_kv(g, key, 1.0);
						i = vpos + 4;
						continue;
					}
					else if (txt.compare(vpos, 5, "false") == 0) {
						apply_genome_kv(g, key, 0.0);
						i = vpos + 5;
						continue;
					}
				}
				i = q2 + 1;
			}
		}
	}
	if (!inline_spec.empty()) {
		std::size_t pos = 0;
		while (pos < inline_spec.size()) {
			const std::size_t comma = inline_spec.find(',', pos);
			const std::string tok = inline_spec.substr(pos, comma == std::string::npos ? std::string::npos : (comma - pos));
			pos = (comma == std::string::npos) ? inline_spec.size() : (comma + 1);
			if (tok.empty()) continue;
			const std::size_t eq = tok.find('=');
			if (eq == std::string::npos) continue;
			try {
				apply_genome_kv(g, tok.substr(0, eq), std::stod(tok.substr(eq + 1)));
			}
			catch (...) {}
		}
	}
	return g;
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
			const float ep_res = std::clamp(G / 20.0f, -0.45f, 0.45f);
			const auto& cs = traj[t].cands;
			if (cs.size() < 2) continue;
			const std::uint32_t my_gid = gid.fetch_add(1, std::memory_order_relaxed) + 1;
			for (const auto& sn : cs) {
				const float vt = std::clamp(sn.mcts_v + 0.50f * ep_res, -2.2f, 2.2f);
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
			double raw_res[16]{};
			double mean_res = 0.0;
			pw::TetrisEnv snaps[12] = { env, env, env, env, env, env, env, env, env, env, env, env };
			for (std::size_t k = 0; k < K; ++k) {
				auto& copy = snaps[k];
				copy.reset_search_path();
				copy.enable_virtual_garbage();
				copy.step(result.roots[k].action);
				if (result.roots[k].action == result.best) rec.chosen = k;
				const double root_v = result.roots[k].has_best
					? (0.80 * result.roots[k].best_v + 0.20 * result.roots[k].ci.mean)
					: result.roots[k].ci.mean;
				raw_res[k] = (result.root_board + root_v) - (copy.last_step_acc() + copy.heuristic_board_score());
				mean_res += raw_res[k];
			}
			mean_res /= static_cast<double>(K);
			for (std::size_t k = 0; k < K; ++k) {
				const float mv = static_cast<float>(std::clamp((raw_res[k] - mean_res) / 10.0, -2.0, 2.0));
				rec.cands.push_back(snaps[k].make_snap(mv, static_cast<float>(sharp_w[k] / sharp_sum)));
			}
			// OOD 负样本注入：统一零中心残差尺度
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
				copy.enable_virtual_garbage();
				copy.step(neg);
				const double neg_v = copy.evaluate_fair(result.root_board, result.root_prior_rate);
				const double neg_res = (result.root_board + neg_v) - (copy.last_step_acc() + copy.heuristic_board_score());
				const float mv = static_cast<float>(std::clamp((neg_res - mean_res) / 10.0, -2.2, 0.0));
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

// 仅用于 live.jsonl (g == 0) 的精确逐格落子颜色追踪器（零搜索开销，1..7=I/O/T/S/Z/J/L，8=垃圾行）
struct LiveColorBoard {
	std::array<std::array<std::uint8_t, 10>, 40> cells{};

	void reset() noexcept { cells = {}; }

	void apply_action(const pw::TetrisEnv::Action& act, const TetrisMap& pre_map,
		const TetrisMap& post_map, int rise) noexcept {
		TetrisMap tmp = pre_map;
		(void)act.land.attach<false>(tmp);
		const std::uint8_t cid = static_cast<std::uint8_t>(std::clamp(pw::piece_id(act.land.type) + 1, 1, 7));
		for (const auto& pt : act.land.data().points) {
			const int gx = act.land.x + pt.x, gy = act.land.y + pt.y;
			if (static_cast<unsigned>(gx) < 10U && static_cast<unsigned>(gy) < 40U)
				cells[static_cast<std::size_t>(gy)][static_cast<std::size_t>(gx)] = cid;
		}
		std::uint64_t cleared = 0;
		const int ncl = tmp.clear_lines(&cleared);
		if (ncl > 0) {
			std::array<std::array<std::uint8_t, 10>, 40> nxt{};
			int dst = 0;
			for (int y = 0; y < 40; ++y) {
				if ((cleared >> y) & 1ULL) continue;
				nxt[static_cast<std::size_t>(dst++)] = cells[static_cast<std::size_t>(y)];
			}
			cells = nxt;
		}
		// 严格按 TetrisEnv 实际顶起行数推入灰阶垃圾行（8），绝不用 roof 高度差误判普通落子！
		if (rise > 0) {
			const int r = (std::min)(rise, 40);
			for (int y = 39; y >= r; --y)
				cells[static_cast<std::size_t>(y)] = cells[static_cast<std::size_t>(y - r)];
			for (int y = 0; y < r; ++y) {
				const std::uint64_t rm = post_map.row(y);
				for (int x = 0; x < 10; ++x)
					cells[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] = ((rm >> x) & 1ULL) ? 8U : 0U;
			}
		}
		// 比特精确同步可视区占用状态（仅清理空位；绝不把当前块颜色串染到历史格）
		std::uint16_t r20[20]{};
		post_map.to_rows20(r20);
		for (int y = 0; y < 20; ++y) {
			for (int x = 0; x < 10; ++x) {
				if ((r20[y] >> x) & 1U) {
					if (cells[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] == 0U)
						cells[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] = 8U;
				}
				else {
					cells[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] = 0U;
				}
			}
		}
	}

	[[nodiscard]] std::string encode20() const {
		std::string s;
		s.reserve(200);
		for (int y = 0; y < 20; ++y)
			for (int x = 0; x < 10; ++x)
				s.push_back(static_cast<char>('0' + cells[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)]));
		return s;
	}
};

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
				LiveColorBoard lcb{};
				while (!env.is_terminal() && env.pieces() < static_cast<std::size_t>(o.pieces)) {
					auto r = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
						std::chrono::steady_clock::now() + std::chrono::hours(1));
					total_sims.fetch_add(r.sims, std::memory_order_relaxed);
					if (r.inherited_nodes > 0) { g_inh_nodes += r.inherited_nodes; ++g_inh_steps; }
					if (!r.found) break;
					TetrisMap pre_m;
					if (g == 0 && live) pre_m = env.board_map();
					const int sent = env.step_and_get_sent(r.best);
					if (g == 0 && live) lcb.apply_action(r.best, pre_m, env.board_map(), env.last_rise());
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
							<< ",\"pend\":" << env.pending_garbage()
							<< ",\"cells\":\"" << lcb.encode20() << "\"}\n";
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

// ============================================================================
//  32-bit MisaMino v2 DLL 无头对抗客户端（托管 zzz_toj_v08.dll 等）
//  + 精确 TOJ 回合制 1v1 竞技场（zzz-gen / zzz-eval / sp-gen / sp-arena）
// ============================================================================
constexpr std::uint32_t kMisaRpcMagic = 0x4D495341U;

#pragma pack(push, 1)
struct MisaRpcReq {
	std::uint32_t magic = kMisaRpcMagic;
	std::int32_t cmd = 1; // 0=info, 1=think, 2=quit
	std::int32_t overfield[8]{};
	std::int32_t field[23]{};
	std::int32_t field_w = 10;
	std::int32_t field_h = 22;
	std::int32_t b2b = 0;
	std::int32_t combo = 0;
	std::int32_t x = 3;
	std::int32_t y = 1;
	std::int32_t spin = 0;
	std::int32_t upcomeAtt = 0;
	std::int32_t maxDepth = 6;
	std::int32_t level = 8;
	std::int32_t player = 1;
	char next[16]{};
	char hold = ' ';
	char active = ' ';
	std::uint8_t curCanHold = 1;
	std::uint8_t canhold = 1;
	std::uint8_t can180spin = 1;
	std::uint8_t pad[3]{};
};

struct MisaRpcResp {
	std::uint32_t magic = kMisaRpcMagic;
	std::uint32_t len = 0;
	char data[256]{};
};
#pragma pack(pop)

static_assert(sizeof(MisaRpcReq) == 200);
static_assert(sizeof(MisaRpcResp) == 264);

constexpr char piece_to_misa_char(Piece p) noexcept {
	switch (p) {
	case Piece::O: return 'O';
	case Piece::I: return 'I';
	case Piece::T: return 'T';
	case Piece::L: return 'L';
	case Piece::J: return 'J';
	case Piece::S: return 'S';
	case Piece::Z: return 'Z';
	default: return ' ';
	}
}

bool pipe_read_exact(HANDLE h, void* dst, std::size_t n) noexcept {
	auto* p = static_cast<std::uint8_t*>(dst);
	std::size_t got = 0;
	while (got < n) {
		DWORD chunk = 0;
		if (!ReadFile(h, p + got, static_cast<DWORD>(n - got), &chunk, nullptr) || chunk == 0) return false;
		got += chunk;
	}
	return true;
}

bool pipe_write_exact(HANDLE h, const void* src, std::size_t n) noexcept {
	const auto* p = static_cast<const std::uint8_t*>(src);
	std::size_t sent = 0;
	while (sent < n) {
		DWORD chunk = 0;
		if (!WriteFile(h, p + sent, static_cast<DWORD>(n - sent), &chunk, nullptr) || chunk == 0) return false;
		sent += chunk;
	}
	return true;
}

class ZzzDllClient {
	std::string worker_exe_, dll_path_;
	HANDLE h_write_ = nullptr, h_read_ = nullptr, h_proc_ = nullptr;

	void close_handles(bool terminate = false) noexcept {
		if (h_write_) { CloseHandle(h_write_); h_write_ = nullptr; }
		if (h_read_) { CloseHandle(h_read_); h_read_ = nullptr; }
		if (h_proc_) {
			if (terminate && WaitForSingleObject(h_proc_, 150) == WAIT_TIMEOUT)
				TerminateProcess(h_proc_, 0);
			CloseHandle(h_proc_);
			h_proc_ = nullptr;
		}
	}

	bool ensure_started() noexcept {
		if (h_proc_ && WaitForSingleObject(h_proc_, 0) == WAIT_TIMEOUT) return true;
		close_handles(true);

		SECURITY_ATTRIBUTES sa{};
		sa.nLength = sizeof(sa);
		sa.bInheritHandle = TRUE;

		HANDLE c_in_rd = nullptr, c_in_wr = nullptr;
		HANDLE c_out_rd = nullptr, c_out_wr = nullptr;
		if (!CreatePipe(&c_in_rd, &c_in_wr, &sa, 0)) return false;
		if (!CreatePipe(&c_out_rd, &c_out_wr, &sa, 0)) {
			CloseHandle(c_in_rd); CloseHandle(c_in_wr);
			return false;
		}
		SetHandleInformation(c_in_wr, HANDLE_FLAG_INHERIT, 0);
		SetHandleInformation(c_out_rd, HANDLE_FLAG_INHERIT, 0);

		STARTUPINFOA si{};
		si.cb = sizeof(si);
		si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
		si.wShowWindow = SW_HIDE;
		si.hStdInput = c_in_rd;
		si.hStdOutput = c_out_wr;
		si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

		PROCESS_INFORMATION pi{};
		std::string cmd = "\"" + worker_exe_ + "\" --dll \"" + dll_path_ + "\"";
		const BOOL ok = CreateProcessA(
			worker_exe_.c_str(), cmd.data(), nullptr, nullptr, TRUE,
			CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, nullptr, &si, &pi);
		CloseHandle(c_in_rd);
		CloseHandle(c_out_wr);
		if (!ok) {
			CloseHandle(c_in_wr);
			CloseHandle(c_out_rd);
			return false;
		}
		CloseHandle(pi.hThread);
		h_proc_ = pi.hProcess;
		h_write_ = c_in_wr;
		h_read_ = c_out_rd;
		return true;
	}

public:
	ZzzDllClient(std::string worker_exe, std::string dll_path)
		: worker_exe_(std::move(worker_exe)), dll_path_(std::move(dll_path)) {}
	~ZzzDllClient() { shutdown(); }
	ZzzDllClient(const ZzzDllClient&) = delete;
	ZzzDllClient& operator=(const ZzzDllClient&) = delete;

	void shutdown() noexcept {
		if (h_write_) {
			MisaRpcReq q{};
			q.cmd = 2;
			(void)pipe_write_exact(h_write_, &q, sizeof(q));
		}
		close_handles(true);
	}

	std::string query_name(int level) {
		MisaRpcReq req{};
		req.cmd = 0;
		req.level = level;
		for (int attempt = 0; attempt < 2; ++attempt) {
			if (!ensure_started()) return "ZZZ_ERR";
			MisaRpcResp resp{};
			if (pipe_write_exact(h_write_, &req, sizeof(req))
				&& pipe_read_exact(h_read_, &resp, sizeof(resp))
				&& resp.magic == kMisaRpcMagic) {
				return std::string(resp.data, (std::min<std::size_t>)(resp.len, sizeof(resp.data) - 1));
			}
			close_handles(true);
		}
		return "ZZZ_ERR";
	}

	std::string think(const TetrisMap& map, Piece cur, Piece hold, bool can_hold,
		std::span<const Piece> next6, int b2b, int combo, int up_att, int level, int player, bool can180) {
		MisaRpcReq req{};
		req.cmd = 1;
		for (int d = 0, s = 22; d < 23; ++d, --s)
			req.field[s] = static_cast<std::int32_t>(map.row(d) & 0x3FFULL);
		for (int d = 23, s = 0; s < 8; ++d, ++s)
			req.overfield[s] = static_cast<std::int32_t>(map.row(d) & 0x3FFULL);
		req.field_w = 10;
		req.field_h = 22;
		req.b2b = b2b;
		req.combo = combo;
		req.x = 3;
		req.y = 1;
		req.spin = 0;
		req.upcomeAtt = (std::max)(0, up_att);
		req.maxDepth = static_cast<std::int32_t>((std::min<std::size_t>)(next6.size(), 6u));
		req.level = level;
		req.player = player;
		for (int i = 0; i < req.maxDepth; ++i) req.next[i] = piece_to_misa_char(next6[static_cast<std::size_t>(i)]);
		req.hold = piece_to_misa_char(hold);
		req.active = piece_to_misa_char(cur);
		req.curCanHold = can_hold ? 1 : 0;
		req.canhold = 1;
		req.can180spin = can180 ? 1 : 0;

		for (int attempt = 0; attempt < 2; ++attempt) {
			if (!ensure_started()) return "V";
			MisaRpcResp resp{};
			if (pipe_write_exact(h_write_, &req, sizeof(req))
				&& pipe_read_exact(h_read_, &resp, sizeof(resp))
				&& resp.magic == kMisaRpcMagic) {
				return std::string(resp.data, (std::min<std::size_t>)(resp.len, sizeof(resp.data) - 1));
			}
			close_handles(true);
		}
		return "V";
	}
};

// 严格 SRS + MisaMino 180 踢墙物理执行器：把 zzz_toj_v08.dll 返回的动作串无损还原为 TetrisEnv::Action
std::pair<pw::TetrisEnv::Action, bool> execute_misa_path(
	const TetrisMap& map, Piece cur, Piece hold, bool can_hold, Piece next0,
	int dy_spawn, std::string_view path) noexcept {
	bool use_hold = false;
	std::size_t idx = 0;
	if (!path.empty() && path[0] == 'v' && can_hold) {
		use_hold = true;
		idx = 1;
	}
	const Piece active = use_hold ? (hold != Piece::None ? hold : next0) : cur;
	if (active == Piece::None) return { {}, false };

	TetrisNode tn = TetrisNode::spawn(active, &map, dy_spawn);
	if (!tn.check(map)) return { { tn, use_hold }, false };

	auto try_180 = [&](const TetrisNode& src) noexcept -> std::optional<TetrisNode> {
		if (src.type == Piece::O) return std::nullopt;
		const int nr = (src.rs + 2) & 3;
		// 完整 4 朝向 MisaMino/TOJ/TETR.IO 标准 180° 旋转踢墙表（向上为 +y，rs: 0=N, 1=E, 2=S, 3=W）
		static constexpr int k180[4][6][2] = {
			{ {0,0}, {0,1},  {1,1},  {-1,1},  {1,0},  {-1,0} }, // 0 -> 2
			{ {0,0}, {1,0},  {1,2},  {1,1},   {0,2},  {0,1}  }, // 1 -> 3
			{ {0,0}, {0,-1}, {-1,-1},{1,-1},  {-1,0}, {1,0}  }, // 2 -> 0
			{ {0,0}, {-1,0}, {-1,2}, {-1,1},  {0,2},  {0,1}  }, // 3 -> 1
		};
		for (const auto& k : k180[src.rs & 3]) {
			if (src.check(map, src.x + k[0], src.y + k[1], nr)) {
				TetrisNode out(src.type, src.x + k[0], src.y + k[1], nr);
				out.lastRotate = true;
				return out;
			}
		}
		return std::nullopt;
	};

	bool ok = true;
	for (; idx < path.size(); ++idx) {
		const char ch = path[idx];
		if (ch == 'l') {
			if (auto n = TetrisNode::shift(tn, map, -1, 0)) { tn = *n; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'L') {
			while (auto n = TetrisNode::shift(tn, map, -1, 0)) { tn = *n; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'r') {
			if (auto n = TetrisNode::shift(tn, map, 1, 0)) { tn = *n; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'R') {
			while (auto n = TetrisNode::shift(tn, map, 1, 0)) { tn = *n; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'd') {
			if (auto n = TetrisNode::shift(tn, map, 0, -1)) { tn = *n; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'D') {
			const int d = tn.getDrop(map);
			if (d > 0) { tn.y -= d; tn.lastRotate = false; tn.kick4 = false; }
		}
		else if (ch == 'z') {
			if (auto n = TetrisNode::rotate<true>(tn, map)) tn = *n;
			else ok = false;
		}
		else if (ch == 'c') {
			if (auto n = TetrisNode::rotate<false>(tn, map)) tn = *n;
			else ok = false;
		}
		else if (ch == 'x' || ch == 'a' || ch == 'f') {
			if (auto n = try_180(tn)) tn = *n;
			else ok = false;
		}
		else if (ch == 'V') {
			const int d = tn.getDrop(map);
			if (d > 0) { tn.y -= d; tn.lastRotate = false; tn.kick4 = false; }
			break;
		}
		else if (ch != ' ' && ch != '\r' && ch != '\n' && ch != '\t') {
			ok = false;
		}
	}
	const int d = tn.getDrop(map);
	if (d > 0) { tn.y -= d; tn.lastRotate = false; tn.kick4 = false; }
	tn.corner3<true>(map);
	if (!tn.check(map)) ok = false;
	tn = tn.canonicalize();
	return { pw::TetrisEnv::Action{ tn, use_hold }, ok };
}

struct BagStream {
	std::vector<Piece> seq;
	std::mt19937 rng;

	explicit BagStream(unsigned seed) : rng(seed) { ensure(64); }

	void ensure(std::size_t n) {
		while (seq.size() < n) {
			std::array<Piece, 7> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
			std::shuffle(bag.begin(), bag.end(), rng);
			seq.insert(seq.end(), bag.begin(), bag.end());
		}
	}
	std::array<Piece, 6> slice6(std::size_t pos) {
		ensure(pos + 8);
		std::array<Piece, 6> out{};
		for (int i = 0; i < 6; ++i) out[static_cast<std::size_t>(i)] = seq[pos + static_cast<std::size_t>(i)];
		return out;
	}
};

struct AdvStepRec {
	std::vector<pw::TetrisEnv::SampleSnap> cands;
	std::vector<float> cand_heur; // post-move heuristic_board_score() aligned with cands for Residual NNUE targets
	std::size_t chosen = 0;
	std::size_t step_idx = 0;
	float reward = 0.0f;
	float combat_net = 0.0f;
	bool did_clear = false;
	int post_sent = 0;
	int post_holes = 0;
	int post_mh = 0;
	int post_clear_dist = 1;
	int step_atk = 0;
	int step_lines = 0;
	int step_rise = 0;
	int post_self_holes = 0;
};

float compute_adv_step_reward(const pw::TetrisEnv& env,
	std::size_t pre_sent, std::size_t pre_can, std::size_t pre_b2b,
	std::size_t pre_t1, std::size_t pre_t2, std::size_t pre_t3, std::size_t pre_t4,
	std::size_t pre_pc, std::size_t pre_wt, std::size_t pre_wi, std::size_t pre_cts,
	std::size_t pre_atk, bool pre_b2b_on, int pre_holes, bool kill_focus = false) noexcept {
	const float step_atk = static_cast<float>(env.total_attack() - pre_atk);
	const int step_burned = env.last_burned();
	const int post_holes = env.holes();
	const bool broke_b2b_clean = pre_b2b_on && !env.b2b_active() && post_holes <= 2 && env.max_height() < env.critical_height() - 3;
	const float burst_eff = (step_atk > 0.0f && step_burned > 0) ? (step_atk / static_cast<float>(step_burned)) : 0.0f;
	const int dry = env.dry_streak();
	const float dry_pen = (dry >= 5) ? (0.28f * static_cast<float>(dry - 4) + 0.08f * static_cast<float>((dry - 4) * (dry - 4))) : 0.0f;
	const float hole_lvl_pen = (post_holes >= 3) ? (0.14f * static_cast<float>(post_holes - 2)) : 0.0f;
	const int step_sent = static_cast<int>(env.total_sent() - pre_sent);
	const int cd = env.clear_dist();
	float cd_term = 0.0f;
	if (env.max_height() >= 7 || env.pending_garbage() >= 2 || post_holes >= 3) {
		if (cd <= 1) cd_term += 0.18f;
		else {
			const float ex = static_cast<float>(cd - 1);
			cd_term -= 0.30f * ex + 0.14f * ex * (ex - 1.0f);
			if (step_sent >= 2) cd_term -= 0.35f * ex;
		}
	}
	// Stage 3 AlphaZero 自博弈自动将中间过程分衰减至 0.25x，使终局击杀 (+32/-32) 压倒性高于单发 T3 (~+3.6)，杜绝贪分浪输！
	const float scale = kill_focus ? 0.25f : 1.0f;
	return scale * (0.25f
		+ 1.00f * static_cast<float>(env.total_sent() - pre_sent)
		+ 1.15f * static_cast<float>(env.total_canceled() - pre_can)
		+ (env.b2b_hits() > pre_b2b ? 1.25f : 0.0f)
		- (broke_b2b_clean ? 1.25f : 0.0f)
		+ (env.t1() > pre_t1 ? 0.30f : 0.0f)
		+ (env.t2() > pre_t2 ? 2.60f : 0.0f)
		+ (env.t3() > pre_t3 ? 6.80f : 0.0f)
		+ (env.compound_tslots() > pre_cts ? 2.40f : 0.0f)
		+ (env.tetrises() > pre_t4 ? 1.45f : 0.0f)
		+ (env.pc_count() > pre_pc ? 6.50f : 0.0f)
		+ (step_atk >= 10.0f ? 3.50f : 0.0f)
		+ 0.20f * (std::min)(burst_eff, 6.0f)
		- (post_holes > pre_holes ? 0.45f * static_cast<float>(post_holes - pre_holes) : 0.0f)
		+ (post_holes < pre_holes ? 0.35f * static_cast<float>(pre_holes - post_holes) : 0.0f)
		- hole_lvl_pen + cd_term
		- (env.waste_t() > pre_wt ? 0.70f : 0.0f)
		- (env.waste_i() > pre_wi ? 0.20f : 0.0f)
		- dry_pen);
}

// 生存优先 + 胜负塑形终局回报：
//   - Stage 1/2 (kill_focus=false)：胜 +18 > 单发 T3 (+13.7)，负 -14 + 5*tanh 保留低方差平滑生存梯度
//   - Stage 3   (kill_focus=true) ：胜 +32 / 负 -32（击杀权重 >9x 单发 T3），杜绝“贪大招不补刀”
float compute_adv_terminal(bool self_dead, bool opp_dead, std::size_t self_pcs, std::size_t self_net, std::size_t opp_net, bool kill_focus = false) noexcept {
	if (kill_focus) {
		if (!self_dead && opp_dead) return 32.0f;
		if (self_dead && !opp_dead) {
			const float surv_tie = 3.0f * std::tanh((static_cast<float>(self_pcs) - 100.0f) / 100.0f);
			return -32.0f + surv_tie;
		}
		const float diff = static_cast<float>(static_cast<std::int64_t>(self_net) - static_cast<std::int64_t>(opp_net));
		return std::clamp(0.45f * diff, -10.0f, 10.0f);
	}
	if (!self_dead && opp_dead) return 18.0f;
	if (self_dead && !opp_dead) {
		const float surv_bonus = 5.0f * std::tanh((static_cast<float>(self_pcs) - 80.0f) / 90.0f);
		return -14.0f + surv_bonus;
	}
	const float diff = static_cast<float>(static_cast<std::int64_t>(self_net) - static_cast<std::int64_t>(opp_net));
	return std::clamp(4.0f + 0.40f * diff, -4.0f, 12.0f);
}

void flush_adv_episode(NNUEEngine& writer, std::atomic<std::uint32_t>& gid,
	const std::vector<AdvStepRec>& traj, float terminal, float anchor_blend = 0.55f, float /*g_div*/ = 6.5f,
	int start_step = 0, const std::vector<float>* ext_V = nullptr,
	bool self_dead = false, bool kill_focus = false, bool train_policy = true) {
	const int begin_t = (std::max)(0, start_step);
	const bool is_teacher = (anchor_blend <= 1e-6f);
	const int T = static_cast<int>(traj.size());
	std::vector<int> step_gap(static_cast<std::size_t>(T), 0);
	{
		int next_clr_t = -1;
		for (int t = T - 1; t >= 0; --t) {
			step_gap[static_cast<std::size_t>(t)] = (next_clr_t > t)
				? (next_clr_t - t)
				: (self_dead ? (std::min)(8, (T - 1 - t) + 3) : 0);
			if (traj[static_cast<std::size_t>(t)].did_clear) next_clr_t = t;
		}
	}
	const float win_end = (terminal >= 15.0f) ? 1.0f
		: (self_dead ? -1.0f : std::clamp(terminal / 18.0f, -0.55f, 0.55f));
	float g_obs = 0.0f;
	for (int t = T - 1; t >= 0; --t) {
		const auto& rec = traj[static_cast<std::size_t>(t)];
		// Value of afterstate s_{t+1} = future observable efficiency-burst return g_obs (from t+1..T-1) + near-death cliff
		const float v_obs = std::tanh(g_obs / 3.2f);
		const float v_death = self_dead
			? (-1.05f * std::exp(-static_cast<float>(T - 1 - t) / 9.0f)) : 0.0f;
		const float mh_pen = -0.045f * static_cast<float>((std::max)(0, rec.post_mh - 8));
		const float v_local = std::clamp(0.75f * v_obs + v_death + mh_pen + 0.30f * win_end, -1.15f, 1.15f);

		// Accumulate step t's observable combat efficiency into g_obs for earlier states t-1..0
		const float atk_f = static_cast<float>(rec.step_atk);
		const float lin_f = static_cast<float>(rec.step_lines);
		const float burst_b = (atk_f >= 4.0f) ? (0.25f * (atk_f - 3.0f)) : 0.0f;
		const float r_obs = (atk_f - 0.55f * lin_f) + burst_b
			- 0.25f * static_cast<float>(rec.step_rise)
			- 0.07f * static_cast<float>((std::max)(0, rec.post_mh - 11))
			- 0.14f * static_cast<float>((std::max)(0, rec.post_self_holes - 1));
		// 修复 P0-3 负偏置：基线从 0.62 校准至 0.30，使胜局均值 > 0 而非接近 0
		g_obs = (r_obs - 0.30f) + 0.88f * g_obs;

		if (t < begin_t) continue;
		const auto& cs = rec.cands;
		if (cs.size() < 2) continue;
		const std::uint32_t my_gid = gid.fetch_add(1, std::memory_order_relaxed) + 1;
		const float inv_others = 1.0f / static_cast<float>(cs.size() - 1);
		for (std::size_t idx = 0; idx < cs.size(); ++idx) {
			const auto& sn = cs[idx];
			// 修复 P0-3 双重扣高：v_local 已含 mh_pen，此处仅按相对候选高差做微调，不再二次叠加绝对高度惩罚
			const float cand_hi_diff = -0.025f * static_cast<float>((std::max)(0, static_cast<int>(sn.mh) - (std::max)(8, rec.post_mh)));
			float vt = 0.0f;
			if (ext_V != nullptr) {
				const float base_v = (rec.step_idx < ext_V->size())
					? std::clamp((*ext_V)[rec.step_idx], -0.80f, 0.80f) : 0.0f;
				const float delta = (idx == rec.chosen) ? 0.30f : (-0.30f * inv_others);
				vt = std::clamp(0.65f * base_v + delta + 0.35f * sn.mcts_v + cand_hi_diff, -1.15f, 1.15f);
			}
			else if (is_teacher) {
				const float delta = (idx == rec.chosen) ? 0.24f : (-0.24f * inv_others);
				vt = std::clamp(v_local + delta + 0.35f * sn.mcts_v + cand_hi_diff, -1.15f, 1.15f);
			}
			else {
				vt = std::clamp(0.80f * v_local + 0.40f * sn.mcts_v + cand_hi_diff, -1.15f, 1.15f);
			}
			const float out_pol = train_policy ? sn.pol : 0.0f;
			writer.write_sample(sn.rows, sn.cur, sn.hold, sn.nq, sn.b2b, sn.cmb, sn.pend, sn.mh, sn.meta, vt, out_pol, my_gid);
		}
	}
}

void emit_live_1v1(std::ofstream& live, std::mutex& live_mtx, int game, const pw::TetrisEnv& self,
	const pw::TetrisEnv& opp, std::size_t inh_nodes, std::string_view opp_name,
	const LiveColorBoard* lcb = nullptr) {
	if (!live) return;
	const auto rows = self.rows20();
	const auto nq = self.next_ids();
	std::ostringstream js;
	js << "{\"game\":" << game << ",\"move\":" << self.pieces() << ",\"rows\":[";
	for (int y = 0; y < 20; ++y) js << (y ? "," : "") << rows[static_cast<std::size_t>(y)];
	js << "],\"cur\":" << pw::piece_id(self.current_piece())
		<< ",\"hold\":" << pw::piece_id(self.hold_piece())
		<< ",\"nq\":[" << int(nq[0]) << "," << int(nq[1]) << "," << int(nq[2]) << "," << int(nq[3]) << "," << int(nq[4]) << "]"
		<< ",\"atk\":" << self.total_attack() << ",\"sent\":" << self.total_sent()
		<< ",\"cancel\":" << self.cancel_rate() << ",\"app\":" << self.app()
		<< ",\"b2b\":" << self.b2b_pct()
		<< ",\"s1\":" << self.single() << ",\"s2\":" << self.double_clear()
		<< ",\"s3\":" << self.triple() << ",\"t4\":" << self.tetrises()
		<< ",\"t0\":" << self.t0() << ",\"t1\":" << self.t1()
		<< ",\"t2\":" << self.t2() << ",\"t3\":" << self.t3()
		<< ",\"wt\":" << self.waste_t() << ",\"wi\":" << self.waste_i()
		<< ",\"ctslot\":" << self.compound_tslots()
		<< ",\"apl\":" << self.apl() << ",\"apbc\":" << self.apbc()
		<< ",\"burned\":" << self.burned_cells() << ",\"inh\":" << inh_nodes
		<< ",\"pc\":" << self.pc_count()
		<< ",\"burst\":" << self.max_attack() << ",\"combo\":" << self.max_combo()
		<< ",\"holes\":" << self.holes() << ",\"mh\":" << self.max_height()
		<< ",\"cd\":" << self.clear_dist()
		<< ",\"crit_h\":" << self.critical_height() << ",\"spawn_y\":" << self.spawn_y()
		<< ",\"pend\":" << self.pending_garbage()
		<< ",\"opp_name\":\"" << opp_name << "\",\"opp_mh\":" << opp.max_height()
		<< ",\"opp_app\":" << opp.app() << ",\"opp_apl\":" << opp.apl()
		<< ",\"opp_atk\":" << opp.total_attack() << ",\"opp_sent\":" << opp.total_sent();
	if (lcb) js << ",\"cells\":\"" << lcb->encode20() << "\"";
	js << "}\n";
	std::lock_guard lk(live_mtx);
	live << js.str();
	live.flush();
}

// 纯 PW-HBTS 一步执行 + 可选采样记录（严格 RULE-12：100% 纯 PW-HBTS）
int hbts_arena_step(TreeContext& tree, pw::TetrisEnv& env, BagStream& bag, std::size_t& qpos,
	std::size_t budget, int limit_ms, std::uint64_t step_seed, bool open_explore,
	std::vector<AdvStepRec>* traj, std::atomic<std::uint64_t>& total_sims, std::size_t* out_inh = nullptr,
	bool kill_focus = false, pw::TetrisEnv::Action* out_act = nullptr,
	const pw::Schedule* sched_override = nullptr) {
	const auto n6 = bag.slice6(qpos);
	env.sync_preview(n6);
	StaticSearchContext cfg{ budget, 0, step_seed, sched_override ? *sched_override : pw::Schedule{}, env.search_params() };
	const auto deadline = (limit_ms > 0)
		? (std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms))
		: (std::chrono::steady_clock::now() + std::chrono::hours(1));
	auto result = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1, deadline);
	total_sims.fetch_add(result.sims, std::memory_order_relaxed);
	if (out_inh) *out_inh = result.inherited_nodes;
	if (!result.found || result.roots.empty()) {
		const pw::TetrisEnv::Action fb{ TetrisNode::spawn(env.current_piece(), &env.board_map(), kDefaultDySpawn).drop(env.board_map()), false };
		if (out_act) *out_act = fb;
		env.step(fb);
		return 0;
	}

	AdvStepRec rec{};
	if (traj && result.roots.size() >= 2) {
		const std::size_t K = (std::min)(std::size_t{ 12 }, result.roots.size());
		rec.cands.reserve(K + 4);
		rec.cand_heur.reserve(K + 4);
		double sharp_sum = 0.0, sharp_w[16]{};
		for (std::size_t k = 0; k < K; ++k) {
			sharp_w[k] = std::pow(static_cast<double>((std::max)(std::size_t{ 1 }, result.roots[k].visits)), 1.35);
			sharp_sum += sharp_w[k];
		}
		double raw_res[16]{};
		double mean_res = 0.0;
		pw::TetrisEnv snaps[12] = { env, env, env, env, env, env, env, env, env, env, env, env };
		for (std::size_t k = 0; k < K; ++k) {
			auto& copy = snaps[k];
			copy.reset_search_path();
			copy.enable_virtual_garbage();
			copy.step(result.roots[k].action);
			if (result.roots[k].action == result.best) rec.chosen = k;
			const double rv = result.roots[k].has_best
				? (0.80 * result.roots[k].best_v + 0.20 * result.roots[k].ci.mean)
				: result.roots[k].ci.mean;
			// 严格零中心残差：减去同一步 post-move (last_step_acc + heuristic_board_score) 再去组均值，彻底消除 +1.5..+2.1 饱和偏置！
			raw_res[k] = (result.root_board + rv) - (copy.last_step_acc() + copy.heuristic_board_score());
			mean_res += raw_res[k];
		}
		mean_res /= static_cast<double>(K);
		for (std::size_t k = 0; k < K; ++k) {
			const float mv = static_cast<float>(std::clamp((raw_res[k] - mean_res) / 10.0, -2.0, 2.0));
			rec.cands.push_back(snaps[k].make_snap(mv, static_cast<float>(sharp_w[k] / sharp_sum)));
		}
		// OOD 负样本注入（统一零中心残差尺度）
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
			copy.enable_virtual_garbage();
			copy.step(neg);
			const double neg_v = copy.evaluate_fair(result.root_board, result.root_prior_rate);
			const double neg_res = (result.root_board + neg_v) - (copy.last_step_acc() + copy.heuristic_board_score());
			const float mv = static_cast<float>(std::clamp((neg_res - mean_res) / 10.0, -2.2, 0.0));
			rec.cands.push_back(copy.make_snap(mv, 0.0f));
			++added_neg;
		}
	}

	pw::TetrisEnv::Action exec_act = result.best;
	if (open_explore && env.pieces() < 10 && result.roots.size() >= 2) {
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
	if (out_act) *out_act = exec_act;

	const auto pre_sent = env.total_sent(), pre_can = env.total_canceled(), pre_b2b = env.b2b_hits(),
		pre_t1 = env.t1(), pre_t2 = env.t2(), pre_t3 = env.t3(), pre_t4 = env.tetrises(),
		pre_pc = env.pc_count(), pre_wt = env.waste_t(), pre_wi = env.waste_i(),
		pre_cts = env.compound_tslots(), pre_atk = env.total_attack(), pre_lines = env.lines();
	const bool pre_b2b_on = env.b2b_active();
	const int pre_holes = env.holes();
	const bool was_empty_hold = (env.hold_piece() == Piece::None);

	const int sent = env.step_and_get_sent(exec_act, true);
	qpos += (exec_act.use_hold && was_empty_hold) ? 2u : 1u;

	if (traj) {
		rec.did_clear = (env.lines() > pre_lines);
		rec.post_sent = sent;
		rec.post_holes = env.holes();
		rec.post_mh = env.max_height();
		rec.post_clear_dist = env.clear_dist();
		rec.step_atk = static_cast<int>(env.total_attack() - pre_atk);
		rec.step_lines = static_cast<int>(env.lines() - pre_lines);
		rec.step_rise = env.last_rise();
		rec.post_self_holes = env.self_holes();
		const float d_sent = static_cast<float>(env.total_sent() - pre_sent);
		const float d_can = static_cast<float>(env.total_canceled() - pre_can);
		const float d_rise = static_cast<float>(env.last_rise());
		const int d_holes = env.holes() - pre_holes;
		const float step_atk = d_sent + d_can;
		const float burst_extra = (step_atk >= 4.0f ? 0.35f * (step_atk - 3.0f) : 0.0f)
			+ (env.combo_count() >= 3 ? 0.25f * static_cast<float>((std::min)(env.combo_count(), 10) - 2) : 0.0f);
		rec.combat_net = d_sent + 1.05f * d_can + burst_extra - 0.85f * d_rise
			- (d_holes > 0 ? 0.35f * static_cast<float>(d_holes) : 0.0f)
			+ (d_holes < 0 ? 0.25f * static_cast<float>(-d_holes) : 0.0f)
			- 0.14f * static_cast<float>((std::max)(0, env.max_height() - 10));
		rec.reward = compute_adv_step_reward(env, pre_sent, pre_can, pre_b2b,
			pre_t1, pre_t2, pre_t3, pre_t4, pre_pc, pre_wt, pre_wi, pre_cts, pre_atk, pre_b2b_on, pre_holes, kill_focus);
		traj->push_back(std::move(rec));
	}
	return sent;
}

// 纯启发基座零中心 Margin 残差标签构造（DAgger 与镜像局共用，即使 env 加载了 champ.nnue 也 100% 对齐纯启发基座！）
bool zzz_teacher_record(const pw::TetrisEnv& env, const pw::TetrisEnv::Action& act, AdvStepRec& rec) {
	auto same_act = [&](const pw::TetrisEnv::Action& a, const pw::TetrisEnv::Action& b) noexcept {
		if (a.use_hold != b.use_hold) return false;
		if (!a.land.same_footprint(b.land)) return false;
		if (a.land.type == Piece::T) {
			const int sa = (a.land.lastRotate && a.land.spin) ? (a.land.mini ? 1 : 2) : 0;
			const int sb = (b.land.lastRotate && b.land.spin) ? (b.land.mini ? 1 : 2) : 0;
			return sa == sb;
		}
		return true;
	};
	pw::TetrisEnv::Action cands[16];
	double scores[16]{};
	const int nc = env.fill_heuristic_actions_buf(cands, scores, 15);
	int match = -1;
	for (int i = 0; i < nc; ++i) {
		if (same_act(cands[i], act)) { match = i; break; }
	}
	int total_k = nc;
	if (match < 0 && total_k < 16) {
		match = total_k;
		cands[total_k] = act;
		scores[total_k] = env.eval_action_heuristic_1ply(act);
		++total_k;
	}
	if (total_k < 2 || match < 0) return false;

	double best_other = -1e30;
	for (int i = 0; i < total_k; ++i) {
		if (i != match && scores[i] > best_other) best_other = scores[i];
	}
	double raw[16]{};
	double sum_r = 0.0;
	for (int i = 0; i < total_k; ++i) {
		if (i == match) {
			raw[i] = std::clamp((std::max)(0.0, best_other - scores[match]) + 1.5, 1.5, 11.0);
		}
		else {
			raw[i] = -std::clamp((std::max)(0.0, scores[i] - (scores[match] - 1.5)) * 0.65 + 0.5, 0.5, 9.0);
		}
		sum_r += raw[i];
	}
	const double mean_r = sum_r / static_cast<double>(total_k);
	const float other_pol = 0.10f / static_cast<float>(total_k - 1);
	rec.cands.clear();
	rec.cands.reserve(static_cast<std::size_t>(total_k));
	rec.chosen = static_cast<std::size_t>(match);
	for (int i = 0; i < total_k; ++i) {
		auto copy = env;
		copy.reset_search_path();
		copy.enable_virtual_garbage();
		copy.step(cands[i]);
		const float mv = static_cast<float>(std::clamp((raw[i] - mean_r) / 10.0, -0.75, 0.75));
		rec.cands.push_back(copy.make_snap(mv, (i == match) ? 0.90f : other_pol));
	}
	return true;
}

// 对手 zzz_toj_v08.dll 一步执行 + 可选纯启发零中心 Margin 示范采样（严禁篡改或读内存）
int zzz_arena_step(ZzzDllClient& client, pw::TetrisEnv& env, BagStream& bag, std::size_t& qpos,
	int level, int player, bool can180, std::vector<AdvStepRec>* imitate_traj, std::atomic<std::uint64_t>& zzz_err) {
	const auto n6 = bag.slice6(qpos);
	env.sync_preview(n6);
	const std::string path = client.think(env.board_map(), env.current_piece(), env.hold_piece(),
		env.can_hold_now(), n6, env.b2b_count(), env.combo_count(), env.pending_garbage(), level, player, can180);
	auto [act, ok] = execute_misa_path(env.board_map(), env.current_piece(), env.hold_piece(),
		env.can_hold_now(), n6[0], kDefaultDySpawn, path);
	if (!ok) {
		zzz_err.fetch_add(1, std::memory_order_relaxed);
		pw::TetrisEnv::Action fb[16];
		if (env.fill_heuristic_actions_buf(fb, nullptr, 16) > 0) act = fb[0];
	}

	AdvStepRec rec{};
	const bool recorded = (imitate_traj && ok) ? zzz_teacher_record(env, act, rec) : false;

	const auto pre_sent = env.total_sent(), pre_can = env.total_canceled(), pre_b2b = env.b2b_hits(),
		pre_t1 = env.t1(), pre_t2 = env.t2(), pre_t3 = env.t3(), pre_t4 = env.tetrises(),
		pre_pc = env.pc_count(), pre_wt = env.waste_t(), pre_wi = env.waste_i(),
		pre_cts = env.compound_tslots(), pre_atk = env.total_attack(), pre_lines = env.lines();
	const bool pre_b2b_on = env.b2b_active();
	const int pre_holes = env.holes();
	const bool was_empty_hold = (env.hold_piece() == Piece::None);

	const int sent = env.step_and_get_sent(act, false);
	qpos += (act.use_hold && was_empty_hold) ? 2u : 1u;

	if (imitate_traj && recorded) {
		rec.did_clear = (env.lines() > pre_lines);
		rec.post_sent = sent;
		rec.post_holes = env.holes();
		rec.post_mh = env.max_height();
		rec.post_clear_dist = env.clear_dist();
		rec.step_atk = static_cast<int>(env.total_attack() - pre_atk);
		rec.step_lines = static_cast<int>(env.lines() - pre_lines);
		rec.step_rise = env.last_rise();
		rec.post_self_holes = env.self_holes();
		const float d_sent = static_cast<float>(env.total_sent() - pre_sent);
		const float d_can = static_cast<float>(env.total_canceled() - pre_can);
		const float d_rise = static_cast<float>(env.last_rise());
		const int d_holes = env.holes() - pre_holes;
		const float step_atk = d_sent + d_can;
		const float burst_extra = (step_atk >= 4.0f ? 0.35f * (step_atk - 3.0f) : 0.0f)
			+ (env.combo_count() >= 3 ? 0.25f * static_cast<float>((std::min)(env.combo_count(), 10) - 2) : 0.0f);
		rec.combat_net = d_sent + 1.05f * d_can + burst_extra - 0.85f * d_rise
			- (d_holes > 0 ? 0.35f * static_cast<float>(d_holes) : 0.0f)
			+ (d_holes < 0 ? 0.25f * static_cast<float>(-d_holes) : 0.0f)
			- 0.14f * static_cast<float>((std::max)(0, env.max_height() - 10));
		rec.reward = compute_adv_step_reward(env, pre_sent, pre_can, pre_b2b,
			pre_t1, pre_t2, pre_t3, pre_t4, pre_pc, pre_wt, pre_wi, pre_cts, pre_atk, pre_b2b_on, pre_holes);
		imitate_traj->push_back(std::move(rec));
	}
	return sent;
}

// 模式 1：纯 PW-HBTS 对抗 zzz_toj_v08.dll 并行训练数据采样（--mode zzz-gen，含 DAgger + ZZZ 宗师镜像）
int run_zzz_gen(const Options& o, const NNUEEngine* nn) {
	NNUEEngine writer;
	if (!writer.open_writer(o.gen_data)) {
		utils::console("zzz-gen open failed: {}\n", o.gen_data);
		return 1;
	}
	const auto t0 = std::chrono::steady_clock::now();
	std::atomic<std::uint32_t> gid{ 0 }, zzz_groups{ 0 }, dagger_groups{ 0 }, mirror_groups{ 0 };
	std::atomic<int> next_game{ 0 }, wins{ 0 }, losses{ 0 }, draws{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 }, zzz_err{ 0 }, sum_pcs{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, o.games));

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(static_cast<std::size_t>(nw));
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			ZzzDllClient zzz(o.zzz_worker, o.zzz_dll);
			TreeContext tree;
			for (;;) {
				const int g = next_game.fetch_add(1, std::memory_order_relaxed);
				if (g >= o.games) break;
				tree.reset();
				const unsigned game_seed = o.seed + static_cast<unsigned>(g) * 7919u;
				BagStream b_self(game_seed), b_opp(game_seed + 131u);
				std::size_t q_self = 1, q_opp = 1;
				const auto init_s = b_self.slice6(1), init_o = b_opp.slice6(1);
				TetrisMap m_self(10, 40), m_opp(10, 40);

				// 50% 宗师镜像局（ZZZ L8 vs ZZZ L8）：高质量干净对局双边零中心残差示范
				if (o.imitate_zzz && (g & 1) == 1) {
					pw::TetrisEnv p1(m_self, b_self.seq[0], Piece::None, true,
						std::vector<Piece>(init_s.begin(), init_s.end()), 0, 0, 0, kDefaultDySpawn,
						static_cast<std::uint64_t>(game_seed) + 17ULL, nullptr, false, false, o.can180);
					pw::TetrisEnv p2(m_opp, b_opp.seq[0], Piece::None, true,
						std::vector<Piece>(init_o.begin(), init_o.end()), 0, 0, 0, kDefaultDySpawn,
						static_cast<std::uint64_t>(game_seed) + 29ULL, nullptr, false, false, o.can180);
					std::vector<AdvStepRec> tr1, tr2;
					tr1.reserve(static_cast<std::size_t>(o.pieces));
					tr2.reserve(static_cast<std::size_t>(o.pieces));
					for (int turn = 0; turn < o.pieces && !p1.is_terminal() && !p2.is_terminal(); ++turn) {
						const int s1 = zzz_arena_step(zzz, p1, b_self, q_self, o.zzz_level, 0, o.can180, &tr1, zzz_err);
						if (s1 > 0 && !p2.is_terminal()) p2.receive_garbage(s1);
						if (p1.is_terminal() || p2.is_terminal()) break;
						const int s2 = zzz_arena_step(zzz, p2, b_opp, q_opp, o.zzz_level, 1, o.can180, &tr2, zzz_err);
						if (s2 > 0 && !p1.is_terminal()) p1.receive_garbage(s2);
					}
					const bool d1 = p1.is_terminal(), d2 = p2.is_terminal();
					const bool p1_won = (!d1 && d2) || (!d1 && !d2 && p1.total_sent() >= p2.total_sent());
					const bool p2_won = (!d2 && d1) || (!d1 && !d2 && p2.total_sent() > p1.total_sent());
					const auto before = gid.load(std::memory_order_relaxed);
					if (!tr1.empty()) {
						const float term1 = compute_adv_terminal(d1, d2, p1.pieces(), p1.net(), p2.net());
						flush_adv_episode(writer, gid, tr1, term1, 0.0f, 6.5f, 0, nullptr, d1, false, p1_won);
					}
					if (!tr2.empty()) {
						const float term2 = compute_adv_terminal(d2, d1, p2.pieces(), p2.net(), p1.net());
						flush_adv_episode(writer, gid, tr2, term2, 0.0f, 6.5f, 0, nullptr, d2, false, p2_won);
					}
					const auto added = gid.load(std::memory_order_relaxed) - before;
					zzz_groups.fetch_add(added, std::memory_order_relaxed);
					mirror_groups.fetch_add(added, std::memory_order_relaxed);
					continue;
				}

				pw::TetrisEnv env_self(m_self, b_self.seq[0], Piece::None, true,
					std::vector<Piece>(init_s.begin(), init_s.end()), 0, 0, 0, kDefaultDySpawn,
					static_cast<std::uint64_t>(game_seed) + 17ULL, nn, false, o.leaf_only_nnue, o.can180);
				const GenomeConfig self_g = load_genome(o.genome_path, o.weights_spec);
				env_self.set_weights(self_g.w);
				env_self.set_search_params(self_g.sp);
				pw::TetrisEnv env_opp(m_opp, b_opp.seq[0], Piece::None, true,
					std::vector<Piece>(init_o.begin(), init_o.end()), 0, 0, 0, kDefaultDySpawn,
					static_cast<std::uint64_t>(game_seed) + 29ULL, nullptr, false, false, o.can180);

				std::vector<AdvStepRec> tr_self, tr_opp, tr_dagger;
				tr_self.reserve(static_cast<std::size_t>(o.pieces));
				if (o.imitate_zzz) {
					tr_opp.reserve(static_cast<std::size_t>(o.pieces));
					if (o.dagger_zzz) tr_dagger.reserve(static_cast<std::size_t>(o.pieces));
				}
				const bool self_first = (((g >> 1) & 1) == 0);

				auto do_self_turn = [&](std::uint64_t sseed, int player_slot) -> int {
					// DAgger：在我方真实局面（含中盘/垃圾/险局分布）直接向 ZZZ 询问专家走法，根治分布偏移！
					if (o.imitate_zzz && o.dagger_zzz && (env_self.pieces() < 160 || (env_self.pieces() & 1u) == 0u)) {
						const auto n6 = b_self.slice6(q_self);
						env_self.sync_preview(n6);
						const std::string dpath = zzz.think(env_self.board_map(), env_self.current_piece(), env_self.hold_piece(),
							env_self.can_hold_now(), n6, env_self.b2b_count(), env_self.combo_count(),
							env_self.pending_garbage(), o.zzz_level, player_slot, o.can180);
						auto [dact, dok] = execute_misa_path(env_self.board_map(), env_self.current_piece(), env_self.hold_piece(),
							env_self.can_hold_now(), n6[0], kDefaultDySpawn, dpath);
						if (dok) {
							AdvStepRec drec{};
							if (zzz_teacher_record(env_self, dact, drec)) {
								drec.step_idx = tr_self.size();
								tr_dagger.push_back(std::move(drec));
							}
						}
						else {
							zzz_err.fetch_add(1, std::memory_order_relaxed);
						}
					}
					return hbts_arena_step(tree, env_self, b_self, q_self,
						static_cast<std::size_t>(o.a_budget), o.eval_ms, sseed, true, &tr_self, total_sims, nullptr, false, nullptr, &self_g.sched);
				};

				for (int turn = 0; turn < o.pieces && !env_self.is_terminal() && !env_opp.is_terminal(); ++turn) {
					const std::uint64_t sseed = static_cast<std::uint64_t>(game_seed) * 10007ULL + static_cast<std::uint64_t>(turn) * 3ULL;
					if (self_first) {
						const int s1 = do_self_turn(sseed, 0);
						if (s1 > 0 && !env_opp.is_terminal()) env_opp.receive_garbage(s1);
						if (env_self.is_terminal() || env_opp.is_terminal()) break;
						const int s2 = zzz_arena_step(zzz, env_opp, b_opp, q_opp,
							o.zzz_level, 1, o.can180, o.imitate_zzz ? &tr_opp : nullptr, zzz_err);
						if (s2 > 0 && !env_self.is_terminal()) env_self.receive_garbage(s2);
					}
					else {
						const int s2 = zzz_arena_step(zzz, env_opp, b_opp, q_opp,
							o.zzz_level, 0, o.can180, o.imitate_zzz ? &tr_opp : nullptr, zzz_err);
						if (s2 > 0 && !env_self.is_terminal()) env_self.receive_garbage(s2);
						if (env_self.is_terminal() || env_opp.is_terminal()) break;
						const int s1 = do_self_turn(sseed, 1);
						if (s1 > 0 && !env_opp.is_terminal()) env_opp.receive_garbage(s1);
					}
				}
				const bool s_dead = env_self.is_terminal(), o_dead = env_opp.is_terminal();
				if (!s_dead && o_dead) wins.fetch_add(1, std::memory_order_relaxed);
				else if (s_dead && !o_dead) losses.fetch_add(1, std::memory_order_relaxed);
				else draws.fetch_add(1, std::memory_order_relaxed);
				sum_pcs.fetch_add(env_self.pieces(), std::memory_order_relaxed);

				const float term_s = compute_adv_terminal(s_dead, o_dead, env_self.pieces(), env_self.net(), env_opp.net());
				std::vector<float> self_V(tr_self.size(), 0.0f);
				{
					const int TS = static_cast<int>(tr_self.size());
					std::vector<int> s_gap(static_cast<std::size_t>(TS), 0);
					int next_clr_t = -1;
					for (int ti = TS - 1; ti >= 0; --ti) {
						s_gap[static_cast<std::size_t>(ti)] = (next_clr_t > ti)
							? (next_clr_t - ti)
							: (s_dead ? (std::min)(8, (TS - 1 - ti) + 3) : 0);
						if (tr_self[static_cast<std::size_t>(ti)].did_clear) next_clr_t = ti;
					}
					const float win_end_s = (!s_dead && o_dead) ? 1.0f : (s_dead ? -1.0f : std::clamp(term_s / 18.0f, -0.55f, 0.55f));
					float g_obs = 0.0f;
					for (int ti = TS - 1; ti >= 0; --ti) {
						const auto& srec = tr_self[static_cast<std::size_t>(ti)];
						const float v_obs = std::tanh(g_obs / 3.2f);
						const float v_death = s_dead
							? (-1.05f * std::exp(-static_cast<float>(TS - 1 - ti) / 9.0f)) : 0.0f;
						const float mh_pen = -0.045f * static_cast<float>((std::max)(0, srec.post_mh - 8));
						self_V[static_cast<std::size_t>(ti)] = std::clamp(0.75f * v_obs + v_death + mh_pen + 0.30f * win_end_s, -1.15f, 1.15f);
						const float atk_f = static_cast<float>(srec.step_atk);
						const float lin_f = static_cast<float>(srec.step_lines);
						const float burst_b = (atk_f >= 4.0f) ? (0.25f * (atk_f - 3.0f)) : 0.0f;
						const float r_obs = (atk_f - 0.55f * lin_f) + burst_b
							- 0.25f * static_cast<float>(srec.step_rise)
							- 0.07f * static_cast<float>((std::max)(0, srec.post_mh - 11))
							- 0.14f * static_cast<float>((std::max)(0, srec.post_self_holes - 1));
						g_obs = (r_obs - 0.30f) + 0.88f * g_obs;
					}
				}
				const bool self_won = !s_dead && (o_dead || env_self.total_sent() > env_opp.total_sent());
				const bool opp_won = !o_dead && (s_dead || env_opp.total_sent() >= env_self.total_sent());
				if (o.imitate_zzz) {
					// 1) 100% DAgger 专家标签（政策+候选健康锚定价值，覆盖我方真实踩坑局面）
					if (!tr_dagger.empty()) {
						const auto before = gid.load(std::memory_order_relaxed);
						flush_adv_episode(writer, gid, tr_dagger, term_s, 0.0f, 6.5f, 0, &self_V, s_dead, false, true);
						const auto added = gid.load(std::memory_order_relaxed) - before;
						zzz_groups.fetch_add(added, std::memory_order_relaxed);
						dagger_groups.fetch_add(added, std::memory_order_relaxed);
					}
					// 2) ZZZ 真实轨迹：胜方学价值+策略，败方仅学 -1 价值（严禁模仿败招！）
					if (!tr_opp.empty()) {
						const auto before = gid.load(std::memory_order_relaxed);
						const float term_o = compute_adv_terminal(o_dead, s_dead, env_opp.pieces(), env_opp.net(), env_self.net());
						flush_adv_episode(writer, gid, tr_opp, term_o, 0.0f, 6.5f, 0, nullptr, o_dead, false, opp_won);
						zzz_groups.fetch_add(gid.load(std::memory_order_relaxed) - before, std::memory_order_relaxed);
					}
					// 3) 己方真实对局：全量保留用于 Win/Loss 价值平衡训练，但仅己方胜局强化策略！
					if (!tr_self.empty()) {
						flush_adv_episode(writer, gid, tr_self, term_s, 0.55f, 6.5f, 0, nullptr, s_dead, false, self_won);
					}
				}
				else {
					flush_adv_episode(writer, gid, tr_self, term_s, 0.55f, 6.5f, 0, nullptr, s_dead, false, self_won);
				}
			}
		}));
	}
	for (auto& f : futs) f.get();

	const auto total = writer.close_writer();
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	const double ng = static_cast<double>((std::max)(1, o.games));
	utils::console("ZZZ_GEN_SUMMARY games={} wins={} losses={} draws={} wr={:.3f} surv_pcs={:.1f} samples={} groups={} zzz_groups={} dagger_groups={} mirror_groups={} zzz_err={} sims={} time={:.2f}s path={}\n",
		o.games, wins.load(), losses.load(), draws.load(),
		double(wins.load()) / ng, double(sum_pcs.load()) / ng,
		total, gid.load(), zzz_groups.load(), dagger_groups.load(), mirror_groups.load(), zzz_err.load(), total_sims.load(), sec, o.gen_data);
	return 0;
}

// 模式 2：纯 PW-HBTS vs zzz_toj_v08.dll 对称种子并行 1v1 量化评测（--mode zzz-eval）
int run_zzz_eval(const Options& o, const NNUEEngine* nn) {
	struct MatchRes {
		std::size_t pcs = 0, opp_pcs = 0, atk = 0, sent = 0, opp_atk = 0;
		std::size_t s1 = 0, s2 = 0, s3 = 0, t4 = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0, wt = 0, wi = 0, ctslot = 0, pc = 0, combo = 0, burst = 0;
		std::size_t opp_s1 = 0, opp_s2 = 0, opp_s3 = 0, opp_t4 = 0, opp_t0 = 0, opp_t1 = 0, opp_t2 = 0, opp_t3 = 0, opp_wt = 0, opp_wi = 0, opp_pc = 0;
		std::size_t opp_combo = 0, opp_burst = 0, spike5 = 0, opp_spike5 = 0;
		double app = 0, opp_app = 0, apl = 0, opp_apl = 0, apbc = 0, b2b = 0, opp_b2b = 0, cancel = 0, opp_cancel = 0, holes = 0, self_holes = 0, opp_holes = 0, sd_rate = 0;
		double clear_dist = 0, opp_clear_dist = 0, clear_gap = 0, opp_clear_gap = 0;
		int mh = 0;
		int outcome = 0; // +1 win, -1 loss, 0 draw
	};
	const int n_games = (o.eval_games > 0) ? o.eval_games : (std::max)(2, o.games);
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<MatchRes> res(static_cast<std::size_t>(n_games));
	std::atomic<int> next_g{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 }, zzz_err{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, n_games));

	std::ofstream live;
	if (!o.live_out.empty()) live.open(o.live_out, std::ios::out | std::ios::trunc);
	std::mutex live_mtx;

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(static_cast<std::size_t>(nw));
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			ZzzDllClient zzz(o.zzz_worker, o.zzz_dll);
			const std::string opp_name = zzz.query_name(o.zzz_level);
			TreeContext tree;
			for (;;) {
				const int g = next_g.fetch_add(1, std::memory_order_relaxed);
				if (g >= n_games) break;
				tree.reset();
				// 对称配对种子：每组 pair = g/2 互换先手，严格消除先手偏差与随机队列噪声
				const unsigned pair_seed = o.seed + static_cast<unsigned>(g / 2) * 1009u;
				const bool self_first = ((g & 1) == 0);
				BagStream b_self(self_first ? pair_seed : (pair_seed + 503u));
				BagStream b_opp(self_first ? (pair_seed + 503u) : pair_seed);
				std::size_t q_self = 1, q_opp = 1;
				const auto init_s = b_self.slice6(1), init_o = b_opp.slice6(1);
				TetrisMap m_self(10, 40), m_opp(10, 40);
				pw::TetrisEnv env_self(m_self, b_self.seq[0], Piece::None, true,
					std::vector<Piece>(init_s.begin(), init_s.end()), 0, 0, 0, kDefaultDySpawn,
					static_cast<std::uint64_t>(pair_seed) + static_cast<std::uint64_t>(g), nn, false, o.leaf_only_nnue, o.can180);
				const GenomeConfig self_g = load_genome(o.genome_path, o.weights_spec);
				env_self.set_weights(self_g.w);
				env_self.set_search_params(self_g.sp);
				pw::TetrisEnv env_opp(m_opp, b_opp.seq[0], Piece::None, true,
					std::vector<Piece>(init_o.begin(), init_o.end()), 0, 0, 0, kDefaultDySpawn,
					static_cast<std::uint64_t>(pair_seed) + 77ULL + static_cast<std::uint64_t>(g), nullptr, false, false, o.can180);

				const std::size_t bgt = (o.eval_ms > 0) ? std::size_t{ 60000 } : static_cast<std::size_t>(o.eval_budget);
				double sum_step_holes = 0.0, sum_step_self_holes = 0.0, sum_step_opp_holes = 0.0, sum_step_cd = 0.0, sum_step_opp_cd = 0.0;
				std::vector<std::uint8_t> self_clrs, opp_clrs;
				std::vector<int> self_atks, opp_atks;
				self_clrs.reserve(static_cast<std::size_t>(o.pieces));
				opp_clrs.reserve(static_cast<std::size_t>(o.pieces));
				self_atks.reserve(static_cast<std::size_t>(o.pieces));
				opp_atks.reserve(static_cast<std::size_t>(o.pieces));
				int step_cnt = 0, opp_step_cnt = 0, sd_moves = 0;
				LiveColorBoard lcb{};
				for (int turn = 0; turn < o.pieces && !env_self.is_terminal() && !env_opp.is_terminal(); ++turn) {
					const std::uint64_t sseed = static_cast<std::uint64_t>(pair_seed) * 9973ULL + static_cast<std::uint64_t>(g) * 131ULL + static_cast<std::uint64_t>(turn);
					std::size_t inh = 0;
					if (self_first) {
						TetrisMap pre_m;
						pw::TetrisEnv::Action act{};
						if (g == 0 && live) pre_m = env_self.board_map();
						const auto pre_sl = env_self.lines();
						const auto pre_sa = env_self.total_attack();
						const int s1 = hbts_arena_step(tree, env_self, b_self, q_self, bgt, o.eval_ms, sseed, false, nullptr, total_sims, &inh, false, &act, &self_g.sched);
						self_clrs.push_back(env_self.lines() > pre_sl ? 1U : 0U);
						self_atks.push_back(static_cast<int>(env_self.total_attack() - pre_sa));
						if (g == 0 && live) lcb.apply_action(act, pre_m, env_self.board_map(), env_self.last_rise());
						if (act.land.step > 0 && !(act.land.type == Piece::T && act.land.lastRotate && act.land.spin)) ++sd_moves;
						sum_step_holes += static_cast<double>(env_self.holes());
						sum_step_self_holes += static_cast<double>(env_self.self_holes());
						sum_step_cd += static_cast<double>(env_self.clear_dist());
						++step_cnt;
						if (s1 > 0 && !env_opp.is_terminal()) env_opp.receive_garbage(s1);
						if (g == 0) emit_live_1v1(live, live_mtx, g, env_self, env_opp, inh, opp_name, &lcb);
						if (env_self.is_terminal() || env_opp.is_terminal()) break;
						const auto pre_ol = env_opp.lines();
						const auto pre_oa = env_opp.total_attack();
						const int s2 = zzz_arena_step(zzz, env_opp, b_opp, q_opp, o.zzz_level, 1, o.can180, nullptr, zzz_err);
						opp_clrs.push_back(env_opp.lines() > pre_ol ? 1U : 0U);
						opp_atks.push_back(static_cast<int>(env_opp.total_attack() - pre_oa));
						sum_step_opp_holes += static_cast<double>(env_opp.holes());
						sum_step_opp_cd += static_cast<double>(env_opp.clear_dist());
						++opp_step_cnt;
						if (s2 > 0 && !env_self.is_terminal()) env_self.receive_garbage(s2);
					}
					else {
						const auto pre_ol = env_opp.lines();
						const auto pre_oa = env_opp.total_attack();
						const int s2 = zzz_arena_step(zzz, env_opp, b_opp, q_opp, o.zzz_level, 0, o.can180, nullptr, zzz_err);
						opp_clrs.push_back(env_opp.lines() > pre_ol ? 1U : 0U);
						opp_atks.push_back(static_cast<int>(env_opp.total_attack() - pre_oa));
						sum_step_opp_holes += static_cast<double>(env_opp.holes());
						sum_step_opp_cd += static_cast<double>(env_opp.clear_dist());
						++opp_step_cnt;
						if (s2 > 0 && !env_self.is_terminal()) env_self.receive_garbage(s2);
						if (env_self.is_terminal() || env_opp.is_terminal()) break;
						TetrisMap pre_m;
						pw::TetrisEnv::Action act{};
						if (g == 0 && live) pre_m = env_self.board_map();
						const auto pre_sl = env_self.lines();
						const auto pre_sa = env_self.total_attack();
						const int s1 = hbts_arena_step(tree, env_self, b_self, q_self, bgt, o.eval_ms, sseed, false, nullptr, total_sims, &inh, false, &act, &self_g.sched);
						self_clrs.push_back(env_self.lines() > pre_sl ? 1U : 0U);
						self_atks.push_back(static_cast<int>(env_self.total_attack() - pre_sa));
						if (g == 0 && live) lcb.apply_action(act, pre_m, env_self.board_map(), env_self.last_rise());
						if (act.land.step > 0 && !(act.land.type == Piece::T && act.land.lastRotate && act.land.spin)) ++sd_moves;
						sum_step_holes += static_cast<double>(env_self.holes());
						sum_step_self_holes += static_cast<double>(env_self.self_holes());
						sum_step_cd += static_cast<double>(env_self.clear_dist());
						++step_cnt;
						if (s1 > 0 && !env_opp.is_terminal()) env_opp.receive_garbage(s1);
						if (g == 0) emit_live_1v1(live, live_mtx, g, env_self, env_opp, inh, opp_name, &lcb);
					}
				}
				auto max_window5 = [](const std::vector<int>& v) noexcept -> std::size_t {
					int best = 0, cur = 0;
					for (std::size_t i = 0; i < v.size(); ++i) {
						cur += v[i];
						if (i >= 5) cur -= v[i - 5];
						if (cur > best) best = cur;
					}
					return static_cast<std::size_t>(best);
				};
				auto avg_realized_gap = [](const std::vector<std::uint8_t>& clrs) noexcept -> double {
					int next_clr = -1;
					double sum = 0.0;
					int cnt = 0;
					for (int i = static_cast<int>(clrs.size()) - 1; i >= 0; --i) {
						if (next_clr > i) { sum += double(next_clr - i); ++cnt; }
						if (clrs[static_cast<std::size_t>(i)]) next_clr = i;
					}
					return (cnt > 0) ? (sum / double(cnt)) : 0.0;
				};
				MatchRes mr{};
				mr.pcs = env_self.pieces(); mr.opp_pcs = env_opp.pieces();
				mr.atk = env_self.total_attack(); mr.sent = env_self.total_sent(); mr.opp_atk = env_opp.total_attack();
				mr.app = env_self.app(); mr.opp_app = env_opp.app();
				mr.apl = env_self.apl(); mr.opp_apl = env_opp.apl();
				mr.apbc = env_self.apbc(); mr.b2b = env_self.b2b_pct(); mr.opp_b2b = env_opp.b2b_pct(); mr.cancel = env_self.cancel_rate(); mr.opp_cancel = env_opp.cancel_rate();
				mr.s1 = env_self.single(); mr.s2 = env_self.double_clear(); mr.s3 = env_self.triple(); mr.t4 = env_self.tetrises();
				mr.t0 = env_self.t0(); mr.t1 = env_self.t1(); mr.t2 = env_self.t2(); mr.t3 = env_self.t3();
				mr.wt = env_self.waste_t(); mr.wi = env_self.waste_i(); mr.ctslot = env_self.compound_tslots();
				mr.pc = env_self.pc_count(); mr.combo = env_self.max_combo(); mr.burst = env_self.max_attack();
				mr.opp_s1 = env_opp.single(); mr.opp_s2 = env_opp.double_clear(); mr.opp_s3 = env_opp.triple(); mr.opp_t4 = env_opp.tetrises();
				mr.opp_t0 = env_opp.t0(); mr.opp_t1 = env_opp.t1(); mr.opp_t2 = env_opp.t2(); mr.opp_t3 = env_opp.t3();
				mr.opp_wt = env_opp.waste_t(); mr.opp_wi = env_opp.waste_i(); mr.opp_pc = env_opp.pc_count();
				mr.opp_combo = env_opp.max_combo(); mr.opp_burst = env_opp.max_attack();
				mr.spike5 = max_window5(self_atks); mr.opp_spike5 = max_window5(opp_atks);
				mr.holes = (step_cnt > 0) ? (sum_step_holes / static_cast<double>(step_cnt)) : static_cast<double>(env_self.holes());
				mr.self_holes = (step_cnt > 0) ? (sum_step_self_holes / static_cast<double>(step_cnt)) : static_cast<double>(env_self.self_holes());
				mr.opp_holes = (opp_step_cnt > 0) ? (sum_step_opp_holes / static_cast<double>(opp_step_cnt)) : static_cast<double>(env_opp.holes());
				mr.sd_rate = (step_cnt > 0) ? (static_cast<double>(sd_moves) / static_cast<double>(step_cnt)) : 0.0;
				mr.clear_dist = (step_cnt > 0) ? (sum_step_cd / static_cast<double>(step_cnt)) : static_cast<double>(env_self.clear_dist());
				mr.opp_clear_dist = (opp_step_cnt > 0) ? (sum_step_opp_cd / static_cast<double>(opp_step_cnt)) : static_cast<double>(env_opp.clear_dist());
				mr.clear_gap = avg_realized_gap(self_clrs);
				mr.opp_clear_gap = avg_realized_gap(opp_clrs);
				mr.mh = env_self.max_height();
				if (!env_self.is_terminal() && env_opp.is_terminal()) mr.outcome = 1;
				else if (env_self.is_terminal() && !env_opp.is_terminal()) mr.outcome = -1;
				else mr.outcome = (env_self.total_sent() > env_opp.total_sent()) ? 1 : (env_self.total_sent() < env_opp.total_sent() ? -1 : 0);
				res[static_cast<std::size_t>(g)] = mr;
			}
		}));
	}
	for (auto& f : futs) f.get();

	int wins = 0, losses = 0, draws = 0;
	std::vector<std::size_t> pcs_list;
	pcs_list.reserve(static_cast<std::size_t>(n_games));
	double sum_pcs = 0, sum_app = 0, sum_oapp = 0, sum_apl = 0, sum_oapl = 0, sum_apbc = 0, sum_b2b = 0;
	double sum_t2_100 = 0, sum_t3_100 = 0, sum_t4 = 0, sum_can = 0, sum_holes = 0, sum_self_holes = 0, sum_opp_holes = 0, sum_sd_rate = 0, sum_mh = 0;
	double sum_cd = 0, sum_ocd = 0, sum_cgap = 0, sum_ogap = 0;
	double sum_s1 = 0, sum_s2 = 0, sum_s3 = 0, sum_t0 = 0, sum_t1 = 0, sum_t2r = 0, sum_t3r = 0, sum_wt = 0, sum_wi = 0, sum_cts = 0, sum_pc = 0, sum_cmb = 0, sum_burst = 0;
	double sum_ocmb = 0, sum_oburst = 0, sum_spk5 = 0, sum_ospk5 = 0;
	double sum_ob2b = 0, sum_ocan = 0, sum_os1 = 0, sum_os2 = 0, sum_os3 = 0, sum_ot4 = 0, sum_ot0 = 0, sum_ot1 = 0, sum_ot2 = 0, sum_ot3 = 0, sum_owt = 0, sum_owi = 0, sum_opc = 0, sum_ot2_100 = 0, sum_ot3_100 = 0;
	for (int g = 0; g < n_games; ++g) {
		const auto& r = res[static_cast<std::size_t>(g)];
		if (r.outcome > 0) ++wins;
		else if (r.outcome < 0) ++losses;
		else ++draws;
		const std::size_t eff_pcs = (r.outcome > 0) ? (std::max)(r.pcs, std::size_t{ 240 }) : r.pcs;
		pcs_list.push_back(eff_pcs);
		sum_pcs += double(eff_pcs); sum_app += r.app; sum_oapp += r.opp_app;
		sum_apl += r.apl; sum_oapl += r.opp_apl; sum_apbc += r.apbc; sum_b2b += r.b2b;
		sum_t2_100 += r.pcs ? 100.0 * double(r.t2) / double(r.pcs) : 0.0;
		sum_t3_100 += r.pcs ? 100.0 * double(r.t3) / double(r.pcs) : 0.0;
		sum_t4 += double(r.t4); sum_can += r.cancel; sum_holes += double(r.holes);
		sum_self_holes += r.self_holes; sum_opp_holes += r.opp_holes; sum_sd_rate += r.sd_rate; sum_mh += double(r.mh);
		sum_cd += r.clear_dist; sum_ocd += r.opp_clear_dist; sum_cgap += r.clear_gap; sum_ogap += r.opp_clear_gap;
		sum_s1 += double(r.s1); sum_s2 += double(r.s2); sum_s3 += double(r.s3);
		sum_t0 += double(r.t0); sum_t1 += double(r.t1); sum_t2r += double(r.t2); sum_t3r += double(r.t3);
		sum_wt += double(r.wt); sum_wi += double(r.wi); sum_cts += double(r.ctslot);
		sum_pc += double(r.pc); sum_cmb += double(r.combo); sum_burst += double(r.burst);
		sum_ocmb += double(r.opp_combo); sum_oburst += double(r.opp_burst); sum_spk5 += double(r.spike5); sum_ospk5 += double(r.opp_spike5);
		sum_ob2b += r.opp_b2b; sum_ocan += r.opp_cancel;
		sum_os1 += double(r.opp_s1); sum_os2 += double(r.opp_s2); sum_os3 += double(r.opp_s3); sum_ot4 += double(r.opp_t4);
		sum_ot0 += double(r.opp_t0); sum_ot1 += double(r.opp_t1); sum_ot2 += double(r.opp_t2); sum_ot3 += double(r.opp_t3);
		sum_owt += double(r.opp_wt); sum_owi += double(r.opp_wi); sum_opc += double(r.opp_pc);
		sum_ot2_100 += r.opp_pcs ? 100.0 * double(r.opp_t2) / double(r.opp_pcs) : 0.0;
		sum_ot3_100 += r.opp_pcs ? 100.0 * double(r.opp_t3) / double(r.opp_pcs) : 0.0;
		utils::console("ZZZ_GAME g={} res={} pcs={} app={:.3f}/opp={:.3f} apl={:.2f}/opp={:.2f} b2b={:.1f} t2={} t3={} t4={} s1={} cancel={:.2f} holes={:.2f}(self={:.2f}/opp={:.2f}) cd={:.2f}(opp={:.2f}) gap={:.2f}(opp={:.2f}) sd={:.1f}% cmb={}/{} spk5={}/{}\n",
			g, r.outcome > 0 ? "W" : (r.outcome < 0 ? "L" : "D"), r.pcs, r.app, r.opp_app, r.apl, r.opp_apl,
			r.b2b, r.t2, r.t3, r.t4, r.s1, r.cancel, r.holes, r.self_holes, r.opp_holes, r.clear_dist, r.opp_clear_dist, r.clear_gap, r.opp_clear_gap, r.sd_rate * 100.0,
			r.combo, r.opp_combo, r.spike5, r.opp_spike5);
	}
	std::sort(pcs_list.begin(), pcs_list.end());
	const double p25_pcs = static_cast<double>(pcs_list[pcs_list.size() / 4]);
	const double med_pcs = static_cast<double>(pcs_list[pcs_list.size() / 2]);
	const double n = static_cast<double>((std::max)(1, n_games));
	const double wr = (double(wins) + 0.5 * double(draws)) / n;
	const double wr_clamped = std::clamp(wr, 0.02, 0.98);
	// ZZZ L8 绝对基准标尺锚定为 1500.0 Elo（对齐 Stage 3 PFSP 名人堂联赛规格）
	const double elo_est = 1500.0 + 400.0 * std::log10(wr_clamped / (1.0 - wr_clamped));
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	utils::console("ZZZ_EVAL_SUMMARY games={} wins={} losses={} draws={} wr={:.4f} surv_pcs={:.1f} p25_pcs={:.1f} med_pcs={:.1f} app={:.4f} opp_app={:.4f} apl={:.3f} opp_apl={:.3f} apbc={:.3f} b2b={:.2f} t2_100={:.2f} t3_100={:.2f} t4={:.2f} combo={:.2f} opp_combo={:.2f} pc={:.2f} burst={:.2f} opp_burst={:.2f} spike5={:.2f} opp_spike5={:.2f} cancel={:.3f} holes={:.2f} self_holes={:.2f} opp_holes={:.2f} clear_dist={:.2f} opp_clear_dist={:.2f} clear_gap={:.2f} opp_clear_gap={:.2f} sd_rate={:.3f} mh={:.2f} s1={:.2f} s2={:.2f} s3={:.2f} t0={:.2f} t1={:.2f} t2={:.2f} t3={:.2f} wt={:.2f} wi={:.2f} ctslot={:.2f} elo_est={:.1f} zzz_err={} time={:.2f}s sims/s={:.0f}\n",
		n_games, wins, losses, draws, wr, sum_pcs / n, p25_pcs, med_pcs,
		sum_app / n, sum_oapp / n, sum_apl / n, sum_oapl / n, sum_apbc / n, sum_b2b / n,
		sum_t2_100 / n, sum_t3_100 / n, sum_t4 / n, sum_cmb / n, sum_ocmb / n, sum_pc / n, sum_burst / n, sum_oburst / n, sum_spk5 / n, sum_ospk5 / n,
		sum_can / n, sum_holes / n, sum_self_holes / n, sum_opp_holes / n,
		sum_cd / n, sum_ocd / n, sum_cgap / n, sum_ogap / n, sum_sd_rate / n, sum_mh / n,
		sum_s1 / n, sum_s2 / n, sum_s3 / n, sum_t0 / n, sum_t1 / n, sum_t2r / n, sum_t3r / n,
		sum_wt / n, sum_wi / n, sum_cts / n, elo_est, zzz_err.load(), sec,
		sec > 0 ? double(total_sims.load()) / sec : 0.0);
	utils::console("ZZZ_OPP_SUMMARY opp_app={:.4f} opp_apl={:.3f} opp_b2b={:.2f} opp_cancel={:.3f} opp_t2_100={:.2f} opp_t3_100={:.2f} opp_t4={:.2f} opp_pc={:.2f} opp_s1={:.2f} opp_s2={:.2f} opp_s3={:.2f} opp_t0={:.2f} opp_t1={:.2f} opp_t2={:.2f} opp_t3={:.2f} opp_wt={:.2f} opp_wi={:.2f}\n",
		sum_oapp / n, sum_oapl / n, sum_ob2b / n, sum_ocan / n, sum_ot2_100 / n, sum_ot3_100 / n, sum_ot4 / n, sum_opc / n,
		sum_os1 / n, sum_os2 / n, sum_os3 / n, sum_ot0 / n, sum_ot1 / n, sum_ot2 / n, sum_ot3 / n, sum_owt / n, sum_owi / n);
	return 0;
}

// 模式 3：Stage 3 AlphaZero 纯 PW-HBTS 1v1 自我进化 / 异构名人堂采样（--mode sp-gen [--opp-nnue ...]）
int run_sp_gen(const Options& o, const NNUEEngine* nn, const NNUEEngine* opp_nn) {
	NNUEEngine writer;
	if (!writer.open_writer(o.gen_data)) {
		utils::console("sp-gen open failed: {}\n", o.gen_data);
		return 1;
	}
	const bool hetero = (opp_nn != nullptr);
	const NNUEEngine* p2_nn = hetero ? opp_nn : nn;
	const auto t0 = std::chrono::steady_clock::now();
	std::atomic<std::uint32_t> gid{ 0 };
	std::atomic<int> next_game{ 0 }, wins{ 0 }, losses{ 0 }, draws{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 }, sum_pcs{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, o.games));

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(static_cast<std::size_t>(nw));
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			TreeContext t1, t2;
			for (;;) {
				const int g = next_game.fetch_add(1, std::memory_order_relaxed);
				if (g >= o.games) break;
				t1.reset(); t2.reset();
				const unsigned game_seed = o.seed + static_cast<unsigned>(g) * 7919u;
				const bool p1_first = ((g & 1) == 0);
				BagStream b1(game_seed), b2(game_seed + 131u);
				std::size_t q1 = 1, q2 = 1;
				const auto i1 = b1.slice6(1), i2 = b2.slice6(1);
				TetrisMap m1(10, 40), m2(10, 40);
				pw::TetrisEnv p1(m1, b1.seq[0], Piece::None, true, std::vector<Piece>(i1.begin(), i1.end()),
					0, 0, 0, kDefaultDySpawn, static_cast<std::uint64_t>(game_seed) + 1ULL, nn, false, o.leaf_only_nnue, o.can180);
				pw::TetrisEnv p2(m2, b2.seq[0], Piece::None, true, std::vector<Piece>(i2.begin(), i2.end()),
					0, 0, 0, kDefaultDySpawn, static_cast<std::uint64_t>(game_seed) + 2ULL, p2_nn, false, o.leaf_only_nnue, o.can180);

				std::vector<AdvStepRec> tr1, tr2;
				tr1.reserve(static_cast<std::size_t>(o.pieces));
				tr2.reserve(static_cast<std::size_t>(o.pieces));
				for (int turn = 0; turn < o.pieces && !p1.is_terminal() && !p2.is_terminal(); ++turn) {
					const std::uint64_t ss = static_cast<std::uint64_t>(game_seed) * 10007ULL + static_cast<std::uint64_t>(turn) * 2ULL;
					if (p1_first) {
						const int s1 = hbts_arena_step(t1, p1, b1, q1, static_cast<std::size_t>(o.a_budget), o.eval_ms, ss, true, &tr1, total_sims, nullptr, true);
						if (s1 > 0 && !p2.is_terminal()) p2.receive_garbage(s1);
						if (p1.is_terminal() || p2.is_terminal()) break;
						const int s2 = hbts_arena_step(t2, p2, b2, q2, static_cast<std::size_t>(o.a_budget), o.eval_ms, ss + 1ULL, true, &tr2, total_sims, nullptr, true);
						if (s2 > 0 && !p1.is_terminal()) p1.receive_garbage(s2);
					}
					else {
						const int s2 = hbts_arena_step(t2, p2, b2, q2, static_cast<std::size_t>(o.a_budget), o.eval_ms, ss + 1ULL, true, &tr2, total_sims, nullptr, true);
						if (s2 > 0 && !p1.is_terminal()) p1.receive_garbage(s2);
						if (p1.is_terminal() || p2.is_terminal()) break;
						const int s1 = hbts_arena_step(t1, p1, b1, q1, static_cast<std::size_t>(o.a_budget), o.eval_ms, ss, true, &tr1, total_sims, nullptr, true);
						if (s1 > 0 && !p2.is_terminal()) p2.receive_garbage(s1);
					}
				}
				const bool d1 = p1.is_terminal(), d2 = p2.is_terminal();
				if (!d1 && d2) wins.fetch_add(1, std::memory_order_relaxed);
				else if (d1 && !d2) losses.fetch_add(1, std::memory_order_relaxed);
				else draws.fetch_add(1, std::memory_order_relaxed);
				sum_pcs.fetch_add(p1.pieces() + (hetero ? 0 : p2.pieces()), std::memory_order_relaxed);

				flush_adv_episode(writer, gid, tr1, compute_adv_terminal(d1, d2, p1.pieces(), p1.net(), p2.net(), true), 0.65f, 9.5f, 0, nullptr, d1, true);
				// 同构互搏双方全入池；异构名人堂/踢馆战中，仅在对手获胜时吸收其克制策略！
				if (!hetero || (d1 && !d2)) {
					flush_adv_episode(writer, gid, tr2, compute_adv_terminal(d2, d1, p2.pieces(), p2.net(), p1.net(), true), 0.65f, 9.5f, 0, nullptr, d2, true);
				}
			}
		}));
	}
	for (auto& f : futs) f.get();
	const auto total = writer.close_writer();
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	const double denom = double((std::max)(1, hetero ? o.games : (o.games * 2)));
	utils::console("SP_GEN_SUMMARY games={} hetero={} wins={} losses={} draws={} avg_pcs={:.1f} samples={} groups={} sims={} time={:.2f}s path={}\n",
		o.games, hetero ? 1 : 0, wins.load(), losses.load(), draws.load(),
		double(sum_pcs.load()) / denom, total, gid.load(), total_sims.load(), sec, o.gen_data);
	return 0;
}

// 模式 4：Stage 3 AlphaZero 对称种子 1v1 冠军擂台赛（--mode sp-arena --nnue cand.nnue --opp-nnue champ.nnue）
int run_sp_arena(const Options& o, const NNUEEngine* cand_nn, const NNUEEngine* opp_nn) {
	struct MatchRes { std::size_t pcs = 0; double app = 0, opp_app = 0, apl = 0, opp_apl = 0, b2b = 0, cancel = 0; int holes = 0, outcome = 0; };
	const int n_games = (o.eval_games > 0) ? o.eval_games : (std::max)(2, o.games);
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<MatchRes> res(static_cast<std::size_t>(n_games));
	std::atomic<int> next_g{ 0 };
	std::atomic<std::uint64_t> total_sims{ 0 };
	const int nw = (std::min)(o.threads, (std::max)(1, n_games));

	std::ofstream live;
	if (!o.live_out.empty()) live.open(o.live_out, std::ios::out | std::ios::trunc);
	std::mutex live_mtx;

	async::thread_pool pool(static_cast<std::size_t>(nw));
	std::vector<std::future<void>> futs;
	futs.reserve(static_cast<std::size_t>(nw));
	for (int w = 0; w < nw; ++w) {
		futs.push_back(pool.enqueue([&]() {
			TreeContext t_cand, t_opp;
			for (;;) {
				const int g = next_g.fetch_add(1, std::memory_order_relaxed);
				if (g >= n_games) break;
				t_cand.reset(); t_opp.reset();
				const unsigned pair_seed = o.seed + static_cast<unsigned>(g / 2) * 1009u;
				const bool cand_first = ((g & 1) == 0);
				BagStream b_c(cand_first ? pair_seed : (pair_seed + 503u));
				BagStream b_o(cand_first ? (pair_seed + 503u) : pair_seed);
				std::size_t q_c = 1, q_o = 1;
				const auto ic = b_c.slice6(1), io = b_o.slice6(1);
				TetrisMap mc(10, 40), mo(10, 40);
				pw::TetrisEnv env_c(mc, b_c.seq[0], Piece::None, true, std::vector<Piece>(ic.begin(), ic.end()),
					0, 0, 0, kDefaultDySpawn, static_cast<std::uint64_t>(pair_seed) + static_cast<std::uint64_t>(g), cand_nn, false, o.leaf_only_nnue, o.can180);
				pw::TetrisEnv env_o(mo, b_o.seq[0], Piece::None, true, std::vector<Piece>(io.begin(), io.end()),
					0, 0, 0, kDefaultDySpawn, static_cast<std::uint64_t>(pair_seed) + 77ULL + static_cast<std::uint64_t>(g), opp_nn, false, o.leaf_only_nnue, o.can180);
				const GenomeConfig cand_g = load_genome(o.genome_path, o.weights_spec);
				const GenomeConfig opp_g = load_genome(o.opp_genome_path, o.opp_weights_spec);
				const bool diff_w = (cand_g.has_custom_w || opp_g.has_custom_w);
				env_c.set_weights(cand_g.w);
				env_c.set_search_params(cand_g.sp);
				env_o.set_weights(opp_g.w);
				env_o.set_search_params(opp_g.sp);

				const std::size_t bgt = (o.eval_ms > 0) ? std::size_t{ 60000 } : static_cast<std::size_t>(o.eval_budget);
				LiveColorBoard lcb{};
				for (int turn = 0; turn < o.pieces && !env_c.is_terminal() && !env_o.is_terminal(); ++turn) {
					const std::uint64_t ss = static_cast<std::uint64_t>(pair_seed) * 9973ULL + static_cast<std::uint64_t>(g) * 131ULL + static_cast<std::uint64_t>(turn) * 2ULL;
					std::size_t inh = 0;
					if (cand_first) {
						TetrisMap pre_m;
						pw::TetrisEnv::Action act{};
						if (g == 0 && live) pre_m = env_c.board_map();
						if (diff_w) pw::clear_eval_tt();
						const int s1 = hbts_arena_step(t_cand, env_c, b_c, q_c, bgt, o.eval_ms, ss, false, nullptr, total_sims, &inh, false, (g == 0 && live) ? &act : nullptr, &cand_g.sched);
						if (g == 0 && live) lcb.apply_action(act, pre_m, env_c.board_map(), env_c.last_rise());
						if (s1 > 0 && !env_o.is_terminal()) env_o.receive_garbage(s1);
						if (g == 0) emit_live_1v1(live, live_mtx, g, env_c, env_o, inh, "Champ NNUE", &lcb);
						if (env_c.is_terminal() || env_o.is_terminal()) break;
						if (diff_w) pw::clear_eval_tt();
						const int s2 = hbts_arena_step(t_opp, env_o, b_o, q_o, bgt, o.eval_ms, ss + 1ULL, false, nullptr, total_sims, nullptr, false, nullptr, &opp_g.sched);
						if (s2 > 0 && !env_c.is_terminal()) env_c.receive_garbage(s2);
					}
					else {
						if (diff_w) pw::clear_eval_tt();
						const int s2 = hbts_arena_step(t_opp, env_o, b_o, q_o, bgt, o.eval_ms, ss + 1ULL, false, nullptr, total_sims, nullptr, false, nullptr, &opp_g.sched);
						if (s2 > 0 && !env_c.is_terminal()) env_c.receive_garbage(s2);
						if (env_c.is_terminal() || env_o.is_terminal()) break;
						TetrisMap pre_m;
						pw::TetrisEnv::Action act{};
						if (g == 0 && live) pre_m = env_c.board_map();
						if (diff_w) pw::clear_eval_tt();
						const int s1 = hbts_arena_step(t_cand, env_c, b_c, q_c, bgt, o.eval_ms, ss, false, nullptr, total_sims, &inh, false, (g == 0 && live) ? &act : nullptr, &cand_g.sched);
						if (g == 0 && live) lcb.apply_action(act, pre_m, env_c.board_map(), env_c.last_rise());
						if (s1 > 0 && !env_o.is_terminal()) env_o.receive_garbage(s1);
						if (g == 0) emit_live_1v1(live, live_mtx, g, env_c, env_o, inh, "Champ NNUE", &lcb);
					}
				}
				MatchRes mr{};
				mr.pcs = env_c.pieces(); mr.app = env_c.app(); mr.opp_app = env_o.app();
				mr.apl = env_c.apl(); mr.opp_apl = env_o.apl(); mr.b2b = env_c.b2b_pct();
				mr.cancel = env_c.cancel_rate(); mr.holes = env_c.holes();
				if (!env_c.is_terminal() && env_o.is_terminal()) mr.outcome = 1;
				else if (env_c.is_terminal() && !env_o.is_terminal()) mr.outcome = -1;
				else mr.outcome = (env_c.total_sent() > env_o.total_sent()) ? 1 : (env_c.total_sent() < env_o.total_sent() ? -1 : 0);
				res[static_cast<std::size_t>(g)] = mr;
			}
		}));
	}
	for (auto& f : futs) f.get();

	int wins = 0, losses = 0, draws = 0;
	double sum_pcs = 0, sum_app = 0, sum_oapp = 0, sum_apl = 0, sum_oapl = 0;
	for (int g = 0; g < n_games; ++g) {
		const auto& r = res[static_cast<std::size_t>(g)];
		if (r.outcome > 0) ++wins; else if (r.outcome < 0) ++losses; else ++draws;
		sum_pcs += double(r.pcs); sum_app += r.app; sum_oapp += r.opp_app; sum_apl += r.apl; sum_oapl += r.opp_apl;
	}
	const double n = static_cast<double>((std::max)(1, n_games));
	const double wr = (double(wins) + 0.5 * double(draws)) / n;
	const double wr_c = std::clamp(wr, 0.02, 0.98);
	const double elo_delta = 400.0 * std::log10(wr_c / (1.0 - wr_c));
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	utils::console("ARENA_SUMMARY games={} wins={} losses={} draws={} wr={:.4f} surv_pcs={:.1f} app={:.4f} opp_app={:.4f} apl={:.3f} opp_apl={:.3f} elo_delta={:.1f} time={:.2f}s\n",
		n_games, wins, losses, draws, wr, sum_pcs / n, sum_app / n, sum_oapp / n, sum_apl / n, sum_oapl / n, elo_delta, sec);
	return 0;
}

// 模式 5：单线程 100ms 纯 PW-HBTS 算力与 NNUE 吞吐实测基准（--mode bench100）
int run_bench100(const Options& o, const NNUEEngine* nn) {
	const int moves = (o.pieces > 0 && o.pieces < 200) ? o.pieces : 25;
	const int ms = (o.eval_ms > 0) ? o.eval_ms : 100;
	BagStream bag(o.seed);
	std::size_t qpos = 1;
	const auto init6 = bag.slice6(1);
	TetrisMap map(10, 40);
	pw::TetrisEnv env(map, bag.seq[0], Piece::None, true, std::vector<Piece>(init6.begin(), init6.end()),
		0, 0, 0, kDefaultDySpawn, static_cast<std::uint64_t>(o.seed) + 1ULL, nn, false, o.leaf_only_nnue, o.can180);
	const GenomeConfig self_g = load_genome(o.genome_path, o.weights_spec);
	env.set_weights(self_g.w);
	env.set_search_params(self_g.sp);

	// 1) 微基准：纯 NNUEEngine::eval() 原始单次延迟（ns/eval）
	double raw_eval_ns = 0.0;
	if (nn) {
		NNUEAcc acc{};
		std::uint16_t r20[20]{ 0x3EF, 0x3DF, 0x3DF, 0x3BF, 0x1FF, 0x0FF, 0x07F, 0x03E };
		nn->refresh_board(acc, r20, 8);
		std::uint64_t cols[10]{ 0xFF, 0xFF, 0x7F, 0x3F, 0x1F, 0x0F, 0x3F, 0x7F, 0xFF, 0xFF };
		const std::uint8_t nq[5]{ 1, 2, 3, 4, 5 };
		constexpr int kIters = 200000;
		volatile float sink = 0.0f;
		const auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < kIters; ++i) {
			const auto out = nn->eval(acc, cols, static_cast<std::uint8_t>(i & 7), 2, nq, 1, 2, 0, 8, 0, true);
			sink += out.value;
		}
		const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		raw_eval_ns = ns / double(kIters);
		(void)sink;
	}

	// 2) 真实 100ms 1T 纯 PW-HBTS 对局前瞻测速
	TreeContext tree;
	std::uint64_t sum_sims = 0, min_sims = ~0ULL, max_sims = 0, sum_inh = 0;
	int done = 0;
	const auto t_start = std::chrono::steady_clock::now();
	for (int m = 0; m < moves && !env.is_terminal(); ++m) {
		const auto n6 = bag.slice6(qpos);
		env.sync_preview(n6);
		StaticSearchContext cfg{ 60000u, 0, static_cast<std::uint64_t>(o.seed) * 131ULL + static_cast<std::uint64_t>(m), self_g.sched, self_g.sp };
		const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
		auto res = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1, dl);
		sum_sims += res.sims;
		sum_inh += res.inherited_nodes;
		if (res.sims < min_sims) min_sims = res.sims;
		if (res.sims > max_sims) max_sims = res.sims;
		++done;
		if (!res.found) break;
		const bool was_empty = (env.hold_piece() == Piece::None);
		env.step(res.best);
		qpos += (res.best.use_hold && was_empty) ? 2u : 1u;
		if ((m % 5) == 4 && !env.is_terminal()) env.receive_garbage(3);
	}
	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
	const double avg_sims = done ? double(sum_sims) / double(done) : 0.0;
	const double nps = sec > 0 ? double(sum_sims) / sec : 0.0;
	utils::console("BENCH100_SUMMARY mode={} arch={}-{}-{} ms={} moves={} avg_sims={} min_sims={} max_sims={} avg_inh={} nps={:.0f} raw_eval_ns={:.1f} evals_M_s={:.2f} app={:.3f} apl={:.2f}\n",
		nn ? "full_nnue" : "heuristic",
		nn ? nn->hidden1() : 0, nn ? nn->hidden2() : 0, nn ? nn->hidden3() : 0,
		ms, done, static_cast<std::uint64_t>(avg_sims), (done ? min_sims : 0ULL), max_sims,
		done ? (sum_inh / static_cast<std::uint64_t>(done)) : 0ULL,
		nps, raw_eval_ns, raw_eval_ns > 0.0 ? (1000.0 / raw_eval_ns) : 0.0, env.app(), env.apl());
	return 0;
}

int run_zzz_diag(const Options& o, const NNUEEngine* nn) {
	ZzzDllClient zzz(o.zzz_worker, o.zzz_dll);
	TreeContext tree;
	auto same_act = [](const pw::TetrisEnv::Action& a, const pw::TetrisEnv::Action& b) noexcept {
		if (a.use_hold != b.use_hold) return false;
		if (!a.land.same_footprint(b.land)) return false;
		if (a.land.type == Piece::T) {
			const int sa = (a.land.lastRotate && a.land.spin) ? (a.land.mini ? 1 : 2) : 0;
			const int sb = (b.land.lastRotate && b.land.spin) ? (b.land.mini ? 1 : 2) : 0;
			return sa == sb;
		}
		return true;
	};
	int total_turns = 0, agree = 0, disagree = 0;
	int z0_in_heur16 = 0, z0_in_nn16 = 0, z0_in_roots = 0, z0_rank_sum = 0;
	int zzz7_beats_ours = 0, zzz7_beats_z0root = 0, zzz7_pruned_at_d[7]{};
	double sum_ours_bv = 0, sum_z0_bv = 0, sum_zzz7_v = 0;
	double sum_z7_acc = 0, sum_z7_hl = 0, sum_z7_nl = 0, sum_z7_atk = 0, sum_z7_holes = 0, sum_z7_mh = 0;
	double sum_o_vis = 0, sum_z0_vis = 0;
	const int ng = (std::max)(1, o.games);
	for (int g = 0; g < ng; ++g) {
		tree.reset();
		const unsigned pair_seed = o.seed + static_cast<unsigned>(g / 2) * 1009u;
		BagStream b_self(pair_seed), b_opp(pair_seed + 503u);
		std::size_t q_self = 1, q_opp = 1;
		const auto init_s = b_self.slice6(1), init_o = b_opp.slice6(1);
		TetrisMap m_self(10, 40), m_opp(10, 40);
		pw::TetrisEnv env_self(m_self, b_self.seq[0], Piece::None, true,
			std::vector<Piece>(init_s.begin(), init_s.end()), 0, 0, 0, kDefaultDySpawn, pair_seed + g, nn, false, false, o.can180);
		const GenomeConfig self_g = load_genome(o.genome_path, o.weights_spec);
		env_self.set_weights(self_g.w);
		env_self.set_search_params(self_g.sp);
		pw::TetrisEnv env_opp(m_opp, b_opp.seq[0], Piece::None, true,
			std::vector<Piece>(init_o.begin(), init_o.end()), 0, 0, 0, kDefaultDySpawn, pair_seed + 77 + g, nullptr, false, false, o.can180);
		std::atomic<std::uint64_t> sims{ 0 }, zerr{ 0 };
		for (int turn = 0; turn < o.pieces && !env_self.is_terminal() && !env_opp.is_terminal(); ++turn) {
			const auto n6 = b_self.slice6(q_self);
			env_self.sync_preview(n6);
			const std::uint64_t sseed = static_cast<std::uint64_t>(pair_seed) * 9973ULL + static_cast<std::uint64_t>(g) * 131ULL + static_cast<std::uint64_t>(turn);
			StaticSearchContext cfg{ static_cast<std::size_t>(o.eval_budget > 0 ? o.eval_budget : 3000), 0, sseed, self_g.sched, self_g.sp };
			auto res = tree.search(env_self, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1, std::chrono::steady_clock::now() + std::chrono::hours(1));
			if (!res.found) break;

			const std::string zpath = zzz.think(env_self.board_map(), env_self.current_piece(), env_self.hold_piece(),
				env_self.can_hold_now(), n6, env_self.b2b_count(), env_self.combo_count(), env_self.pending_garbage(), o.zzz_level, 0, o.can180);
			auto [z0, zok] = execute_misa_path(env_self.board_map(), env_self.current_piece(), env_self.hold_piece(),
				env_self.can_hold_now(), n6[0], kDefaultDySpawn, zpath);
			++total_turns;
			if (zok) {
				if (same_act(res.best, z0)) {
					++agree;
				}
				else {
					++disagree;
					pw::TetrisEnv::Action hbuf[32], nbuf[32];
					const int hn = env_self.fill_heuristic_actions_buf(hbuf, nullptr, 16);
					const int nn_n = env_self.fill_legal_actions_buf(nbuf, nullptr, 16, nullptr, false, 0);
					for (int i = 0; i < hn; ++i) if (same_act(hbuf[i], z0)) { ++z0_in_heur16; break; }
					int nn_rk = -1;
					for (int i = 0; i < nn_n; ++i) if (same_act(nbuf[i], z0)) { ++z0_in_nn16; nn_rk = i; break; }
					if (nn_rk >= 0) z0_rank_sum += nn_rk;
					double z0_bv = -1e30;
					std::size_t z0_vis = 0;
					bool found_r = false;
					for (const auto& r : res.roots) {
						if (same_act(r.action, z0)) { found_r = true; z0_bv = r.best_v; z0_vis = r.visits; break; }
					}
					if (found_r) ++z0_in_roots;
					const double o_bv = res.roots.front().best_v;
					sum_ours_bv += o_bv;
					sum_o_vis += double(res.roots.front().visits);
					if (found_r) { sum_z0_bv += z0_bv; sum_z0_vis += double(z0_vis); }

					// Rollout ZZZ L8's ACTUAL 7-ply deterministic continuation on env_self!
					pw::TetrisEnv zenv = env_self;
					zenv.reset_search_path();
					zenv.enable_virtual_garbage();
					std::size_t zq = q_self;
					bool z7_ok = true;
					for (int d = 0; d < 7 && !zenv.is_terminal(); ++d) {
						const auto zn6 = b_self.slice6(zq);
						zenv.sync_preview(zn6);
						const std::string zp = (d == 0) ? zpath : zzz.think(zenv.board_map(), zenv.current_piece(), zenv.hold_piece(),
							zenv.can_hold_now(), zn6, zenv.b2b_count(), zenv.combo_count(), zenv.pending_garbage(), o.zzz_level, 0, o.can180);
						auto [za, zaok] = execute_misa_path(zenv.board_map(), zenv.current_piece(), zenv.hold_piece(),
							zenv.can_hold_now(), zn6[0], kDefaultDySpawn, zp);
						if (!zaok) { z7_ok = false; break; }
						// Check if za is inside our fill_legal_actions_buf at depth d (with PW cap!)
						static constexpr int kPwCap[7] = { 14, 8, 6, 4, 4, 4, 10 };
						pw::TetrisEnv::Action dbuf[16];
						const int dn = zenv.fill_legal_actions_buf(dbuf, nullptr, (std::min)(16, kPwCap[d]), nullptr, false, d);
						bool in_d = false;
						for (int k = 0; k < dn; ++k) if (same_act(dbuf[k], za)) { in_d = true; break; }
						if (!in_d) ++zzz7_pruned_at_d[d];
						const bool was_e = (zenv.hold_piece() == Piece::None);
						zenv.step(za);
						zq += (za.use_hold && was_e) ? 2u : 1u;
					}
					if (z7_ok) {
						const double zv = zenv.evaluate_fair(res.root_board, res.root_prior_rate);
						sum_zzz7_v += zv;
						if (zv > o_bv) ++zzz7_beats_ours;
						if (found_r && zv > z0_bv) ++zzz7_beats_z0root;
						sum_z7_acc += zenv.path_acc_score();
						sum_z7_hl += zenv.heuristic_board_score();
						sum_z7_nl += zenv.terrain_score();
						sum_z7_atk += double(zenv.path_attack());
						sum_z7_holes += double(zenv.holes());
						sum_z7_mh += double(zenv.max_height());
						if (disagree <= 12) {
							utils::console("DIAG t={} g={} o_bv={:.2f}(v={}) z0_bv={:.2f}(v={},inR={},nnRk={}) zzz7_v={:.2f}(acc={:.2f},hl={:.2f},nl={:.2f},atk={},h={},mh={})\n",
								turn, g, o_bv, res.roots.front().visits, found_r ? z0_bv : -99.0, z0_vis, found_r ? 1 : 0, nn_rk,
								zv, zenv.path_acc_score(), zenv.heuristic_board_score(), zenv.terrain_score(), zenv.path_attack(), zenv.holes(), zenv.max_height());
						}
					}
				}
			}
			const bool was_e = (env_self.hold_piece() == Piece::None);
			const int s1 = env_self.step_and_get_sent(res.best, true);
			q_self += (res.best.use_hold && was_e) ? 2u : 1u;
			if (s1 > 0 && !env_opp.is_terminal()) env_opp.receive_garbage(s1);
			if (env_self.is_terminal() || env_opp.is_terminal()) break;
			const int s2 = zzz_arena_step(zzz, env_opp, b_opp, q_opp, o.zzz_level, 1, o.can180, nullptr, zerr);
			if (s2 > 0 && !env_self.is_terminal()) env_self.receive_garbage(s2);
		}
	}
	const double dd = double((std::max)(1, disagree));
	const double dr = double((std::max)(1, z0_in_roots));
	utils::console("ZZZ_DIAG_SUMMARY turns={} agree={:.1f}% disagree={} z0_in_heur16={:.1f}% z0_in_nn16={:.1f}% z0_in_roots={:.1f}% avg_nn_rk={:.2f} | zzz7_beats_ours={:.1f}% zzz7_beats_z0root={:.1f}% | mean_o_bv={:.2f} mean_z0_bv={:.2f} mean_zzz7_v={:.2f} | pruned_d=[{},{},{},{},{},{},{}]\n",
		total_turns, 100.0 * double(agree) / double((std::max)(1, total_turns)), disagree,
		100.0 * double(z0_in_heur16) / dd, 100.0 * double(z0_in_nn16) / dd, 100.0 * double(z0_in_roots) / dd,
		double(z0_rank_sum) / double((std::max)(1, z0_in_nn16)),
		100.0 * double(zzz7_beats_ours) / dd, 100.0 * double(zzz7_beats_z0root) / dr,
		sum_ours_bv / dd, sum_z0_bv / dr, sum_zzz7_v / dd,
		zzz7_pruned_at_d[0], zzz7_pruned_at_d[1], zzz7_pruned_at_d[2], zzz7_pruned_at_d[3], zzz7_pruned_at_d[4], zzz7_pruned_at_d[5], zzz7_pruned_at_d[6]);
	return 0;
}

}  // namespace

int main(int argc, char** argv) {
	utils::fatal::Install();
	utils::log().prefix = "[exp] ";
	utils::log().cout_color = "";

	const Options o = parse(argc, argv);
	NNUEEngine nnue, opp_nnue;
	const NNUEEngine* nn = nullptr;
	const NNUEEngine* opp_nn = nullptr;
	if (!o.nnue_path.empty()) {
		if (nnue.load(o.nnue_path)) { nn = &nnue; utils::console("nnue loaded: {} ({}-{}-{})\n", o.nnue_path, nnue.hidden1(), nnue.hidden2(), nnue.hidden3()); }
		else utils::console("nnue load failed: {}\n", o.nnue_path);
	}
	if (!o.opp_nnue_path.empty()) {
		if (opp_nnue.load(o.opp_nnue_path)) { opp_nn = &opp_nnue; utils::console("opp_nnue loaded: {} ({}-{}-{})\n", o.opp_nnue_path, opp_nnue.hidden1(), opp_nnue.hidden2(), opp_nnue.hidden3()); }
		else utils::console("opp_nnue load failed: {}\n", o.opp_nnue_path);
	}
	if (o.mode == "zzz-gen") return run_zzz_gen(o, nn);
	if (o.mode == "zzz-eval") return run_zzz_eval(o, nn);
	if (o.mode == "sp-gen") return run_sp_gen(o, nn, opp_nn);
	if (o.mode == "sp-arena") return run_sp_arena(o, nn, opp_nn);
	if (o.mode == "bench100") return run_bench100(o, nn);
	if (o.mode == "zzz-diag") return run_zzz_diag(o, nn);
	if (o.eval_games > 0) return run_eval(o, nn);
	if (o.expand_depth > 0) return run_expand(o);
	if (o.stage == "6a") { ref_stage6a(); return 0; }
	if (o.stage == "6b") { ref_stage6b(); return 0; }
	if (o.stage == "6c") { ref_stage6c(); return 0; }
	if (!o.gen_data.empty()) return run_gen_data(o, nn);
	if (o.mode == "duel") return run_duel(o, nn);
	return run_single(o, nn);
}
