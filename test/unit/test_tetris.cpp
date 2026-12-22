// ============================================================================
//  test/unit —— 单元测试
//
//  规则（必须遵守）：
//    * 所有测试统一放在 test/unit/ 下；
//    * 每个测试 TU 必须 import utils.fatal_trap 安装崩溃/断言钩子，
//      保证 Release 下断言失败也能拿到退出码与调用栈，而不是弹窗挂死；
//    * 断言一律使用 aver::verify（运行期 + 编译期都支持，Release 不失效）。
// ============================================================================
import std;

import Tetris;
import tool.containers;
import utils.console;
import utils.aver;
import utils.fatal_trap;

// 编译期校验：aver::verify 在常量求值中同样有效。
static_assert(aver::verify(1 + 1 == 2, "compile-time sanity"));
constexpr bool compile_time_checked = aver::verify(sizeof(int) >= 2, "int 至少 16 位");
static_assert(compile_time_checked);

namespace {

// 暴露 protected 状态，便于断言（不改动产品代码）。
struct TestGame : TetrisGame {
	using TetrisGame::gd;
	using TetrisGame::map;
};

// ---- Tetris:Base ----------------------------------------------------------
void test_piece_operations() {
	aver::verify(to_string(Piece::T) == "T", "Piece::T 的字符串必须是 T");
	aver::verify(to_string(Oper::HardDrop) == "HardDrop", "Oper::HardDrop 的字符串必须是 HardDrop");
	aver::verify(to_string(TSpinType::TSpinMini) == "TSpinMini", "TSpinMini 的字符串错误");

	const std::vector<Oper> path{ Oper::Cw, Oper::Left, Oper::HardDrop };
	aver::verify(to_string(path) == "Cw Left HardDrop ", "操作序列字符串化错误");
}

void test_map_basics() {
	TetrisMap map(10, 40);
	aver::verify(map.width == 10 && map.height == 40, "棋盘尺寸错误");
	aver::verify(map.count == 0, "空棋盘方块数应为 0");
	aver::verify(map(0, 0) == 0, "空棋盘格应为空");

	map[0] = 0b1111111111;
	map.update();
	aver::verify(map.count == 10, "满行应有 10 个格子");
	aver::verify(map.roof == 1, "满行后屋顶高度应为 1");

	auto cleared = map.clear();
	aver::verify(cleared.size() == 1, "应消去 1 行");
	aver::verify(map.count == 0, "消行后棋盘应为空");
}

void test_node_spawn_and_rotate() {
	TetrisMap map(10, 40);
	auto node = TetrisNode::spawn(Piece::T, &map, 0);
	aver::verify(node.type == Piece::T, "生成方块类型错误");
	aver::verify(node.check(map), "出生位置不应与棋盘冲突");

	// O 方块旋转无意义：应当返回 nullopt
	auto o = TetrisNode::spawn(Piece::O, &map, 0);
	aver::verify(!TetrisNode::rotate<true>(o, map).has_value(), "O 方块不应能旋转");

	auto dropped = node.drop(map);
	aver::verify(dropped.y < node.y, "硬降后 y 应变小");
}

void test_mino_tables() {
	constexpr auto& points_O = TetrisNode::rotateDatas[static_cast<int>(Piece::O)];
	aver::verify(points_O.size() == 4, "O 方块四个旋转态");
	aver::verify(points_O[0].points.size() == 4, "O 方块每态 4 格");
}

// ---- Tetris:Game ----------------------------------------------------------
void test_game_restart_and_operate() {
	TestGame game;
	aver::verify(!game.gd.deaded, "开局不应死亡");
	aver::verify(game.gd.pieces == 0, "开局棋子数应为 0");
	aver::verify(game.map.count == 0, "开局棋盘应为空");
	aver::verify(game.opers(Oper::HardDrop), "硬降应当成功");
}

void test_recorder_roundtrip() {
	Recorder recorder(1234);
	recorder.reset();
	aver::verify(recorder.isEnd(), "空记录应当立即结束");
}

// ---- Tetris:Core ----------------------------------------------------------
void test_delegator_config_properties() {
	auto bot = TetrisDelegator::launch({ .thread_num = 1 });
	aver::verify(static_cast<unsigned>(bot.thread_num) == 1u, "默认线程数应为 1");

	bot.thread_num = 2;
	aver::verify(static_cast<unsigned>(bot.thread_num) == 2u, "写入 Property 后线程数应为 2");

	bot.search_budget = 64;
	aver::verify(static_cast<std::size_t>(bot.search_budget) == 64u, "search_budget 写入失败");

	bot.search_seed = 12345u;
	aver::verify(static_cast<unsigned>(bot.search_seed) == 12345u, "search_seed 写入失败");

	bot.rollout_depth = 3;
	aver::verify(static_cast<std::size_t>(bot.rollout_depth) == 3u, "rollout_depth 写入失败");

	bot.pw_coef = 3.5;
	aver::verify(static_cast<double>(bot.pw_coef) == 3.5, "pw_coef 写入失败");

	bot.n0_max = 12.0;
	aver::verify(static_cast<double>(bot.n0_max) == 12.0, "n0_max 写入失败");

	aver::verify(static_cast<bool>(bot.complete_placements) == false, "complete_placements 默认应为 false");
	bot.complete_placements = true;
	aver::verify(static_cast<bool>(bot.complete_placements) == true, "complete_placements 写入失败");
	bot.complete_placements = false;
	bot.complete_depth = 2;
	aver::verify(static_cast<unsigned>(bot.complete_depth) == 2u, "complete_depth 写入失败");
}

void test_column_clear_matches_row_algorithm() {
	std::mt19937 rng(20261222u);
	for (int iter = 0; iter < 200; ++iter) {
		TetrisMap map(10, 40);
		std::array<int, 40> rows{};
		for (int y = 0; y < 20; ++y) {
			int row = 0;
			for (int x = 0; x < 10; ++x) {
				if ((rng() % 100) < 55) row |= (1 << x);
			}
			if (y < 3 && (rng() % 100) < 35) row = 0x3FF;
			rows[y] = row;
			map.set_row(y, static_cast<std::uint64_t>(row));
		}
		map.update();

		// 旧的行存储消行算法（作为期望值）。
		std::vector<int> expected_cleared;
		auto expected = rows;
		int roof = 0;
		for (int y = 0; y < 40; ++y) if (expected[y]) roof = y + 1;
		for (int y = 0; y < roof; ++y) {
			if (expected[y] == 0x3FF) {
				expected_cleared.push_back(y);
				expected[y] = 0;
			}
			else if (!expected_cleared.empty()) {
				expected[y - static_cast<int>(expected_cleared.size())] = expected[y];
				expected[y] = 0;
			}
		}

		const auto cleared = map.clear();
		aver::verify(cleared == expected_cleared, "竖板消行行号与行算法不一致");
		for (int y = 0; y < 40; ++y) {
			for (int x = 0; x < 10; ++x) {
				const int want = (expected[y] >> x) & 1;
				aver::verify(map(x, y) == want, "竖板消行结果与行算法不一致");
			}
		}
	}
}

void test_trivail_vector_reserve() {
	trivail_vector<int> values;
	values.reserve(4);
	for (int i = 0; i < 4; ++i) values.push_back(i);
	values.reserve(8);   // 旧实现会 free 后不重新分配，ptr 悬垂
	for (int i = 4; i < 8; ++i) values.push_back(i);
	aver::verify(values.size() == 8, "reserve 后容量/元素数错误");
	for (int i = 0; i < 8; ++i) {
		aver::verify(values[static_cast<std::size_t>(i)] == i, "reserve 后元素丢失");
	}
}

std::uint64_t test_search_fp(const TetrisNode& node);

void test_complete_search_matches_fast_on_simple_boards() {
	TetrisMap map(10, 40);
	for (int y = 0; y < 4; ++y) map.set_row(y, 0x3FF);
	map.update();
	for (int p = 0; p < 7; ++p) {
		const Piece piece = static_cast<Piece>(p);
		std::set<std::uint64_t> fast_set, complete_set;
		for (const auto& node : Search::search(TetrisNode::spawn(piece, &map, 0), map)) {
			fast_set.insert(test_search_fp(node));
		}
		const auto complete = Search::search_complete(TetrisNode::spawn(piece, &map, 0), map);
		for (const auto& node : complete) {
			complete_set.insert(test_search_fp(node));
		}
		const std::string msg = std::format("完整枚举与快速枚举在平地上不一致: {}", to_string(piece));
		aver::verify(fast_set == complete_set, msg);
		aver::verify(!complete.empty(), "完整枚举不应为空");
	}
}

// ---- 竖板存储 / SRS BFS 落点 ----------------------------------------------
void test_column_board_storage() {
	TetrisMap map(10, 40);
	map[0] = 0b0000000101;
	map[1] = 0b0000000010;
	map.update();
	aver::verify(map(0, 0) == 1 && map(1, 0) == 0 && map(2, 0) == 1, "竖板行读取错误");
	aver::verify(map(1, 1) == 1, "竖板第二行读取错误");
	aver::verify(map.row(0) == 0b101 && map.row(1) == 0b010, "row() 拼行错误");
	aver::verify(map.top[0] == 1 && map.top[1] == 2 && map.top[2] == 1, "列高度错误");
	aver::verify(map.roof == 2 && map.count == 3, "roof / count 错误");

	map.push_row(0b0000001000);
	aver::verify(map.row(0) == 0b1000, "push_row 底部行错误");
	aver::verify(map(2, 1) == 1 && map(1, 2) == 1, "push_row 上移错误");

	TetrisMap delegated(10, 40);
	delegated[{0, 2}] = { 0b11, 0b1100 };
	aver::verify(delegated.row(0) == 0b11 && delegated.row(2) == 0b1100, "行代理/委托写入错误");

	TetrisMap full(10, 40);
	full[0] = 0x3FF;
	full[1] = 0x3FF;
	full[2] = 0b11;
	full.update();
	const auto cleared = full.clear();
	aver::verify(cleared.size() == 2 && cleared[0] == 0 && cleared[1] == 1, "位图消行行号错误");
	aver::verify(full.row(0) == 0b11 && full.count == 2 && full.roof == 1, "位图消行后棋盘错误");
}

std::uint64_t test_footprint(std::array<int, 4> cells) {
	std::sort(cells.begin(), cells.end());
	const auto field = [](int v) { return static_cast<std::uint64_t>(std::clamp(v, 0, 1023)) & 0x3FFULL; };
	return field(cells[0]) | (field(cells[1]) << 10) | (field(cells[2]) << 20) | (field(cells[3]) << 30);
}

std::uint64_t test_search_fp(const TetrisNode& node) {
	const auto& points = node.data(node.rs).points;
	std::array<int, 4> cells{};
	for (int i = 0; i < 4; ++i) cells[i] = (node.y + points[i].y) * 10 + (node.x + points[i].x);
	return test_footprint(cells);
}

void test_srs_matches_search_simple_boards() {
	std::vector<TetrisMap> maps;
	maps.emplace_back(10, 40);
	{
		TetrisMap flat(10, 40);
		for (int y = 0; y < 4; ++y) flat[y] = 0x3FF;
		flat.update();
		maps.push_back(std::move(flat));
	}
	{
		TetrisMap jag(10, 40);
		jag[0] = 0b0000000111;
		jag[1] = 0b0000001111;
		jag[2] = 0b0000000111;
		jag.update();
		maps.push_back(std::move(jag));
	}

	for (const auto& map : maps) {
		for (int p = 0; p < 7; ++p) {
			const Piece piece = static_cast<Piece>(p);
			std::set<std::uint64_t> ours, bfs;
			for (const auto& node : Search::search(TetrisNode::spawn(piece, &map, 0), map)) {
				ours.insert(test_search_fp(node));
			}
			for (const auto& action : srs::enumerate(map, piece)) {
				const auto cells = srs::cells(piece, action);
				std::array<int, 4> list{};
				for (int i = 0; i < 4; ++i) list[i] = cells[i].y * 10 + cells[i].x;
				bfs.insert(test_footprint(list));
			}
			const std::string msg = std::format("简单盘面上 {} 的落点集合应与 SRS 一致", to_string(piece));
			aver::verify(ours == bfs, msg);
		}
	}
}

// ---- PW-HBTS：棋盘转置 / 评估 / 环境 / 调度器 ----------------------------
void test_pw_board_transpose() {
	TetrisMap map(10, 40);
	map[0] = 0b0000000011;
	map[1] = 0b0000000101;
	map[3] = 0b1111111111;
	map[7] = 0b1000000001;
	map.update();

	const auto board = pw::Board::from(map);
	for (int y = 0; y < map.height; ++y) {
		for (int x = 0; x < map.width; ++x) {
			const auto bit = (board.cols[x] >> y) & 1ULL;
			aver::verify(bit == static_cast<unsigned long long>(map(x, y)), "横板 → 竖板转置错误");
		}
	}
	for (int x = 0; x < map.width; ++x) {
		aver::verify(board.heights[x] == map.top[x], "列高度应与 map.top 一致");
	}

	auto cleared_board = pw::Board::from(map);
	const int board_cleared = cleared_board.clear();
	TetrisMap cleared_map = map;
	const auto map_cleared = cleared_map.clear();
	aver::verify(board_cleared == static_cast<int>(map_cleared.size()), "掩码消行数应与 TetrisMap::clear 一致");
	for (int y = 0; y < map.height; ++y) {
		for (int x = 0; x < map.width; ++x) {
			const auto bit = (cleared_board.cols[x] >> y) & 1ULL;
			aver::verify(bit == static_cast<unsigned long long>(cleared_map(x, y)), "消行后棋盘应一致");
		}
	}
}

void test_pw_eval_invariants() {
	const std::array<Piece, 5> none{ Piece::None, Piece::None, Piece::None, Piece::None, Piece::None };
	const pw::Board empty{};
	aver::verify(pw::evaluate_board(empty, 0, false, 0, 0, Piece::None, Piece::T, none, 0x7Fu) == 0.0,
		"空盘评估应为 0");

	TetrisMap flat(10, 40);
	for (int y = 0; y < 4; ++y) {
		flat[y] = 0x3FF;
	}
	flat.update();
	const double flat_score = pw::evaluate_board(pw::Board::from(flat), 4, false, 0, 0, Piece::None, Piece::T, none, 0x7Fu);

	TetrisMap hole(10, 40);
	for (int y = 0; y < 4; ++y) {
		hole[y] = 0x3FF;
	}
	hole[1] &= ~1;  // 第 0 列的洞被上方封住
	hole.update();
	const double hole_score = pw::evaluate_board(pw::Board::from(hole), 4, false, 0, 0, Piece::None, Piece::T, none, 0x7Fu);
	aver::verify(hole_score < flat_score, "封死的洞必须比平整盘面差");

	TetrisNode tspin = TetrisNode::spawn(Piece::T, nullptr, 0);
	tspin.lastRotate = true;
	tspin.spin = true;
	tspin.mini = false;
	tspin.typeTSpin = TSpinType::TSpin;
	const double ts2 = pw::evaluate_action(tspin, false, 2, false, true, false, 1, false, 0, 0, 0, 0);
	TetrisNode normal = tspin;
	normal.lastRotate = false;
	normal.spin = false;
	normal.typeTSpin = TSpinType::None;
	const double n2 = pw::evaluate_action(normal, false, 2, false, true, false, 1, false, 0, 0, 0, 0);
	aver::verify(ts2 > n2, "T-Spin 双消的动作奖励必须高于普通双消");

	TetrisNode tetris = TetrisNode::spawn(Piece::I, nullptr, 0);
	const double pc = pw::evaluate_action(tetris, false, 4, false, true, false, 1, true, 0, 0, 0, 0);
	const double no_pc = pw::evaluate_action(tetris, false, 4, false, true, false, 1, false, 0, 0, 0, 0);
	aver::verify(pc > no_pc, "Perfect Clear 必须获得额外奖励");
}

void test_pw_env_rules() {
	TetrisMap map(10, 40);
	const std::vector<Piece> known{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };
	pw::TetrisEnv env(map, Piece::T, Piece::None, true, known, 0, false, 0, 0, 7u);

	const auto actions = env.legal_actions();
	aver::verify(!actions.empty(), "空盘必须存在合法落点");
	const bool has_hold = std::any_of(actions.begin(), actions.end(),
		[](const pw::TetrisEnv::Action& a) { return a.use_hold; });
	aver::verify(has_hold, "hold 为空时应提供“存入当前块 + 打下一块”的动作");

	const auto first = std::find_if(actions.begin(), actions.end(),
		[](const pw::TetrisEnv::Action& a) { return !a.use_hold; });
	aver::verify(first != actions.end(), "必须存在不换 hold 的落点");
	aver::verify(first->land.type == Piece::T, "不换 hold 时落点方块应是当前块");

	env.step(*first);
	aver::verify(env.pieces() == 1, "落子后块数应为 1");
	aver::verify(env.total_attack() == 0, "空盘落子不应产生攻击");
	aver::verify(env.is_terminal() == false, "空盘落子后不应终局");
}

void test_pw_delegator_move() {
	TetrisMap map(10, 40);
	const auto cur = TetrisNode::spawn(Piece::T, &map, 0);
	std::vector<Piece> bag{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };

	TetrisDelegator::GameState state{};
	state.dySpawn = 0;
	state.upAtt = 0;
	state.bag = bag;
	state.cur = cur;
	state.field = &map;
	state.canHold = true;
	state.hold = Piece::None;
	state.b2b = false;
	state.combo = 0;
	state.path_sd = false;

	auto bot = TetrisDelegator::launch({ .thread_num = 1, .search_budget = 64 });
	bot.run(state, 200);

	TetrisDelegator::OutInfo out{};
	auto path = bot.suggest(state, out);
	aver::verify(path.has_value() && !path->empty(), "PW-HBTS 必须给出可执行路径");
	aver::verify(out.landpoint.has_value(), "必须给出落点");
	aver::verify(bot.last_sims() > 0, "搜索必须至少完成一次模拟");

	TetrisMap check = map;
	(void)out.landpoint->attach(check);
	aver::verify(check.count >= 4, "落点必须能真正放到棋盘上");
}

void test_srs_shapes_match() {
	auto normalize = [](std::array<Pos, 4> cells) {
		std::array<std::pair<int, int>, 4> p{};
		for (int i = 0; i < 4; ++i) p[i] = { cells[i].x, cells[i].y };
		std::sort(p.begin(), p.end());
		const int mx = p[0].first, my = std::min({ p[0].second, p[1].second, p[2].second, p[3].second });
		std::string key;
		for (auto& [x, y] : p) key += std::format("{},{};", x - mx, y - my);
		return key;
	};
	for (int pi = 0; pi < 7; ++pi) {
		const Piece piece = static_cast<Piece>(pi);
		const int rid = srs::ref_id(piece);
		for (int r = 0; r < 4; ++r) {
			const auto srs_key = normalize(srs::cells(piece, srs::Action{ r, 0, 0, 0 }));
			bool found = false;
			for (int rs = 0; rs < 4 && !found; ++rs) {
				TetrisNode node = TetrisNode::spawn(piece);
				const auto& pts = node.data(rs).points;
				std::array<Pos, 4> cells{};
				for (int i = 0; i < 4; ++i) cells[i] = Pos{ pts[i].x, pts[i].y };
				found = normalize(cells) == srs_key;
			}
			const std::string msg = std::format("srs shape mismatch piece={} rid={} rot={} key={}",
				to_string(piece), rid, r, srs_key);
			aver::verify(found, msg);
		}
	}
}

void test_terrain_suite() {
	struct Terrain {
		const char* name;
		std::vector<int> rows;
		bool expect_tsd_only;
	};
	// rows[0] = 最顶行，往下 rows[1]..；每个 0b 最右位是 x=0（棋盘最左列）。
	const std::vector<Terrain> terrains{
		{ "Iso-TSD", {
			0b0000000000,  // y5 顶
			0b0000001111,  // y4
			0b0000000001,  // y3
			0b0000000011,  // y2
			0b1111111001,  // y1
			0b1111111011,  // y0 底
		}, true },
		{ "C-Spin", {
			0b0000000000,  // y7 顶
			0b0000000000,  // y6
			0b0000000011,  // y5
			0b0000000001,  // y4
			0b1111111101,  // y3
			0b1111111001,  // y2
			0b1111111101,  // y1
			0b1100111011,  // y0 底
		}, false },
		{ "STSD", {
			0b0000000000,  // y5 顶
			0b0000001100,  // y4
			0b1111111000,  // y3
			0b1111111011,  // y2
			0b1111111001,  // y1
			0b1111111011,  // y0 底
		}, false },
		{ "Imperial Cross", {
			0b0000000000,  // y5 顶
			0b0000001100,  // y4
			0b1111111000,  // y3
			0b1111111011,  // y2
			0b1111110001,  // y1
			0b1111111011,  // y0 底
		}, false },
		{ "DT2", {
			0b0000000000,  // y8 顶
			0b1100000000,  // y7
			0b1110000000,  // y6
			0b1100000000,  // y5
			0b1101111111,  // y4
			0b1000111111,  // y3
			0b1100001111,  // y2
			0b1100011111,  // y1
			0b1101111111,  // y0 底
		}, false },
		{ "FinT Cannon", {
			0b0000000000,  // y7 顶
			0b1100000111,  // y6
			0b1100000011,  // y5
			0b1111111011,  // y4
			0b1111000011,  // y3
			0b1111000011,  // y2
			0b1111001111,  // y1
			0b1111011111,  // y0 底
		}, false },
	};
	for (const auto& t : terrains) {
		TetrisMap map(10, 40);
		const int top = static_cast<int>(t.rows.size()) - 1;
		for (int y = 0; y < static_cast<int>(t.rows.size()); ++y) {
			map.set_row(top - y, static_cast<std::uint64_t>(t.rows[y]));
		}
		map.update();
		auto scan = [&](auto& nodes) {
			std::pair<bool, bool> found{ false, false };
			for (const auto& node : nodes) {
				TetrisMap copy = map;
				TetrisNode placed = node;
				const auto clear = placed.attach(copy);
				if (node.lastRotate && node.spin && clear == 2) found.first = true;
				if (node.lastRotate && node.spin && clear == 3) found.second = true;
			}
			return found;
		};
		auto complete = Search::search_complete(TetrisNode::spawn(Piece::T, &map, 0), map);
		auto fast = Search::search(TetrisNode::spawn(Piece::T, &map, 0), map);
		const auto c = scan(complete);
		const auto f = scan(fast);
		const std::string msg_c = std::format("{} 完整枚举缺少 T-Spin", t.name);
		const std::string msg_f = std::format("{} 快速枚举缺少 T-Spin", t.name);
		aver::verify(t.expect_tsd_only ? c.first : (c.first || c.second), msg_c);
		aver::verify(t.expect_tsd_only ? f.first : (f.first || f.second), msg_f);
	}
}

void test_dt_bt_cannon_slots() {
	auto build = [](const std::array<int, 7>& rows, bool mirror) {
		TetrisMap map(10, 40);
		for (int y = 0; y < 7; ++y) {
			int row = rows[y];
			if (mirror) {
				int rev = 0;
				for (int x = 0; x < 10; ++x) if ((row >> x) & 1) rev |= 1 << (9 - x);
				row = rev;
			}
			map.set_row(6 - y, static_cast<std::uint64_t>(row));
		}
		map.update();
		return map;
	};
	auto has = [&](TetrisMap map, bool complete) {
		std::array<bool, 4> found{};
		auto scan = [&](auto& nodes) {
			for (const auto& node : nodes) {
				TetrisMap copy = map;
				TetrisNode placed = node;
				const auto clear = placed.attach(copy);
				if (node.lastRotate && node.spin && clear >= 2 && clear <= 3) found[clear] = true;
			}
		};
		if (complete) {
			auto nodes = Search::search_complete(TetrisNode::spawn(Piece::T, &map, 0), map);
			scan(nodes);
		}
		else {
			auto nodes = Search::search(TetrisNode::spawn(Piece::T, &map, 0), map);
			scan(nodes);
		}
		return found[2] || found[3];
	};
	// Hard Drop Wiki: Double Triple Cannon 的标准槽位（G/SG 视为已占用，空为空格）。
	const std::array<int, 7> dt{
		0b0001100000,  // y6 顶
		0b0001000000,  // y5
		0b1111011111,  // y4
		0b1111001111,  // y3
		0b1110001111,  // y2
		0b1111011111,  // y1
		0b1111011111,  // y0 底
	};
	aver::verify(has(build(dt, false), true), "DT Cannon 完整枚举缺少 T2/T3");
	aver::verify(has(build(dt, false), false), "DT Cannon 快速枚举缺少 T2/T3");
	aver::verify(has(build(dt, true), true), "BT Cannon 镜像完整枚举缺少 T2/T3");
	aver::verify(has(build(dt, true), false), "BT Cannon 镜像快速枚举缺少 T2/T3");
}

void test_tspin_lastrotate_regression() {
	struct SlotCase {
		const char* name;
		std::vector<int> rows;
		int x, y, rs, clear;
	};
	const std::vector<SlotCase> cases{
		{
			"T2-a",
			{
				0b1110001111,  // y6 顶
				0b1111001111,  // y5
				0b1110001111,  // y4
				0b1111111110,  // y3
				0b1111111111,  // y2
				0b1111111100,  // y1
				0b1000111111,  // y0 底
			},
			4, 3, 0, 2
		},
		{
			"T2-b",
			{
				0b1111000011,  // y6 顶
				0b1111001111,  // y5
				0b1111000111,  // y4
				0b1111111111,  // y3
				0b0001111111,  // y2
				0b1001111111,  // y1
				0b1111100111,  // y0 底
			},
			3, 3, 0, 2
		},
		{
			"T2-c",
			{
				0b1111100111,  // y6 顶
				0b1111100001,  // y5
				0b1111111111,  // y4
				0b1111111111,  // y3
				0b1111111001,  // y2
				0b1110111111,  // y1
				0b1001111111,  // y0 底
			},
			2, 4, 0, 2
		},
		{
			"T3-a",
			{
				0b0001111111,  // y5 顶
				0b0111111111,  // y4
				0b1100011111,  // y3
				0b1111111111,  // y2
				0b1111111111,  // y1
				0b1111100111,  // y0 底
			},
			8, 4, 3, 3
		},
		{
			"T3-b",
			{
				0b1111100111,  // y4 顶
				0b1111000111,  // y3
				0b1111111111,  // y2
				0b1111111111,  // y1
				0b1111000011,  // y0 底
			},
			3, 2, 0, 3
		},
		{
			"T3-c",
			{
				0b1110011111,  // y7 顶
				0b1100011111,  // y6
				0b1111111100,  // y5
				0b1111111111,  // y4
				0b1111111111,  // y3
				0b1100011111,  // y2
				0b1100111111,  // y1
				0b1111111100,  // y0 底
			},
			5, 5, 0, 3
		},
		{
			"mixed-DT-like-T2",
			{
				0b1111110011,  // y8 顶
				0b1111100001,  // y7
				0b1111110111,  // y6
				0b1001111111,  // y5
				0b1111011111,  // y4
				0b1111111111,  // y3
				0b1000011111,  // y2
				0b1111111111,  // y1
				0b1000011111,  // y0 底
			},
			2, 6, 0, 2
		},
		{
			"mixed-DT-like-T3",
			{
				0b1111110011,  // y8 顶
				0b1111100001,  // y7
				0b1111110111,  // y6
				0b1001111111,  // y5
				0b1111011111,  // y4
				0b1111111111,  // y3
				0b1000011111,  // y2
				0b1111111111,  // y1
				0b1000011111,  // y0 底
			},
			2, 6, 3, 3
		},
	};;

	for (const auto& c : cases) {
		TetrisMap map(10, 40);
		const int top = static_cast<int>(c.rows.size()) - 1;
		for (int y = 0; y < static_cast<int>(c.rows.size()); ++y) {
			map.set_row(top - y, static_cast<std::uint64_t>(c.rows[y]));
		}
		map.update();

		struct Inspection {
			bool present = false;
			bool correct = false;
			std::size_t clear = 0;
			bool lr = false, spin = false;
		};
		auto inspect = [&](auto& nodes) {
			Inspection result;
			for (const auto& raw : nodes) {
				if (raw.type != Piece::T || raw.x != c.x || raw.y != c.y || raw.rs != c.rs) continue;
				result.present = true;
				TetrisNode placed = raw;
				TetrisMap copy = map;
				const std::size_t clear = placed.attach(copy);
				const bool spin = raw.lastRotate && raw.spin;
				result.clear = clear;
				result.lr = raw.lastRotate;
				result.spin = raw.spin;
				if (clear == static_cast<std::size_t>(c.clear) && spin && raw.lastRotate) {
					result.correct = true;
				}
			}
			return result;
		};

		const auto complete = Search::search_complete(TetrisNode::spawn(Piece::T, &map, 0), map);
		auto fast_vec = Search::search(TetrisNode::spawn(Piece::T, &map, 0), map);
		const auto complete_result = inspect(complete);
		const auto fast_result = inspect(fast_vec);
		const std::string msg_complete = std::format("{} 完整枚举缺少/错误 T-Spin 落点", c.name);
		aver::verify(complete_result.correct, msg_complete);
		// 快速 Search 已知会漏部分中途旋转落点：允许缺席，但如果出现就必须标记正确。
		const std::string msg_fast = std::format("{} 快速枚举给错了 T-Spin 标记", c.name);
		aver::verify(!fast_result.present || fast_result.correct, msg_fast);
	}
	// BT-like：混合槽位左右镜像，验证 lastRotate 在另一侧同样有效。
	{
		const std::array<int, 9> rows{
			0b1111110011,  // y8 顶
			0b1111100001,  // y7
			0b1111110111,  // y6
			0b1001111111,  // y5
			0b1111011111,  // y4
			0b1111111111,  // y3
			0b1000011111,  // y2
			0b1111111111,  // y1
			0b1000011111,  // y0 底
		};
		TetrisMap map(10, 40);
		const int top = static_cast<int>(rows.size()) - 1;
		for (int y = 0; y < static_cast<int>(rows.size()); ++y) {
			int rev = 0;
			for (int x = 0; x < 10; ++x) {
				if ((rows[y] >> x) & 1) rev |= 1 << (9 - x);
			}
			map.set_row(top - y, static_cast<std::uint64_t>(rev));
		}
		map.update();
		const auto complete = Search::search_complete(TetrisNode::spawn(Piece::T, &map, 0), map);
		auto fast_vec = Search::search(TetrisNode::spawn(Piece::T, &map, 0), map);
		auto has = [&](auto& nodes) {
			bool c2 = false, c3 = false;
			for (const auto& node : nodes) {
				TetrisMap copy = map;
				TetrisNode placed = node;
				const auto clear = placed.attach(copy);
				if (node.lastRotate && node.spin && clear == 2) c2 = true;
				if (node.lastRotate && node.spin && clear == 3) c3 = true;
			}
			return c2 && c3;
		};
		aver::verify(has(complete), "BT-like 镜像盘面缺少 T2/T3");
		aver::verify(has(fast_vec), "BT-like 镜像盘面快速枚举缺少 T2/T3");
	}

}

// ---- utils.console --------------------------------------------------------
void test_console_file_stream_ansi() {
	// 编译期可选项 utils::strip_ansi_for_file_stream 决定文件流是否保留 ANSI 转义码。
	// 默认 true（过滤）；用 -DTETRIS_STRIP_ANSI_IN_FILE_LOGS=OFF 可关闭过滤。
	const auto path = std::filesystem::current_path() / "tetris_console_ansi_test.txt";
	{
		std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
		aver::verify(ofs.is_open(), "测试日志文件应能打开");

		// 同步等待：一行搞定，临时 log_future 存活到整个表达式结束。
		utils::console(ofs, "\033[31mred\033[0m plain\033[0K\n").wait();
		ofs.flush();
	}

	std::ifstream ifs(path, std::ios::binary);
	const std::string content{ std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>() };
	ifs.close();

	aver::verify(content.find("red") != std::string::npos, "无论是否过滤，正文都必须保留");
	if constexpr (utils::strip_ansi_for_file_stream) {
		aver::verify(content.find('\033') == std::string::npos, "文件流输出不得包含 ANSI 转义码");
	}
	else {
		aver::verify(content.find('\033') != std::string::npos, "关闭过滤时应保留 ANSI 转义码");
	}

	std::error_code ec;
	std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
	// fatal_trap：把 CRT 断言 / SEH / terminate 变成确定性的退出码 + 现场调用栈。
	// 导入 utils.fatal_trap 时已自动安装，这里显式再调一次（幂等）。
	utils::fatal::Install();

	utils::log().prefix = "[unit] ";
	utils::log().cout_color = "";

	test_piece_operations();
	test_map_basics();
	test_node_spawn_and_rotate();
	test_mino_tables();
	test_game_restart_and_operate();
	test_recorder_roundtrip();
	test_delegator_config_properties();
	test_trivail_vector_reserve();
	test_complete_search_matches_fast_on_simple_boards();
	test_column_board_storage();
	test_column_clear_matches_row_algorithm();
	test_srs_shapes_match();
	test_srs_matches_search_simple_boards();
	test_pw_board_transpose();
	test_pw_eval_invariants();
	test_pw_env_rules();
	test_pw_delegator_move();
	test_console_file_stream_ansi();
	test_tspin_lastrotate_regression();
	test_dt_bt_cannon_slots();
	test_terrain_suite();

	utils::console("all unit tests passed\n");
	return utils::fatal::kExitAssert == 3 ? 0 : 1;
}