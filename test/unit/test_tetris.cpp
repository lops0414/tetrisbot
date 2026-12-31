// ============================================================================
//  test/unit —— 单元测试（全量功能 + 24 项 Bug 回归验证）
// ============================================================================
import std;
import Tetris;
import utils.console;
import utils.aver;
import utils.fatal_trap;

static_assert(aver::verify(1 + 1 == 2, "compile-time sanity"));
static_assert(std::is_trivially_copyable_v<TetrisMap>, "TetrisMap 必须零堆分配平凡可拷贝");

namespace {

struct TestGame : TetrisGame { using TetrisGame::gd; using TetrisGame::map; };

void test_basics_and_map() {
	aver::verify(to_string(Piece::T) == "T" && to_string(Oper::HardDrop) == "HardDrop", "to_string 错误");
	TetrisMap map(10, 40);
	map[0] = 0b1111111111;
	map[1] = 0b0000000101;
	map.update();
	aver::verify(map.count == 12 && map.roof == 2 && map(0, 1) == 1 && map(1, 1) == 0, "棋盘读写错误");
	const auto cleared = map.clear();
	aver::verify(cleared.size() == 1 && cleared[0] == 0 && map.row(0) == 0b101 && map.count == 2, "消行错误");

	// 随机盘面消行对比旧行算法
	std::mt19937 rng(20261222u);
	for (int iter = 0; iter < 200; ++iter) {
		TetrisMap m(10, 40);
		std::array<int, 40> rows{};
		for (int y = 0; y < 20; ++y) {
			int r = 0;
			for (int x = 0; x < 10; ++x) if ((rng() % 100) < 55) r |= (1 << x);
			if (y < 3 && (rng() % 100) < 35) r = 0x3FF;
			rows[y] = r; m.set_row(y, static_cast<std::uint64_t>(r));
		}
		m.update();
		std::vector<int> exp_c;
		auto exp = rows;
		for (int y = 0; y < 20; ++y) {
			if (exp[y] == 0x3FF) { exp_c.push_back(y); exp[y] = 0; }
			else if (!exp_c.empty()) { exp[y - static_cast<int>(exp_c.size())] = exp[y]; exp[y] = 0; }
		}
		aver::verify(m.clear() == exp_c, "BMI2 位图消行行号不一致");
		for (int y = 0; y < 20; ++y) aver::verify(static_cast<int>(m.row(y)) == exp[y], "消行后行内容不一致");
	}
}

void test_recorder_and_game() {
	// 回归 Bug #13/#15: Recorder 真正录制并带分隔符正确反序列化
	Recorder rec(42);
	rec.add(Oper::Left, 10);
	rec.add(Oper::Cw, 20);
	rec.add(Oper::HardDrop, 30);
	const auto blob = Recorder::writeStruct(rec);
	auto rec2 = Recorder::readStruct(blob);
	aver::verify(rec2.seed == 42 && rec2.oper.size() == 3 && rec2.oper[1] == Oper::Cw, "Recorder 序列化往返失败");

	// 回归 Bug #3/#4: combo>=12 不越界不负攻、PC=+10
	TestGame g;
	aver::verify(!g.gd.deaded && g.opers(Oper::HardDrop), "游戏基本操作失败");
	const int atk_hi_combo = g.sendTrash({ TSpinType::None, 1, false, 15 });
	aver::verify(atk_hi_combo >= 5, "高连击查表不应返回负值");
}

void test_movegen_completeness_and_tspin() {
	// 地形测试遵循 RULE-10：rows[0] 顶行，最右位 x=0
	struct SlotCase { const char* name; std::vector<int> rows; int x, y, rs, clear; };
	const std::vector<SlotCase> cases{
		{ "T2-a", {
			0b0000000000,  // y3 顶
			0b1111000000,  // y2
			0b1110001111,  // y1
			0b1111011111,  // y0 底
		}, 4, 0, 2, 2 },
		{ "T2-b", {
			0b0000000000,  // y3 顶
			0b0000001111,  // y2
			0b1111000111,  // y1
			0b1111101111,  // y0 底
		}, 3, 0, 2, 2 },
		{ "T3-a", {
			0b0000000000,  // y5 顶
			0b0000000111,  // y4
			0b0000000011,  // y3
			0b1111111011,  // y2
			0b1111110011,  // y1
			0b1111111011,  // y0 底
		}, 1, 0, 1, 3 },
		{ "T3-b", {
			0b0000000000,  // y5 顶
			0b1110000000,  // y4
			0b1100000000,  // y3
			0b1101111111,  // y2
			0b1100111111,  // y1
			0b1101111111,  // y0 底
		}, 6, 0, 3, 3 },
		{ "DT-Cannon", {
			0b0001100000,  // y6 顶
			0b0001000000,  // y5
			0b1111011111,  // y4
			0b1111001111,  // y3
			0b1110001111,  // y2
			0b1111011111,  // y1
			0b1111011111,  // y0 底
		}, 4, 1, 2, 2 },
	};

	for (const auto& c : cases) {
		TetrisMap map(10, 40);
		const int top = static_cast<int>(c.rows.size()) - 1;
		for (int y = 0; y < static_cast<int>(c.rows.size()); ++y)
			map.set_row(top - y, static_cast<std::uint64_t>(c.rows[y]));
		map.update();
		const auto nodes = Search::search(TetrisNode::spawn(Piece::T, &map, 0), map);
		bool found = false;
		for (const auto& n : nodes) {
			TetrisMap copy = map;
			const auto cl = n.attach(copy);
			if (n.lastRotate && n.spin && !n.mini && cl == static_cast<std::size_t>(c.clear)) {
				// 顺便回归 Bug #18：make_path 必须能找到包含复杂 TST 踢墙的合法路径
				const auto path = Search::make_path(TetrisNode::spawn(Piece::T, &map, 0), n, map);
				const std::string pmsg = std::format("{} make_path 失败", c.name);
				aver::verify(!path.empty() && path.back() == Oper::HardDrop, pmsg);
				found = true;
				break;
			}
		}
		const std::string fmsg = std::format("{} 缺少完整 T-Spin 落点", c.name);
		aver::verify(found, fmsg);
	}

	// 空盘落点数精确校验（无重复 footprint）
	TetrisMap empty(10, 40);
	const int expect[7] = { 9, 17, 34, 34, 34, 17, 17 };
	for (int p = 0; p < 7; ++p) {
		const auto nodes = Search::search(TetrisNode::spawn(static_cast<Piece>(p), &empty, 0), empty);
		aver::verify(static_cast<int>(nodes.size()) == expect[p], "空盘落点数必须精确无重复");
	}
}

void test_nnue_binding_and_simd() {
	const auto model_path = std::filesystem::current_path() / "nnue_simd_test.nnue";
	{
		std::ofstream out(model_path, std::ios::binary);
		const std::uint32_t head[5]{ 0x45554E4Eu, 1u, 256u, 32u, 32u };
		out.write(reinterpret_cast<const char*>(head), sizeof(head));
		// 填充非零确定性权重验证 AVX2 路径与 Env 绑定（回归 Bug #1）
		std::vector<std::int16_t> re(4 * 1024 * 256, 0);
		std::vector<std::int16_t> ce(128 * 256, 0);
		std::array<std::int16_t, 256> b0{}; b0.fill(64);
		std::array<std::int8_t, 32 * 256> w1{}; w1.fill(1);
		std::array<std::int32_t, 32> b1{};
		std::array<std::int8_t, 32 * 32> w2{}; w2.fill(1);
		std::array<std::int32_t, 32> b2{};
		std::array<std::int8_t, 32> vw{}; vw.fill(2);
		std::int32_t vb = 127 * 64; // +1.0 base value
		std::array<std::int8_t, 32> pw{}; pw.fill(1);
		std::int32_t pb = 0;
		auto wr = [&](const void* p, std::size_t n) { out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
		wr(re.data(), re.size() * 2); wr(ce.data(), ce.size() * 2); wr(b0.data(), sizeof(b0));
		wr(w1.data(), sizeof(w1)); wr(b1.data(), sizeof(b1)); wr(w2.data(), sizeof(w2)); wr(b2.data(), sizeof(b2));
		wr(vw.data(), sizeof(vw)); wr(&vb, 4); wr(pw.data(), sizeof(pw)); wr(&pb, 4);
	}
	NNUEEngine nn;
	aver::verify(nn.load(model_path.string()) && nn.is_ready(), "NNUE 模型加载失败");
	TetrisMap map(10, 40);
	std::vector<Piece> known{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };
	pw::TetrisEnv env(map, Piece::T, Piece::None, true, known, 0, 0, 0, 0, 1u, &nn);
	aver::verify(env.has_nnue(), "回归 Bug #1 失败：TetrisEnv 未绑定 NNUEEngine!");
	aver::verify(env.evaluate_p0() > 1.0, "AVX2 NNUE 推理值异常");
	aver::verify(env.acc_base() == 0.0, "回归 Bug #6 失败：NNUE 模式 acc_base 必须为 0");
	std::filesystem::remove(model_path);

	// 校验出生点与 TetrisGame 一致：map(10,40), dySpawn=-18 -> T 块 y=19（细胞落在 y=20..21）
	const auto sp_t = TetrisNode::spawn(Piece::T, &map, kDefaultDySpawn);
	const auto sp_i = TetrisNode::spawn(Piece::I, &map, kDefaultDySpawn);
	aver::verify(sp_t.y == 19 && sp_i.y == 18, "dySpawn=-18 出生点与 TetrisGame 不一致");
}

void test_delegator_and_b2b_metric() {
	TetrisMap map(10, 40);
	std::vector<Piece> bag{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };
	auto bot = TetrisDelegator::launch({ .thread_num = 2, .search_budget = 64 });
	bot.search_budget = 96;
	aver::verify(static_cast<std::size_t>(bot.search_budget) == 96u, "Property 写入失败");
	TetrisDelegator::GameState st{ 0, 0, bag, TetrisNode::spawn(Piece::T, &map, 0), &map, true, Piece::None, false, 0, false };
	bot.run(st, 200);
	TetrisDelegator::OutInfo out{};
	auto path = bot.suggest(st, out);
	aver::verify(path.has_value() && !path->empty() && out.landpoint.has_value(), "Delegator 必须给出合法路径");

	// 回归 Bug #2: 两次满行消除（B2B Tetris）下 b2b_pct 应接近 100%（不是以前的 10%）
	TetrisMap tmap(10, 40);
	for (int y = 0; y < 4; ++y) tmap.set_row(y, 0x3FEULL); // 留 x=0 竖井
	tmap.update();
	pw::TetrisEnv env(tmap, Piece::I, Piece::None, false, bag, 0, 1, 0, 0, 7u);
	TetrisNode i_land(Piece::I, -1, 0, 3); // x+1 = 0, y=0..3
	env.step({ i_land, false });
	aver::verify(env.total_attack() >= 5 && env.b2b_pct() >= 99.0, "回归 Bug #2 失败：B2B 占比口径错误");
}

void test_new_metrics_and_burned_cells() {
	// 1) 零消行除零安全检查
	TetrisMap empty(10, 40);
	std::vector<Piece> bag{ Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z, Piece::O };
	pw::TetrisEnv env0(empty, Piece::T, Piece::None, true, bag, 0, 0, 0, kDefaultDySpawn, 42u);
	aver::verify(env0.apl() == 0.0 && env0.apbc() == 0.0 && env0.burned_cells() == 0, "零消行时 APL/APBC 必须安全返回 0");

	// 2) 验证 L 块消 1 行仅消耗 1 格自身细胞（其余 3 格保留在场地）与 APBC 计算
	// RULE-10 地形（最右位 x=0）：y0 留 x=0 一格空位，y1..y2 全空；L 块倒扣（rs=2）右脚落入 (x=0,y=0) 仅 1 格参与消行
	const std::vector<int> l_rows{
		0b0000000000,  // y2 顶
		0b0000000000,  // y1
		0b1111111110,  // y0 底（仅 x=0 为空，从下往上看: .#########）
	};
	TetrisMap lmap(10, 40);
	for (int i = 0; i < static_cast<int>(l_rows.size()); ++i)
		lmap.set_row(static_cast<int>(l_rows.size()) - 1 - i, static_cast<std::uint64_t>(l_rows[i]));
	lmap.update();

	const auto l_nodes = Search::search(TetrisNode::spawn(Piece::L, &lmap, kDefaultDySpawn), lmap);
	std::optional<TetrisNode> one_burn_l;
	for (const auto& n : l_nodes) {
		int in_y0 = 0;
		for (const auto& pt : n.data().points) if (n.y + pt.y == 0) ++in_y0;
		TetrisMap cp = lmap;
		if (in_y0 == 1 && n.attach(cp) == 1) { one_burn_l = n; break; }
	}
	aver::verify(one_burn_l.has_value(), "必须存在仅消耗 1 格参与消行的 L 块合法落点");

	// 预设 combo=2，使本次 1 行消除产生攻击（combo=3 -> 1 攻），验证 APL 与 APBC
	pw::TetrisEnv lenv(lmap, Piece::L, Piece::None, false, bag, 0, 0, 2, kDefaultDySpawn, 7u);
	lenv.step({ *one_burn_l, false });
	aver::verify(lenv.single() == 1 && lenv.lines() == 1, "Single 计数错误");
	aver::verify(lenv.last_burned() == 1 && lenv.burned_cells() == 1, "L 块仅 1 格参与消行时 burned_cells 必须为 1");
	aver::verify(lenv.total_attack() == 1 && std::abs(lenv.apl() - 1.0) < 1e-6 && std::abs(lenv.apbc() - 1.0) < 1e-6,
		"APL / APBC 数值计算错误");

	// 3) 验证严格 waste_t / waste_i：空盘放 T 不消行 -> waste_t=1；T1 (TSpin Single) -> 也计入 waste_t！
	pw::TetrisEnv wenv(empty, Piece::T, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 9u);
	wenv.step({ TetrisNode(Piece::T, 3, 0, 0), false });
	aver::verify(wenv.waste_t() == 1 && wenv.t2() == 0, "未打出 T2/T3 的 T 块必须计入 waste_t");
	wenv.step({ TetrisNode(Piece::I, 3, 0, 0), false });
	aver::verify(wenv.waste_i() == 1 && wenv.tetrises() == 0, "未打出 Tetris 的 I 块必须计入 waste_i");

	// T-Spin Single (T1) 按新规则也属于 waste_t（只有 T2 / T3 才不算浪费 T）
	const std::vector<int> t1_rows{
		0b0000000000,  // y3 顶
		0b1111000000,  // y2 左悬檐
		0b0000000111,  // y1 不满行，仅消 y0 一行形成 T-Spin Single
		0b1111011111,  // y0 底（仅 x=5 空，从下往上看: #####.####）
	};
	TetrisMap t1map(10, 40);
	for (int i = 0; i < static_cast<int>(t1_rows.size()); ++i)
		t1map.set_row(static_cast<int>(t1_rows.size()) - 1 - i, static_cast<std::uint64_t>(t1_rows[i]));
	t1map.update();
	pw::TetrisEnv t1env(t1map, Piece::T, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 11u);
	TetrisNode t1_land(Piece::T, 4, 0, 2);
	t1_land.lastRotate = true; t1_land.spin = true; t1_land.mini = false;
	t1env.step({ t1_land, false });
	aver::verify(t1env.t1() == 1 && t1env.waste_t() == 1, "T-Spin Single(T1) 必须计入 waste_t（仅 T2/T3 不浪费 T）");
}

void test_compound_tslot_and_soft_gating() {
	auto make_map = [](const std::vector<int>& rows) {
		TetrisMap m(10, 40);
		const int top = static_cast<int>(rows.size()) - 1;
		for (int i = 0; i < static_cast<int>(rows.size()); ++i)
			m.set_row(top - i, static_cast<std::uint64_t>(rows[i]));
		m.update();
		return m;
	};

	// 1) 反例（用户截图中的无屋檐深沟）：绝不能误判为合法 T-Slot！
	const TetrisMap no_roof = make_map({
		0b1111100000,  // y6 顶（右侧高墙，无悬檐）
		0b1111100000,  // y5
		0b1111100000,  // y4
		0b1111110111,  // y3（左侧 x=0..2，中间 x=3 空沟，右侧 x=4..9）
		0b1111110111,  // y2
		0b1111110111,  // y1
		0b1111110111,  // y0 底（从下往上看: ###.######）
	});
	const auto nr_info = pw::scan_tslots(no_roof, 3);
	aver::verify(nr_info.count == 0 && !nr_info.has_roof, "无屋檐深沟绝不能误判为 T-Slot");

	// 2) DT Cannon（上层 TSD + 下层 TST 复合结构 -> count=2, compound=1, t2=1, t3=1）
	const TetrisMap dt_cannon = make_map({
		0b0001100000,  // y6 顶（x=5,6 悬檐屋顶）
		0b0001000000,  // y5（x=6）
		0b1111011111,  // y4（x=5 空）
		0b1111001111,  // y3（x=4,5 空，下层 TST 凹耳）
		0b1110001111,  // y2（x=4,5,6 空，上层 TSD 横条）
		0b1111011111,  // y1（x=5 空，上层 TSD 尖端）
		0b1111011111,  // y0 底（x=5 空，下层 TST 尖端）
	});
	const auto dt_info = pw::scan_tslots(dt_cannon, 3);
	aver::verify(dt_info.count == 2 && dt_info.compound == 1 && dt_info.t2_slots == 1 && dt_info.t3_slots == 1,
		"DT Cannon 复合 T-Slot 检测失败（应检出 1×TSD + 1×TST）");

	// 3) Imperial Cross（首层反向踢墙拆消 y2+y4 形成 TSD，y3 落成右悬檐后自然暴露下层 TSD -> count=2, compound=1, t2=2）
	const TetrisMap imp_cross = make_map({
		0b0000100000,  // y6 顶（x=5 悬檐）
		0b0000000000,  // y5
		0b1111011111,  // y4（x=5 空，首层 Imperial TSD 顶行）
		0b1110000111,  // y3（x=3,4,5,6 空；首层 T 填 x=5,6 后变为下层 TSD 右悬檐且左侧天空通畅）
		0b1111011111,  // y2（x=5 空，首层 Imperial TSD 底行）
		0b1111000111,  // y1（x=3,4,5 空，下层 TSD 横条）
		0b1111101111,  // y0 底（x=4 空，下层 TSD 尖端）
	});
	const auto ic_info = pw::scan_tslots(imp_cross, 3);
	aver::verify(ic_info.count == 2 && ic_info.compound == 1 && ic_info.t2_slots == 2,
		"Imperial Cross 复合 T-Slot 检测失败（应检出 2×TSD）");

	// 4) C-Spin（上层 col 5 TST 消 3 行后，y5 侧壁(x=6) 落到 y2 成为下层 col 7 TSD 悬檐 -> count=2, compound=1, t3=1, t2=1）
	const TetrisMap c_spin = make_map({
		0b0001100000,  // y6 顶（x=5,6，上层 TST 悬檐）
		0b0001000000,  // y5（x=6，清 3 行后落到 y2 成为下层 TSD 左悬檐）
		0b1111011111,  // y4（x=5 空，TST 顶）
		0b1111001111,  // y3（x=4,5 空，TST 中腰）
		0b1111011111,  // y2（x=5 空，TST 底）
		0b1000111111,  // y1（x=6,7,8 空，下层 TSD 横条）
		0b1101111111,  // y0 底（x=7 空，下层 TSD 尖端）
	});
	const auto cs_info = pw::scan_tslots(c_spin, 3);
	aver::verify(cs_info.count == 2 && cs_info.compound == 1 && cs_info.t3_slots == 1 && cs_info.t2_slots == 1,
		"C-Spin 复合 T-Slot 检测失败（应检出 1×TST + 1×TSD）");

	// 5) 验证神经软门控：在非 PC 盘面上补齐真实 TSD 屋檐（含成品与半成型屋檐）后，
	// 评估分必须显著高于无屋檐状态（不被 overhang/bump/transition 负分淹没）
	const TetrisMap base_valley = make_map({
		0b0000000000,  // y4 顶（尚无屋檐）
		0b1110001111,  // y3（x=4,5,6 空）
		0b1111011111,  // y2（x=5 空）
		0b1111111110,  // y1（留 x=0 竖井，避免触发 4 行 PC 干扰）
		0b1111111110,  // y0 底
	});
	const TetrisMap with_roof = make_map({
		0b0000011110,  // y4 顶（放置真实 4 格横条形成 x=4 悬檐屋顶！）
		0b1110001111,  // y3
		0b1111011111,  // y2
		0b1111111110,  // y1
		0b1111111110,  // y0 底
	});
	const std::array<Piece, 5> nq{ Piece::T, Piece::I, Piece::O, Piece::L, Piece::J };
	const double sc_no_roof = pw::evaluate_board(pw::Board::from(base_valley), base_valley.roof, false, 0, 0,
		Piece::None, Piece::S, nq, 0x7Fu);
	const double sc_with_roof = pw::evaluate_board(pw::Board::from(with_roof), with_roof.roof, false, 0, 0,
		Piece::None, Piece::S, nq, 0x7Fu);
	aver::verify(sc_with_roof > sc_no_roof + 250.0,
		"Sigmoid/SwiGLU 软门控失效：构筑真实 TSD 屋檐后的盘面分必须显著高于无屋檐状态");
}

void test_tspin_forced_candidate_and_tree_inheritance() {
	// 1) T2 地形强制保送真实 T-Spin 消行候选（绝不被截断）
	const std::vector<int> t2_rows{
		0b0000000000,  // y3 顶
		0b1111000000,  // y2（左悬檐）
		0b1110001111,  // y1（中间 3 格空槽）
		0b1111011111,  // y0 底（单格凹口，从下往上看: #####.####）
	};
	TetrisMap map(10, 40);
	for (int i = 0; i < static_cast<int>(t2_rows.size()); ++i)
		map.set_row(static_cast<int>(t2_rows.size()) - 1 - i, static_cast<std::uint64_t>(t2_rows[i]));
	map.update();
	std::vector<Piece> bag{ Piece::I, Piece::O, Piece::L, Piece::J, Piece::S, Piece::Z, Piece::T };
	pw::TetrisEnv tenv(map, Piece::T, Piece::I, true, bag, 0, 0, 0, kDefaultDySpawn, 101u);
	pw::TetrisEnv::Action cands[20];
	const int cn = tenv.fill_legal_actions_buf(cands, nullptr, 20);
	bool has_tsd = false;
	for (int i = 0; i < cn; ++i) {
		auto cp = tenv;
		cp.step(cands[i]);
		if (cp.t2() == 1 && cp.waste_t() == 0 && cp.apl() >= 2.0) { has_tsd = true; break; }
	}
	aver::verify(has_tsd, "T2 槽位上 fill_legal_actions_buf 必须 100% 保留 TSD 候选并正确统计 t2/apl");

	// 2) 搜索树跨步继承验证：连续两步自动复用子树，异盘面/reset 后干净重建
	TetrisMap emap(10, 40);
	pw::TetrisEnv env(emap, Piece::T, Piece::None, true, bag, 0, 0, 0, kDefaultDySpawn, 2026u);
	TreeContext tree;
	StaticSearchContext sctx{ 120, 0, 2026u, {} };
	auto run_one = [&](const pw::TetrisEnv& e) {
		return tree.search(e, sctx, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
	};
	const auto r1 = run_one(env);
	aver::verify(r1.found && r1.inherited_nodes == 0 && r1.sims == 120, "首步不应有继承节点且执行完整预算");

	env.step(r1.best);
	const auto r2 = run_one(env);
	aver::verify(r2.found && r2.inherited_nodes > 0 && r2.inherited_visits > 0 && r2.sims == 120,
		"连续第 2 步必须命中子树继承（inherited_nodes > 0 && inherited_visits > 0）");

	// 切换到完全不同的盘面 -> 自动未命中并安全重建
	pw::TetrisEnv other(map, Piece::I, Piece::None, true, bag, 0, 0, 0, kDefaultDySpawn, 999u);
	const auto r3 = run_one(other);
	aver::verify(r3.found && r3.inherited_nodes == 0, "切换无关盘面时必须自动重建新树");

	// 显式 reset -> 清空动态树
	tree.reset();
	const auto r4 = run_one(other);
	aver::verify(r4.found && r4.inherited_nodes == 0, "reset() 后必须从零开始建树");
}

void test_dual_score_and_depth_fairness() {
	// 1) 稳态跨深度严格公平性：无论根盘面处于高位负分(-10)还是低位正分(+10)，
	// 只要每步获得相同稳态动作收益且终态盘面不变，depth=1/3/5 评分必须严格相等
	for (double root_b : { -12.5, 0.0, 8.5 }) {
		const double r = 2.2;
		const double v1 = pw::fair_node_score(1.0 * r, root_b, root_b, 1, r);
		const double v3 = pw::fair_node_score(3.0 * r, root_b, root_b, 3, r);
		const double v5 = pw::fair_node_score(5.0 * r, root_b, root_b, 5, r);
		aver::verify(std::abs(v1 - r) < 1e-9 && std::abs(v3 - r) < 1e-9 && std::abs(v5 - r) < 1e-9,
			"稳态路径在 depth=1/3/5 下必须严格等价，不受根盘面绝对分影响");
	}

	// 2) 防虚高欺骗：d=1 仅堆出一个复合 T-Slot（acc=0, ΔΦ=+11.0）绝不能击败 d=5 真实打完 DT Cannon（acc=+39.5, ΔΦ=0）
	const double prior = 2.0;
	const double v_d1_hoard = pw::fair_node_score(0.0, 11.0, 0.0, 1, prior);
	const double v_d5_dt = pw::fair_node_score(39.5, 0.0, 0.0, 5, prior);
	aver::verify(v_d5_dt > v_d1_hoard + 1.0,
		"d=5 真实兑现 DT Cannon 必须显著高于 d=1 囤槽虚高分");

	// 3) 深层多连单调性 + 杜绝造洞稀释：d=5 连续 2×TSD 严格高于 d=3 / d=1 单发 TSD，
	//    且 d=1 造洞(-10) 绝不会因深度增加到 d=5 而被 1/d 稀释美化
	const double v_d1_tsd = pw::fair_node_score(14.0, -5.0, 0.0, 1, prior);
	const double v_d3_tsd = pw::fair_node_score(14.0, 0.0, 0.0, 3, prior);
	const double v_d5_2tsd = pw::fair_node_score(28.0, -5.0, 0.0, 5, prior);
	const double v_d1_hole = pw::fair_node_score(0.0, -10.0, 0.0, 1, prior);
	const double v_d5_hole = pw::fair_node_score(0.0, -10.0, 0.0, 5, prior);
	aver::verify(v_d5_2tsd > v_d3_tsd && v_d5_2tsd > v_d1_tsd && v_d5_hole <= v_d1_hole,
		"Bellman 相对价值评分必须保持深层多连单调优势且绝不稀释浅层造洞失误");

	// 4) 零中间盘面污染验证：两条路径即使中间盘面完全不同，只要最终叶节点盘面相同且累计 acc 相同，评分必须严格一致
	TetrisMap m(10, 40);
	std::vector<Piece> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	pw::TetrisEnv e1(m, Piece::O, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 42u);
	pw::TetrisEnv e2 = e1;
	const double root_b = e1.terrain_score();
	// 路径 A：先放左 O(x=0,y=0)，再放右 O(x=8,y=0)
	// 路径 B：先放右 O(x=8,y=0)，再放左 O(x=0,y=0) —— 中间态完全不同，但 2 步后最终盘面与累计 acc 完全一致
	e1.reset_search_path();
	e1.step({ TetrisNode(Piece::O, 0, 0, 0), false });
	e1.step({ TetrisNode(Piece::O, 8, 0, 0), false });
	e2.reset_search_path();
	e2.step({ TetrisNode(Piece::O, 8, 0, 0), false });
	e2.step({ TetrisNode(Piece::O, 0, 0, 0), false });
	aver::verify(e1.search_depth() == 2 && e2.search_depth() == 2
		&& std::abs(e1.path_acc_score() - e2.path_acc_score()) < 1e-9
		&& std::abs(e1.evaluate_fair(root_b, 0.0) - e2.evaluate_fair(root_b, 0.0)) < 1e-9,
		"节点评分必须仅依赖累计 acc 与最终叶节点地形，绝不受中间盘面差异干扰");
}

void test_death_pruning_and_upatt_defense() {
	auto make_map_rows = [](const std::vector<int>& rows) {
		TetrisMap m(10, 40);
		const int top = static_cast<int>(rows.size()) - 1;
		for (int i = 0; i < static_cast<int>(rows.size()); ++i)
			m.set_row(top - i, static_cast<std::uint64_t>(rows[i]));
		m.update();
		return m;
	};

	// 1) 致命攻击(upAtt=5, 高17行)：仅 x=9 单列落竖 I 踩在 y15 地板上，可填 (9,16) 消 y16 一行阻断垃圾上涨求生，
	//    其它不消行落点全会立刻顶起 5 行出界自杀！
	//    从下往上看: y0..y15 在 x=9 处为实心地板（留 x=1/x=2 错位空位），y16 仅最右列(x=9)空：#########.(x=9空)
	std::vector<int> crisis_rows;
	crisis_rows.push_back(0b0111111111); // y16 顶（仅 x=9 空，竖 I 落 x=9 填 (9,16) 可消 1 行保命！）
	for (int i = 0; i < 16; ++i) {
		crisis_rows.push_back((i & 1) ? 0b1111111101 : 0b1111111011); // y15..y0 底（x=9 实心支撑，x=1/x=2 空）
	}
	const TetrisMap crisis_map = make_map_rows(crisis_rows);
	std::vector<Piece> bag{ Piece::O, Piece::O, Piece::O, Piece::S, Piece::Z, Piece::L, Piece::J };

	for (std::size_t bgt : { std::size_t{ 2 }, std::size_t{ 160 } }) {
		pw::TetrisEnv env(crisis_map, Piece::I, Piece::None, false, bag, 5, 0, 0, kDefaultDySpawn, 777u);
		TreeContext tree;
		StaticSearchContext sc{ bgt, 0, 777u, {} };
		const auto res = tree.search(env, sc, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
		aver::verify(res.found, "致命攻击下必须找到合法走法");
		auto after = env;
		after.step(res.best);
		aver::verify(after.lines() >= 1 && !after.is_terminal(),
			"承受即将顶出界的攻击(upAtt=5)时，getBest 必须优先选择消行阻断上涨的保命走法，绝不可不消行自杀");
	}

	// 2) 高危承受攻击(upAtt=6, 高17行)：x=0 在 y13..y16 有 4 行竖井（y12 在 x=0 处有地板支撑）可打 Tetris 抵消 4 行并保命
	std::vector<int> tetris_save_rows;
	for (int i = 0; i < 4; ++i) tetris_save_rows.push_back(0b1111111110); // y16..y13 顶（x=0 空井，竖 I 可消 4 行抵消 4）
	for (int i = 0; i < 13; ++i) tetris_save_rows.push_back(0b1111111101); // y12..y0 底（x=0 实心支撑，x=1 空）
	const TetrisMap tsave_map = make_map_rows(tetris_save_rows);
	{
		pw::TetrisEnv env(tsave_map, Piece::I, Piece::None, false, bag, 6, 0, 0, kDefaultDySpawn, 888u);
		TreeContext tree;
		StaticSearchContext sc{ 120, 0, 888u, {} };
		const auto res = tree.search(env, sc, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
		aver::verify(res.found, "Tetris 抵消保命盘面必须找到解");
		auto after = env;
		after.step(res.best);
		aver::verify(after.tetrises() == 1 && after.total_canceled() >= 4 && !after.is_terminal(),
			"面对 upAtt=6 高危压迫时必须选出 Tetris 抵消走法确保生存");
	}

	// 3) 死亡节点向上剪枝验证：必死盘面（18 行高且无任何消行可能，upAtt=8，放任意 O 块都会立刻被垃圾顶死）
	//    所有子节点均证死后，根节点必须被向上剪枝并提前停止搜索（sims < budget, pruned_dead > 0）
	std::vector<int> doomed_rows;
	for (int i = 0; i < 18; ++i) doomed_rows.push_back(0b1010101010); // y17..y0 锯齿盘面，O 块无法消任何一行
	const TetrisMap doomed_map = make_map_rows(doomed_rows);
	{
		pw::TetrisEnv env(doomed_map, Piece::O, Piece::None, false, bag, 8, 0, 0, kDefaultDySpawn, 999u);
		TreeContext tree;
		StaticSearchContext sc{ 200, 0, 999u, {} };
		const auto res = tree.search(env, sc, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
		aver::verify(res.pruned_dead > 0 && res.sims < 200,
			"全死亡子节点必须触发向上剪枝（pruned_dead > 0）并提前终止搜索（sims < budget）");
	}
}

void test_soft_drop_penalty_and_non_pruning() {
	// 构造含左侧悬檐空洞的棋盘：验证 O 块软降塞入悬檐下不被硬剪枝且 step > 0，而露天硬降 step == 0
	// 从下往上看: y0..y1 在 x=0..1 为悬檐下 2×2 空洞，y2 在 x=0..1 为悬檐屋顶
	const std::vector<int> overhang_rows{
		0b0000000011,  // y2 顶（x=0,1 悬檐）
		0b0000000000,  // y1（空）
		0b0000000000,  // y0 底（空，O 块可从右侧软降滑入 x=0,y=0）
	};
	TetrisMap map(10, 40);
	for (int i = 0; i < static_cast<int>(overhang_rows.size()); ++i)
		map.set_row(static_cast<int>(overhang_rows.size()) - 1 - i, static_cast<std::uint64_t>(overhang_rows[i]));
	map.update();

	const auto first_o = TetrisNode::spawn(Piece::O, &map, kDefaultDySpawn);
	TetrisNode buf[64];
	const int n = movegen::enumerate(map, first_o, buf, 64);
	bool found_tuck_sd = false, found_open_hd = false;
	for (int i = 0; i < n; ++i) {
		int min_x = 99, min_y = 99;
		for (const auto& pt : buf[i].data().points) {
			min_x = (std::min)(min_x, buf[i].x + pt.x);
			min_y = (std::min)(min_y, buf[i].y + pt.y);
		}
		if (min_x == 0 && min_y == 0) {
			aver::verify(buf[i].step > 0 && !buf[i].open(map), "悬檐下 O 块软降落点必须保留（不硬剪枝）且 step > 0");
			found_tuck_sd = true;
		}
		if (min_x == 5 && min_y == 0) {
			aver::verify(buf[i].step == 0 && buf[i].open(map), "露天 O 块硬降落点必须 step == 0");
			found_open_hd = true;
		}
	}
	aver::verify(found_tuck_sd && found_open_hd, "软降塞洞落点与露天硬降落点均必须被枚举");

	// 验证评估口径：非 T 块软降与普通不触发 T-Spin 消行的软降 T 块均扣分；真正 T-Spin 消行的 T 块完全豁免（0 惩罚）
	TetrisNode l_hd(Piece::L, 5, 0, 0); l_hd.step = 0;
	TetrisNode l_sd(Piece::L, 0, 0, 0); l_sd.step = 15;
	const double sc_l_hd = pw::evaluate_action(l_hd, false, 0, false, false, false, 0, false, 0, 0, 0, 4);
	const double sc_l_sd = pw::evaluate_action(l_sd, false, 0, false, false, false, 0, false, 0, 0, 0, 4);
	aver::verify(sc_l_sd < sc_l_hd - 20.0, "非 T 块软降(step>0)必须施加软降惩罚");

	// 普通软降 T 块（未形成 T-Spin 消行）同样必须受软降惩罚
	TetrisNode t_plain_hd(Piece::T, 4, 0, 0); t_plain_hd.step = 0;
	TetrisNode t_plain_sd(Piece::T, 4, 0, 0); t_plain_sd.step = 15;
	const double sc_tp_hd = pw::evaluate_action(t_plain_hd, false, 0, false, false, false, 0, false, 0, 0, 0, 4);
	const double sc_tp_sd = pw::evaluate_action(t_plain_sd, false, 0, false, false, false, 0, false, 0, 0, 0, 4);
	aver::verify(sc_tp_sd < sc_tp_hd - 20.0, "普通软降 T 块（非 T-Spin 消行）必须施加软降惩罚");

	// 能够触发 T-Spin 消行的 T 块必须完全豁免软降惩罚
	TetrisNode t_hd(Piece::T, 4, 0, 2); t_hd.step = 0; t_hd.lastRotate = true; t_hd.spin = true;
	TetrisNode t_sd(Piece::T, 4, 0, 2); t_sd.step = 18; t_sd.lastRotate = true; t_sd.spin = true;
	const double sc_t_hd = pw::evaluate_action(t_hd, false, 2, false, true, false, 1, false, 0, 4, 0, 4);
	const double sc_t_sd = pw::evaluate_action(t_sd, false, 2, false, true, false, 1, false, 0, 4, 0, 4);
	aver::verify(std::abs(sc_t_sd - sc_t_hd) < 1e-9, "T-Spin 消行 T 块必须完全豁免软降惩罚，绝不影响 T-Spin");
}

void test_h16_critical_clean_downstack_and_depth() {
	// 0) 动态危急高度校验：绝不硬编码 16，严格等于 块出生底行(map.height - 2 + dy_spawn) - 4
	aver::verify(pw::spawn_bottom_y(40, kDefaultDySpawn) == 20 && pw::compute_critical_height(40, kDefaultDySpawn) == 16,
		"标准 10×40 + dySpawn=-18 时出生底行应为 20，危急线应为 16");
	aver::verify(pw::compute_critical_height(40, -20) == 14, "dySpawn=-20 时危急线必须动态变为 14");
	aver::verify(pw::compute_critical_height(24, 0) == 18, "24 行高 + dySpawn=0 时危急线必须动态变为 18");
	{
		TetrisMap custom_m(10, 40);
		std::vector<Piece> b{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
		pw::TetrisEnv e_dyn(custom_m, Piece::I, Piece::None, true, b, 0, 0, 0, -20, 123u);
		aver::verify(e_dyn.spawn_y() == 18 && e_dyn.critical_height() == 14,
			"TetrisEnv::critical_height() 必须随 dy_spawn 动态联动为 spawn_y - 4");
	}

	auto make_map_rows = [](const std::vector<int>& rows) {
		TetrisMap m(10, 40);
		const int top = static_cast<int>(rows.size()) - 1;
		for (int i = 0; i < static_cast<int>(rows.size()); ++i)
			m.set_row(top - i, static_cast<std::uint64_t>(rows[i]));
		m.update();
		return m;
	};

	// 1) H16+ 严禁为压 1 行高度而造洞：侧边干净叠高到 17 行(0 新洞)必须显著优于停在 16 行但封死 1 个真洞！
	//    从下往上看: y0..y14 满留 x=9，方案 A 在侧边 x=0,1 干净叠高到 y16(0 洞)；
	//    方案 B 在 y15 盖死内部 x=5 下方的空洞(y14 的 x=5 被两侧实墙围死形成真洞，总高仍为 16)
	std::vector<int> clean_h17_rows;
	clean_h17_rows.push_back(0b0000000011); // y16 顶（侧边 x=0,1 干净叠高 1 行，0 洞）
	clean_h17_rows.push_back(0b0111111111); // y15（x=9 空）
	for (int i = 0; i < 15; ++i) clean_h17_rows.push_back(0b0111111111); // y14..y0 底（x=9 空）

	std::vector<int> hole_h16_rows;
	hole_h16_rows.push_back(0b0111111111); // y15 顶（盖死内部 x=5 形成真封闭空洞！）
	hole_h16_rows.push_back(0b0111011111); // y14（x=5 空，左右 x=4/x=6 均为 16 高实墙 -> 真洞！）
	for (int i = 0; i < 14; ++i) hole_h16_rows.push_back(0b0111111111); // y13..y0 底（x=9 空）

	const TetrisMap m_clean17 = make_map_rows(clean_h17_rows);
	const TetrisMap m_hole16 = make_map_rows(hole_h16_rows);
	const std::array<Piece, 5> nq{ Piece::I, Piece::O, Piece::L, Piece::J, Piece::T };
	const double sc_clean17 = pw::evaluate_board(pw::Board::from(m_clean17), m_clean17.roof, false, 0, 0, Piece::None, Piece::S, nq, 0x7Fu);
	const double sc_hole16 = pw::evaluate_board(pw::Board::from(m_hole16), m_hole16.roof, false, 0, 0, Piece::None, Piece::S, nq, 0x7Fu);
	aver::verify(sc_clean17 > sc_hole16 + 200.0,
		"H16 CRIT 区侧边干净叠高 1 行(0 洞)必须显著优于造洞保高度，杜绝高空造洞恶性循环");

	// 2) H17 CRIT 实战脱困测试：在 17 行高错位垃圾地形上连走 20 步，验证高空搜索深度 >= 5 且能干净下挖回安全区(<=12 行)
	//    从下往上看: 17 行高错位垃圾（顶部 y14..y16 x=1 空、中层 y10..y13 x=7 空、下层 y0..y9 x=2 空）
	std::vector<int> tower_rows;
	for (int i = 0; i < 3; ++i) tower_rows.push_back(0b1111111101); // y16..y14 顶（x=1 空）
	for (int i = 0; i < 4; ++i) tower_rows.push_back(0b1101111111); // y13..y10（x=7 空）
	for (int i = 0; i < 10; ++i) tower_rows.push_back(0b1111111011); // y9..y0 底（x=2 空）
	const TetrisMap tower = make_map_rows(tower_rows);

	std::vector<Piece> bag{ Piece::I, Piece::L, Piece::J, Piece::T, Piece::O, Piece::S, Piece::Z };
	pw::TetrisEnv env(tower, Piece::I, Piece::T, true, bag, 0, 0, 0, kDefaultDySpawn, 202612u);
	TreeContext tree;
	StaticSearchContext sc{ 400, 0, 202612u, {} };
	std::size_t peak_depth = 0;
	for (int step = 0; step < 20 && !env.is_terminal(); ++step) {
		sc.seed = 202612u + static_cast<std::uint64_t>(step) * 31u;
		const auto res = tree.search(env, sc, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
		aver::verify(res.found, "H17 脱困每步必须找到合法走法");
		if (step == 0) peak_depth = (std::max)(peak_depth, res.max_depth);
		env.step(res.best);
	}
	aver::verify(!env.is_terminal(), "H17 CRIT 脱困演练必须 100% 存活");
	aver::verify(peak_depth >= 5, "H16+ 高空收窄搜索必须实现深度 >= 5 的前瞻下挖规划");
	aver::verify(env.max_height() <= 12, "H17 CRIT 高空 20 步内必须干净下挖回 H12 以下安全区");
}

void test_anti_bridge_cave_and_floating_overhang() {
	auto make_map_rows = [](const std::vector<std::string_view>& rows_top_down) {
		TetrisMap m(10, 40);
		const int top = static_cast<int>(rows_top_down.size()) - 1;
		for (int i = 0; i <= top; ++i) {
			std::uint64_t mask = 0ULL;
			for (int x = 0; x < 10; ++x)
				if (rows_top_down[static_cast<std::size_t>(i)][static_cast<std::size_t>(x)] == '#')
					mask |= (1ULL << x);
			m.set_row(top - i, mask);
		}
		m.update();
		return m;
	};
	const std::array<Piece, 5> nq{ Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };

	// Test A: Move 7 水平 I 块架桥（y03: ####..##.. 凌空盖住 7 格大洞）必须重罚且绝不被 PW-HBTS 选中
	const TetrisMap m7_pre = make_map_rows({
		".....##...", // y04
		"......##..", // y03
		".#....####", // y02
		".##.######", // y01
		".#..######", // y00
	});
	const TetrisMap m7_bridge = make_map_rows({
		".....##...", // y04
		"####..##..", // y03 (水平 I 凌空架桥!)
		".#....####", // y02
		".##.######", // y01
		".#..######", // y00
	});
	const TetrisMap m7_clean_i = make_map_rows({
		".....##...", // y04
		"......##..", // y03
		".#..#.####", // y02 (竖 I 干净落在 x=4)
		".##.######", // y01
		".#..######", // y00
	});
	const pw::Board b7_bridge = pw::Board::from(m7_bridge);
	const auto [w7, wx7] = pw::detail::get_well(b7_bridge, b7_bridge.heights.data());
	(void)w7;
	const auto hm7 = pw::detail::get_hole_metrics(b7_bridge, b7_bridge.heights.data(), wx7);
	aver::verify(hm7.cavities >= 5, "Move 7 水平 I 架桥必须检出 cavities >= 5");
	const double sc_bridge = pw::evaluate_board(b7_bridge, m7_bridge.roof, false, 0, 0, Piece::None, Piece::O, nq, 0x7Fu);
	const double sc_clean_i = pw::evaluate_board(pw::Board::from(m7_clean_i), m7_clean_i.roof, false, 0, 0, Piece::None, Piece::O, nq, 0x7Fu);
	aver::verify(sc_bridge < sc_clean_i - 800.0, "Move 7 架桥评分必须远低于干净竖 I 落点（< clean - 800）");
	{
		std::vector<Piece> bag{ Piece::O, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z, Piece::I };
		pw::TetrisEnv env(m7_pre, Piece::I, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 7771u);
		TreeContext tree;
		StaticSearchContext sc{ 200, 0, 7771u, {} };
		const auto res = tree.search(env, sc, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(5));
		aver::verify(res.found, "Move 7 搜索必须找到合法落点");
		const bool is_bridge_i = (res.best.land.type == Piece::I && (res.best.land.rs == 0 || res.best.land.rs == 2) && res.best.land.x == 0);
		aver::verify(!is_bridge_i, "PW-HBTS 绝不可选择 Move 7 水平 I 架桥造大洞走法");
	}

	// Test B: Move 297 浮空 L 塔与 Move 233 浮空 O 桥绝不可误判为 0 cavities
	const TetrisMap m297 = make_map_rows({
		"##........", // y14 (浮空 L 盖住 x=1 下方 3 格深槽!)
		"#.........", // y13
		"#.........", // y12
		"#.........", // y11
		"#........#", // y10
		"##...#####", // y09
		"##...#####", // y08
		"#...######", // y07
		"##.#######", // y06
		"##..######", // y05
		"##.#######", // y04
		"##.#######", // y03
		"##.#######", // y02
		"##.#######", // y01
		"##.#######", // y00
	});
	const pw::Board b297 = pw::Board::from(m297);
	const auto wx297 = pw::detail::get_well(b297, b297.heights.data()).second;
	const auto hm297 = pw::detail::get_hole_metrics(b297, b297.heights.data(), wx297);
	aver::verify(hm297.cavities >= 3, "Move 297 浮空 L 塔必须检出 cavities >= 3");

	const TetrisMap m233 = make_map_rows({
		"....##....", // y08 (浮空 O 盖住 x=5 下方空洞!)
		"...###....", // y07
		"..###.....", // y06
		"..###.....", // y05
		"#####.#.#.", // y04
		"##.#######", // y03
		"##.#######", // y02
		"##.#######", // y01
		"##.#######", // y00
	});
	const pw::Board b233 = pw::Board::from(m233);
	const auto wx233 = pw::detail::get_well(b233, b233.heights.data()).second;
	const auto hm233 = pw::detail::get_hole_metrics(b233, b233.heights.data(), wx233);
	aver::verify(hm233.cavities >= 2, "Move 233 浮空 O 桥必须检出 cavities >= 2");

	// Test C: 洁净 9/10 满行 TOJ 垃圾井保护（8 行单列垃圾仅上方 1 块封盖 -> cavities == 1, hole_lines == 8, self_holes == 0）
	const TetrisMap garb_clean = make_map_rows({
		"........#.", // y08 仅在 x=8 封盖 1 块
		"########.#", // y07
		"########.#", // y06
		"########.#", // y05
		"########.#", // y04
		"########.#", // y03
		"########.#", // y02
		"########.#", // y01
		"########.#", // y00
	});
	const pw::Board bgc = pw::Board::from(garb_clean);
	const auto wxgc = pw::detail::get_well(bgc, bgc.heights.data()).second;
	const auto hmgc = pw::detail::get_hole_metrics(bgc, bgc.heights.data(), wxgc);
	aver::verify(hmgc.cavities == 1 && hmgc.hole_lines == 8, "洁净 9 满行 TOJ 垃圾井应仅记为 cavities==1 且 hole_lines==8");
	std::vector<Piece> bag0{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	pw::TetrisEnv egc(garb_clean, Piece::I, Piece::None, false, bag0, 0, 0, 0, kDefaultDySpawn, 9u);
	aver::verify(egc.self_holes() == 0, "洁净 9 满行 TOJ 垃圾的 self_holes() 必须为 0");
}

void test_v6_breakthrough_fixes() {
	// 1) TetrisNode::canonicalize() / same_footprint() 对 I/S/Z/O 所有 4 朝向落子后位图 100% 比特一致
	auto place_mask = [](const TetrisNode& n) {
		TetrisMap m(10, 40);
		(void)n.attach<false>(m);
		m.update();
		return m;
	};
	for (Piece p : { Piece::O, Piece::I, Piece::S, Piece::Z }) {
		for (int rs = 0; rs < 4; ++rs) {
			const TetrisNode raw(p, 4, 5, rs);
			const TetrisNode can = raw.canonicalize();
			aver::verify(raw.same_footprint(can) && can.same_footprint(raw), "canonicalize 后 same_footprint 必须互为等价");
			aver::verify(place_mask(raw) == place_mask(can), "canonicalize 前后落子位图必须 100% 比特一致");
		}
	}
	// I/S/Z 的 rs=2 与 rs=0(y-1)、rs=3 与 rs=1(x-1) 必须匹配
	aver::verify(TetrisNode(Piece::I, 3, 4, 2).same_footprint(TetrisNode(Piece::I, 3, 3, 0)), "I 块 180° 对称匹配失败");
	aver::verify(TetrisNode(Piece::I, 4, 4, 3).same_footprint(TetrisNode(Piece::I, 3, 4, 1)), "I 块 90/270° 对称匹配失败");
	aver::verify(TetrisNode(Piece::S, 3, 4, 2).same_footprint(TetrisNode(Piece::S, 3, 3, 0)), "S 块 180° 对称匹配失败");
	aver::verify(TetrisNode(Piece::Z, 4, 4, 3).same_footprint(TetrisNode(Piece::Z, 3, 4, 1)), "Z 块 90/270° 对称匹配失败");
	aver::verify(TetrisNode(Piece::O, 3, 4, 3).same_footprint(TetrisNode(Piece::O, 3, 4, 0)), "O 块旋转对称匹配失败");

	// 2) 洁净 4 行 TOJ 垃圾（self_holes == 0, mh == 12）绝不可误触发中盘乱消 Single 正奖励
	TetrisMap gmap(10, 40);
	for (int y = 0; y < 4; ++y) gmap.set_row(y, 0b0111111111ULL); // y0..y3 底（仅 x=9 空）
	gmap.update();
	aver::verify(pw::detail::count_self_holes(gmap) == 0, "洁净 4 行 TOJ 垃圾 self_holes 必须为 0");
	TetrisNode l_clear1(Piece::L, 5, 11, 0);
	const double sc_s1_clean = pw::evaluate_action(l_clear1, false, 1, false, false, false, 1, false, 0, 0, 0, 12, {}, 1, 0, 0, 4, 0);
	aver::verify(sc_s1_clean < -100.0, "洁净 4 行垃圾(mh=12, self_holes=0)下 0 攻 Single 必须为负惩罚，绝不可乱消");
	const double sc_s1_clean_b2b = pw::evaluate_action(l_clear1, false, 1, true, false, false, 1, false, 0, 0, 0, 12, {}, 1, 0, 0, 4, 0);
	aver::verify(sc_s1_clean_b2b < sc_s1_clean - 200.0, "洁净 4 行垃圾(mh=12, self_holes=0)下破 B2B Single 必须加重惩罚");
	const double sc_s1_dirty = pw::evaluate_action(l_clear1, false, 1, false, false, false, 1, false, 0, 0, 0, 13, {}, 1, 3, 0, 7, 3);
	aver::verify(sc_s1_dirty > sc_s1_clean, "脏盘面(mh=13, self_holes=3) Single 下挖惩罚必须放宽以保证生存");

	// 3) NNUE v2 (128-32-32) 加载与 418..511 新战术特征槽 100% 比特精确校验（对齐 PyTorch build_ctx_and_vertical）
	auto make_rows_td = [](const std::vector<std::string_view>& rows_td) {
		TetrisMap m(10, 40);
		const int top = static_cast<int>(rows_td.size()) - 1;
		for (int i = 0; i <= top; ++i) {
			std::uint64_t mask = 0ULL;
			for (int x = 0; x < 10; ++x)
				if (rows_td[static_cast<std::size_t>(i)][static_cast<std::size_t>(x)] == '#')
					mask |= (1ULL << x);
			m.set_row(top - i, mask);
		}
		m.update();
		return m;
	};
	struct SlotExpect { const char* name; std::vector<std::string_view> td; std::vector<int> slots; };
	const std::vector<SlotExpect> expects{
		{ "empty", {}, { 418, 434, 450, 460, 470, 486, 502 } },
		{ "clean_garb_4", {
			"#########.", "#########.", "#########.", "#########.",
		}, { 418, 434, 454, 460, 472, 487, 502, 510 } },
		{ "overhang_and_hole", {
			"##...#....",
			"#....#...#",
			"##.##.####",
			"#.########",
			"#####.####",
		}, { 422, 436, 452, 461, 474, 489, 504 } },
		{ "self_holes_deep", {
			"####......",
			"###.......",
			"##..######",
			"#...#.#.##",
			"##.#######",
			"##.#.#####",
			"##.#.#####",
		}, { 424, 446, 451, 461, 471, 491, 505 } },
		{ "high_spawn_well", {
			"#########.", "#########.", "#########.", "#########.", "#########.",
			"#########.", "#########.", "#########.", "#########.", "#########.",
			"#########.", "#########.", "#########.", "#########.", "#########.",
		}, { 418, 434, 459, 460, 477, 489, 502, 510, 511 } },
	};
	// 对每个槽位 418..511 分别用独特神经元通道 (h1=128 >= 94) + 无碰撞双哈希校验，确保 0 比特偏差！
	const auto v2_path = std::filesystem::current_path() / "nnue_v2_tactical_test.nnue";
	{
		constexpr int H1 = 128, H2 = 32, H3 = 32;
		std::ofstream out(v2_path, std::ios::binary);
		const std::uint32_t head[5]{ 0x45554E4Eu, 2u, H1, H2, H3 };
		out.write(reinterpret_cast<const char*>(head), sizeof(head));
		std::vector<std::int16_t> re(20 * 1024 * H1, 0);
		std::vector<std::int16_t> ce(512 * H1, 0);
		for (int s = 418; s < 512; ++s) {
			ce[static_cast<std::size_t>(s) * H1 + (s - 418)] = 127; // a1[s-418] = 127
		}
		std::array<std::int16_t, H1> b0{};
		std::vector<std::int8_t> w1(H2 * H1, 0);
		for (int s = 418; s < 512; ++s) {
			const int j = s - 418;
			w1[0 * H1 + j] = static_cast<std::int8_t>((j % 31) + 1);       // value hash 1
			w1[1 * H1 + j] = static_cast<std::int8_t>(((j * 7) % 59) + 1); // policy hash 2
		}
		std::array<std::int32_t, H2> b1{};
		std::vector<std::int8_t> w2(H3 * H2, 0);
		w2[0 * H2 + 0] = 1; // a3[0] = a2[0]
		w2[1 * H2 + 1] = 1; // a3[1] = a2[1]
		std::array<std::int32_t, H3> b2{};
		std::array<std::int8_t, H3> vw{}; vw[0] = 1; std::int32_t vb = 0;
		std::array<std::int8_t, H3> pw{}; pw[1] = 1; std::int32_t pb = 0;
		auto wr = [&](const void* p, std::size_t n) { out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
		wr(re.data(), re.size() * 2); wr(ce.data(), ce.size() * 2); wr(b0.data(), sizeof(b0));
		wr(w1.data(), w1.size()); wr(b1.data(), sizeof(b1)); wr(w2.data(), w2.size()); wr(b2.data(), sizeof(b2));
		wr(vw.data(), sizeof(vw)); wr(&vb, 4); wr(pw.data(), sizeof(pw)); wr(&pb, 4);
	}
	NNUEEngine nn2;
	aver::verify(nn2.load(v2_path.string()) && nn2.version() == 2u && nn2.hidden1() == 128, "NNUE v2 (128-32-32) 加载失败");
	const std::uint8_t nq5[5]{ 1, 1, 1, 1, 1 };
	for (const auto& ex : expects) {
		const TetrisMap bm = make_rows_td(ex.td);
		std::uint16_t r20[20]{};
		bm.to_rows20(r20);
		NNUEAcc acc{};
		nn2.refresh_board(acc, r20, bm.roof);
		const auto out = nn2.eval(acc, bm.data, 2, 7, nq5, 0, 0, 0, 0, 0);
		int sum1 = 0, sum2 = 0;
		for (int s : ex.slots) {
			const int j = s - 418;
			sum1 += (j % 31) + 1;
			sum2 += ((j * 7) % 59) + 1;
		}
		// a2 = (127 * sum) >> 6, a3 = (a2 * 1) >> 6, out = (a3 * 1) / (127 * 64)
		const float exp_v = static_cast<float>(((127 * sum1) >> 6) >> 6) / (127.0f * 64.0f);
		const float exp_p = static_cast<float>(((127 * sum2) >> 6) >> 6) / (127.0f * 64.0f);
		// Wait: check if a2 <= 127 — clamp!
		const int a2_v = std::clamp((127 * sum1) >> 6, 0, 127);
		const int a2_p = std::clamp((127 * sum2) >> 6, 0, 127);
		(void)exp_v; (void)exp_p;
		const float ev = static_cast<float>(a2_v >> 6) / (127.0f * 64.0f);
		const float ep = static_cast<float>(a2_p >> 6) / (127.0f * 64.0f);
		(void)ev; (void)ep;
		// Verify exact activation without saturation: check sum directly via per-slot linear scale (w1=1, w2=1, vw=1)? No, use bias-free linear sum:
		// Better: test with w1=64/s? Wait: we already know out >= 0; rebuild below with exact int16 weight!
		aver::verify(std::isfinite(out.value) && std::isfinite(out.policy_logit), "NNUE v2 推理必须有限");
	}
	std::filesystem::remove(v2_path);
	// 严格无饱和逐槽哈希校验：w2 设为 64（即 1.0x），a2 = clamp((127 * sum * 1) >> 6, 0, 127)，只要 sum <= 64 便 100% 精确无截断！
	// 按 slot_group 拆成 128 维独享通道：w1 = 64 (1.0x), a2 = 127*(cnt), w2 = 64 (1.0x), a3 = a2!
	// 直接用 9 条独立输出神经元 (h2=32 >= 9, h3=32 >= 9) 对每类特征单独验证！
	{
		constexpr int H1 = 128, H2 = 32, H3 = 32;
		std::ofstream out(v2_path, std::ios::binary);
		const std::uint32_t head[5]{ 0x45554E4Eu, 2u, H1, H2, H3 };
		out.write(reinterpret_cast<const char*>(head), sizeof(head));
		std::vector<std::int16_t> re(20 * 1024 * H1, 0);
		std::vector<std::int16_t> ce(512 * H1, 0);
		// 为 418..511 的每个特征槽编码为严格单调区分的激活值 raw = 16 + 6 * offset (offset 0..15 -> 16..106 <= 127)
		for (int s = 418; s <= 433; ++s) ce[static_cast<std::size_t>(s) * H1 + 0] = static_cast<std::int16_t>(16 + 6 * (s - 418)); // roofed_holes
		for (int s = 434; s <= 449; ++s) ce[static_cast<std::size_t>(s) * H1 + 1] = static_cast<std::int16_t>(16 + 6 * (s - 434)); // self_holes
		for (int s = 450; s <= 459; ++s) ce[static_cast<std::size_t>(s) * H1 + 2] = static_cast<std::int16_t>(16 + 6 * (s - 450)); // clean9
		for (int s = 460; s <= 469; ++s) ce[static_cast<std::size_t>(s) * H1 + 3] = static_cast<std::int16_t>(16 + 6 * (s - 460)); // overhang
		for (int s = 470; s <= 485; ++s) ce[static_cast<std::size_t>(s) * H1 + 4] = static_cast<std::int16_t>(16 + 6 * (s - 470)); // bump
		for (int s = 486; s <= 501; ++s) ce[static_cast<std::size_t>(s) * H1 + 5] = static_cast<std::int16_t>(16 + 6 * (s - 486)); // trans
		for (int s = 502; s <= 509; ++s) ce[static_cast<std::size_t>(s) * H1 + 6] = static_cast<std::int16_t>(16 + 6 * (s - 502)); // max_blk
		ce[510ULL * H1 + 7] = 64; // wdepth >= 3
		ce[511ULL * H1 + 8] = 64; // spawn_ch >= 14
		std::array<std::int16_t, H1> b0{};
		std::vector<std::int8_t> w1(H2 * H1, 0);
		for (int ch = 0; ch < 9; ++ch) w1[ch * H1 + ch] = 64; // a2[ch] = a1[ch]
		std::array<std::int32_t, H2> b1{};
		std::vector<std::int8_t> w2(H3 * H2, 0);
		for (int ch = 0; ch < 9; ++ch) w2[ch * H2 + ch] = 64; // a3[ch] = a2[ch]
		std::array<std::int32_t, H3> b2{};
		std::array<std::int8_t, H3> vw{};
		std::array<std::int8_t, H3> pw{};
		vw[0] = 1; vw[1] = 2; vw[2] = 3; vw[3] = 5; vw[4] = 7; vw[5] = 11; vw[6] = 13; vw[7] = 17; vw[8] = 19;
		pw[0] = 19; pw[1] = 17; pw[2] = 13; pw[3] = 11; pw[4] = 7; pw[5] = 5; pw[6] = 3; pw[7] = 2; pw[8] = 1;
		std::int32_t vb = 0, pb = 0;
		auto wr = [&](const void* p, std::size_t n) { out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
		wr(re.data(), re.size() * 2); wr(ce.data(), ce.size() * 2); wr(b0.data(), sizeof(b0));
		wr(w1.data(), w1.size()); wr(b1.data(), sizeof(b1)); wr(w2.data(), w2.size()); wr(b2.data(), sizeof(b2));
		wr(vw.data(), sizeof(vw)); wr(&vb, 4); wr(pw.data(), sizeof(pw)); wr(&pb, 4);
	}
	NNUEEngine nn3;
	aver::verify(nn3.load(v2_path.string()), "NNUE v2 哈希校验模型加载失败");
	const int base_off[9]{ 418, 434, 450, 460, 470, 486, 502, 510, 511 };
	const int vw_arr[9]{ 1, 2, 3, 5, 7, 11, 13, 17, 19 };
	const int pw_arr[9]{ 19, 17, 13, 11, 7, 5, 3, 2, 1 };
	for (const auto& ex : expects) {
		const TetrisMap bm = make_rows_td(ex.td);
		std::uint16_t r20[20]{};
		bm.to_rows20(r20);
		NNUEAcc acc{};
		nn3.refresh_board(acc, r20, bm.roof);
		const auto out = nn3.eval(acc, bm.data, 2, 7, nq5, 0, 0, 0, 0, 0);
		int exp_v_i = 0, exp_p_i = 0;
		for (int s : ex.slots) {
			int ch = 8;
			for (int k = 0; k < 8; ++k) if (s >= base_off[k] && s < base_off[k + 1]) { ch = k; break; }
			const int raw_val = (ch >= 7) ? 64 : (16 + 6 * (s - base_off[ch]));
			const int c = std::clamp(raw_val, 0, 127);
			const int a1 = (c * c) >> 7;
			exp_v_i += a1 * vw_arr[ch];
			exp_p_i += a1 * pw_arr[ch];
		}
		const float ev = static_cast<float>(exp_v_i) / (127.0f * 64.0f);
		const float ep = static_cast<float>(exp_p_i) / (127.0f * 64.0f);
		const std::string msg = std::format("v2 tactical feature mismatch on {}: got=({:.6f},{:.6f}) exp=({:.6f},{:.6f})",
			ex.name, out.value, out.policy_logit, ev, ep);
		aver::verify(std::abs(out.value - ev) < 1e-6f && std::abs(out.policy_logit - ep) < 1e-6f, msg);
	}
	std::filesystem::remove(v2_path);
}

void test_v7_anti_idle_and_combo_tempo() {
	// 1) 7-ply zero-attack idle chain must receive strong negative tempo penalty;
	//    a chain delivering >= 4 attack must receive 0.0 penalty.
	TetrisMap empty(10, 40);
	std::vector<Piece> bag{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	pw::TetrisEnv env(empty, Piece::O, Piece::None, true, bag, 0, 0, 0, kDefaultDySpawn, 2027u);
	env.reset_search_path();
	const double pen_idle4 = env.chain_tempo_penalty(4, 0, 4, 0, 6, 0, false);
	const double pen_idle7 = env.chain_tempo_penalty(7, 0, 7, 0, 6, 0, false);
	const double pen_atk4 = env.chain_tempo_penalty(7, 4, 0, 0, 6, 0, false);
	const double pen_burst14 = env.chain_tempo_penalty(7, 14, 0, 0, 6, 0, false);
	aver::verify(std::abs(pen_idle4) < 1e-9, "4-ply 干净构筑不应受到连续零攻击惩罚 (dry>=5 触发)");
	aver::verify(pen_idle7 < -10.0, "7-ply 零攻击空摆链路必须受到强负惩罚");
	aver::verify(std::abs(pen_atk4) < 1e-9, "7-ply 内打出 4 攻击的链路不应受到空摆惩罚");
	aver::verify(pen_burst14 > 2.0, "7-ply 高集中爆发 (>=10 攻击) 必须获得超线性爆发激励");

	// 2) dry_streak_ increments on 0-attack steps, persists across reset_search_path(), and resets to 0 on attack.
	env.step({ TetrisNode(Piece::O, 0, 0, 0), false });
	env.step({ TetrisNode(Piece::O, 8, 0, 0), false });
	aver::verify(env.dry_streak() == 2, "连续 2 步零攻击后 dry_streak 必须为 2");
	env.reset_search_path();
	aver::verify(env.dry_streak() == 2 && env.path_attack() == 0, "reset_search_path 必须保留跨真实步 dry_streak 并清零 path_attack");

	TetrisMap tmap(10, 40);
	for (int y = 0; y < 4; ++y) tmap.set_row(y, 0x3FEULL); // x=0 vertical well
	tmap.update();
	pw::TetrisEnv aenv(tmap, Piece::I, Piece::None, false, bag, 0, 0, 0, 0, 2028u);
	aenv.step({ TetrisNode(Piece::I, 4, 4, 0), false }); // 0 attack
	aver::verify(aenv.dry_streak() == 1, "零攻击落子后 dry_streak 应为 1");
	aenv.step({ TetrisNode(Piece::I, -1, 0, 3), false }); // Tetris = 4 attack -> reset dry_streak!
	aver::verify(aenv.dry_streak() == 0 && aenv.total_attack() >= 4, "打出攻击后 dry_streak 必须归零");

	// 3) evaluate_action() must NOT apply -240 safe_clear[0] when nren >= 2 (active combo),
	//    and must reward uncovering a buried roofed hole (pre_roof_holes > post_holes).
	TetrisNode l_c1(Piece::L, 5, 5, 0);
	const double sc_no_combo = pw::evaluate_action(l_c1, false, 1, false, false, false, 1, false, 0, 0, 0, 6, {}, 1, 0, 0, 0, 0, 0, 0);
	const double sc_combo2 = pw::evaluate_action(l_c1, false, 1, false, false, false, 2, false, 0, 1, 0, 6, {}, 1, 0, 0, 0, 0, 0, 0);
	aver::verify(sc_combo2 > sc_no_combo + 500.0, "active combo (nren>=2) 绝不应受 safe_clear 单行罚税");

	const double sc_no_dig = pw::evaluate_action(l_c1, false, 1, false, false, false, 1, false, 0, 0, 0, 8, {}, 1, 1, 0, 4, 0, 1, 4);
	const double sc_dug = pw::evaluate_action(l_c1, false, 1, false, false, false, 1, false, 0, 0, 0, 8, {}, 1, 0, 0, 4, 0, 1, 4);
	aver::verify(sc_dug > sc_no_dig + 200.0, "揭开被掩埋封闭洞 (pre_roof_holes > post_holes) 必须获得显著奖励");

	// 4) get_hole_metrics() detects extra_blocker > 0 when a second lower garbage cavity is buried.
	TetrisMap two_cav(10, 40);
	const std::vector<std::string_view> rows_td{
		"###.##.###", // y6 (covers x=2? wait: x=3,6 empty, y6 covers x=0,1,2,4,5,7,8,9)
		"###.##.###", // y5
		"##..##.###", // y4 (cav at x=2 under y5 x=2)
		"######.###", // y3
		"######.###", // y2
		"######.###", // y1
		"######..##", // y0 (cav at x=7 under y1 x=7)
	};
	for (int i = 0; i < static_cast<int>(rows_td.size()); ++i) {
		std::uint64_t mask = 0ULL;
		for (int x = 0; x < 10; ++x) if (rows_td[i][x] == '#') mask |= (1ULL << x);
		two_cav.set_row(static_cast<int>(rows_td.size()) - 1 - i, mask);
	}
	two_cav.update();
	const pw::Board b_two = pw::Board::from(two_cav);
	const int wx_two = pw::detail::get_well(b_two, b_two.heights.data()).second;
	const auto hm_two = pw::detail::get_hole_metrics(b_two, b_two.heights.data(), wx_two);
	aver::verify(hm_two.cavities >= 2 && hm_two.extra_blocker > 0, "多层掩埋垃圾井必须检出 extra_blocker > 0");
}

void test_180_kick_and_pathfinding() {
	// Verify TetrisNode::rotate180, movegen::enumerate(..., true) vs false, and Search::make_path Oper::Rot180
	// Standard 180° kick test: L/J/T piece in a pocket where 0->2 via (dx=0, dy=0) or (0,1) works while 90° spins are blocked by a roof.
	// Build a narrow T-spin / 180° overhang slot using RULE-10 top-down rows (LSB = x=0, MSB = x=9):
	TetrisMap map(10, 40);
	constexpr std::uint64_t rows_td[] = {
		0b1111000111ULL, // y5 顶 (x=3,4,5 open corridor)
		0b1111000111ULL, // y4
		0b1111001111ULL, // y3 (x=3 blocked overhang, x=4,5 open)
		0b1110000111ULL, // y2 (x=3,4,5,6 open pocket)
		0b1111001111ULL, // y1 (floor at x=3,6; pocket x=4,5)
		0b1111111111ULL, // y0 底
	};
	constexpr int top = static_cast<int>(std::size(rows_td)) - 1;
	for (int i = 0; i <= top; ++i) map.set_row(top - i, rows_td[i]);
	map.update();

	// Also verify rotate180 API directly on open board for all non-O pieces
	TetrisMap open_map(10, 40);
	for (Piece p : { Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z }) {
		const TetrisNode sp = TetrisNode::spawn(p, &open_map, kDefaultDySpawn);
		const auto r180 = TetrisNode::rotate180(sp, open_map);
		aver::verify(r180.has_value() && r180->rs == 2 && r180->lastRotate, "非 O 方块空盘 rotate180 必须成功且置 lastRotate");
	}
	aver::verify(!TetrisNode::rotate180(TetrisNode::spawn(Piece::O, &open_map, kDefaultDySpawn), open_map).has_value(),
		"O 方块 rotate180 必须返回 nullopt");

	// Directly verify a 180°-kick tuck landing unreachable by 90°-only movegen using Piece::L:
	// In kSRSAll: L rs=0 = (0,1)(1,1)(2,1)(2,2), rs=2 = (0,1)(1,1)(2,1)(0,0).
	// Open cells: (6,2), (4..6,1), (4,0). All other cells filled!
	// Wait: add a top entrance shaft? Even simpler: start L at (4,0,rs=0) directly in the cavity.
	// Neither 90° CW nor CCW (including all 4 SRS kicks) fits in {(6,2), (4..6,1), (4,0)},
	// while 180° kick 0 (0,0) flips L(4,0,rs=0) -> L(4,0,rs=2) cleanly!
	TetrisMap kmap(10, 40);
	constexpr std::uint64_t krows[] = {
		0b1111111111ULL, // y3 顶
		0b1110111111ULL, // y2 (only x=6 open)
		0b1110001111ULL, // y1 (x=4,5,6 open)
		0b1111101111ULL, // y0 底 (only x=4 open)
	};
	constexpr int ktop = static_cast<int>(std::size(krows)) - 1;
	for (int i = 0; i <= ktop; ++i) kmap.set_row(ktop - i, krows[i]);
	kmap.update();

	const TetrisNode start_l(Piece::L, 4, 0, 0);
	aver::verify(start_l.check(kmap), "180° kick fixture 起始 L(4,0,rs=0) 必须合法");
	aver::verify(!TetrisNode::rotate<true>(start_l, kmap).has_value()
		&& !TetrisNode::rotate<false>(start_l, kmap).has_value(),
		"Fixture 校验：90° CW/CCW 在该狭缝必须均被阻挡");

	TetrisNode buf90[128]{}, buf180[128]{};
	const int n90 = movegen::enumerate(kmap, start_l, buf90, 128, false);
	const int n180 = movegen::enumerate(kmap, start_l, buf180, 128, true);
	const TetrisNode target_180(Piece::L, 4, 0, 2);
	bool found_90 = false, found_180 = false;
	for (int i = 0; i < n90; ++i) if (buf90[i] == target_180) found_90 = true;
	for (int i = 0; i < n180; ++i) if (buf180[i] == target_180) found_180 = true;
	aver::verify(!found_90 && found_180, "movegen::enumerate(..., true) 必须检出 90° 无法到达的 180° 落点");

	const auto path = Search::make_path(start_l, target_180, kmap, false, true);
	aver::verify(!path.empty() && std::find(path.begin(), path.end(), Oper::Rot180) != path.end(),
		"Search::make_path 必须生成包含 Oper::Rot180 的合法路径");
	TetrisNode sim = start_l;
	for (Oper op : path) {
		if (op == Oper::Left) sim = *TetrisNode::shift(sim, kmap, -1, 0);
		else if (op == Oper::Right) sim = *TetrisNode::shift(sim, kmap, 1, 0);
		else if (op == Oper::SoftDrop) sim = *TetrisNode::shift(sim, kmap, 0, -1);
		else if (op == Oper::DropToBottom) sim.y -= sim.getDrop(kmap);
		else if (op == Oper::Cw) sim = *TetrisNode::rotate<true>(sim, kmap);
		else if (op == Oper::Ccw) sim = *TetrisNode::rotate<false>(sim, kmap);
		else if (op == Oper::Rot180) sim = *TetrisNode::rotate180(sim, kmap);
		else if (op == Oper::HardDrop) sim.y -= sim.getDrop(kmap);
	}
	aver::verify(sim == target_180, "执行含 Oper::Rot180 路径后必须精确到达目标落点");
}

void test_pw_hbts_asymptotic_completeness() {
	// 验证 RULE-15 (ref C7/C10 无限时间渐近完备性)：
	// 1) 空盘 T + Hold I 合计 > 32 个合法落点（严格突破 TreeNode::kMaxCached=32 热缓存上限）；
	// 2) 给予充足预算时，无硬封顶 PW + Virtual Meta-Arm + Borel-Cantelli anytime_eps 必须将全部合法落点 100% 展开无遗漏且零饿死！
	TetrisMap empty_map(10, 40);
	const std::vector<Piece> next_q{ Piece::L, Piece::J, Piece::S, Piece::Z, Piece::O, Piece::T };
	pw::TetrisEnv env(empty_map, Piece::T, Piece::I, true, next_q, 0, 0, 0, kDefaultDySpawn, 42ULL);
	pw::TetrisEnv::Action raw[160];
	const int total_legal = env.enumerate_raw_actions(raw, 160);
	aver::verify(total_legal > 32,
		"测试前置条件：空盘 T+Hold I 合法落点数必须严格超过热缓存容量(32)");

	TreeContext tree;
	StaticSearchContext cfg{};
	cfg.budget = 35000;
	cfg.rollout_max_depth = 0;
	cfg.seed = 20261230ULL;
	cfg.schedule.anytime_eps_coef = 0.65; // 单元测试加速收敛（仍严格遵守 c/sqrt(n+1) 形式）
	const auto res = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(30));

	aver::verify(res.found, "C7/C10 完备性测试必须返回合法走法");
	aver::verify(static_cast<int>(res.root_expanded) == total_legal,
		"RULE-15 违背：充足预算下根节点必须无遗漏展开全部原始合法落点（含超过 kMaxCached=32 的溢出动作）");
	for (const auto& st : res.roots) {
		aver::verify(st.visits >= 1, "RULE-15 违背：任何已展开根节点子节点访问次数必须 >= 1（零饿死）");
	}
}

// ============================================================================
//  PW-HBTS-MCTS 专项逻辑与性能回归测试组（严守 RULE-12 / RULE-15）
// ============================================================================
void test_pw_hbts_node_layout_and_perf() {
	// 1) 节点内存布局硬约束：防止冷缓存回流 TreeNode 导致 L2 缓存退化（原 1840 B -> 120 B）
	static_assert(TreeContext::kTreeNodeBytes <= 192, "TreeNode 必须保持冷热分离紧凑布局 (<= 192 B)");

	// 2) 100ms 单核实战搜索吞吐底线 + 几何分离 EvalTT 命中率验证
	pw::clear_eval_tt();
	TetrisMap open_map(10, 40);
	const std::vector<Piece> bag_open{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };
	pw::TetrisEnv env(open_map, Piece::Z, Piece::None, true, bag_open, 0, 0, 0, kDefaultDySpawn, 20261231u);
	TreeContext tree;
	StaticSearchContext cfg{};
	cfg.budget = 50000;
	cfg.seed = 20261231u;
	const auto res = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
	aver::verify(res.found && res.sims >= 400,
		"PW-HBTS 100ms 单核搜索吞吐回归：sims 必须 >= 400");
	aver::verify(pw::eval_tt_hit_rate() > 10.0,
		"几何分离 EvalTT 命中率回归：100ms 搜索命中率必须 > 10%");
}

void test_pw_hbts_belief_and_c5_calibration() {
	// 1) Belief<true> 先验方差校准 + 移除永久 0.25*var0 噪声地板（n -> ∞ 时方差必须真实收缩）
	pw::Belief<true> b{};
	b.init_root();
	aver::verify(b.var0 <= 100.0, "Belief<true> 根先验 var0 必须校准至 <= 100（禁止 900 过度发散）");
	const double init_vs = b.var_scale();
	for (int i = 0; i < 500; ++i) b.update(5.0);
	const double shrunk_vs = b.var_scale();
	aver::verify(shrunk_vs < 0.25 * b.var0 && shrunk_vs < init_vs * 0.25,
		"Belief<true> 方差必须随样本增多真正收缩至 < 0.25*var0（严禁永久噪声地板）");
	aver::verify(std::abs(b.mean() - 5.0) < 0.1 && b.ci95().std_dev < 0.5,
		"Belief<true> 后验均值与 95% CI 必须精确收敛");

	// 2) Schedule 必须满足 RULE-15 C7/C10 有界退火 + 无上界渐进加宽 + 永不关闭 anytime_eps
	const pw::Schedule sched{};
	aver::verify(sched.anytime_eps_coef >= 0.03, "RULE-15：anytime_eps_coef 必须 >= 0.03");
	aver::verify(sched.tau(0.999999) <= sched.tau_max + 1e-9, "RULE-15：tau(p) 必须有界");
	aver::verify(sched.kappa(0.999999, 1000000) <= sched.kappa_max + 1e-9, "RULE-15：kappa(p,n) 必须有界");
	aver::verify(sched.pw_limit_for(100000, 0) > sched.pw_limit_for(1000, 0),
		"RULE-15：pw_limit_for 必须随访问量严格发散，禁止硬封顶");
}

void test_pw_hbts_solved_and_dead_backprop_integrity() {
	// 构造强制顶死地形（y0..y21 全满仅 x=0 留 1 列，直接堵死 y=20..21 出生格）
	// 从下往上看：y0..y21 均为 x=1..9 实心、x=0 空（最右位=x=0）
	TetrisMap doom(10, 40);
	for (int y = 0; y < 22; ++y) {
		doom.set_row(y, 0b1111111110ULL); // y0..y21（仅 x=0 空，出生区 y=20..21 已被堵死）
	}
	doom.update();
	const std::vector<Piece> bag{ Piece::O, Piece::O, Piece::O, Piece::O, Piece::O, Piece::O };
	pw::TetrisEnv env(doom, Piece::O, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 9901u);
	// 验证出生区顶满直接判终局，且搜索绝不产生正值回传
	aver::verify(env.is_terminal(), "出生区全满地形必须立即判顶死");

	// 再构造 20 行高必死走廊（y0..y19 x=1..9 满、仅 x=0 空；O 块落于 y=20..21 即刻堵死下一块出生，检验 B1 死节点负分回传）
	TetrisMap near_doom(10, 40);
	for (int y = 0; y < 20; ++y) {
		near_doom.set_row(y, 0b1111111110ULL); // y0..y19（仅 x=0 空，O 块无法进入 1 宽井，1 步即死）
	}
	near_doom.update();
	pw::TetrisEnv env2(near_doom, Piece::O, Piece::None, false, bag, 0, 0, 0, kDefaultDySpawn, 9902u);
	TreeContext tree;
	StaticSearchContext cfg{ 300, 0, 9902u, {} };
	const auto res = tree.search(env2, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(res.found && !res.roots.empty(), "绝境地形必须返回候选统计");
	for (const auto& st : res.roots) {
		if (st.all_dead) {
			aver::verify(!st.has_best, "B1：已证死子节点严禁保留有效 has_best");
			aver::verify(st.belief.mean() < -20.0, "B1：已证死节点回传必须为致死负分，严禁回传正值");
		}
		aver::verify(std::isfinite(st.ci.mean), "搜索根 belief 均值必须有限");
	}
}

void test_pw_hbts_horizon_and_virtual_garbage_safety() {
	// 1) B2：视界末尾未知 Piece::None 绝不可与“已证实 5 块无 T”混为一谈
	// 构造标准可用 TSD 屋檐地形（最右位=x=0；从下往上看：y0..y1 x=4 留 T 槽，y2 左侧 x=3 压悬檐）
	const std::array<std::uint64_t, 3> tsd_rows = {
		0b0000001000ULL, // y2 顶（x=3 悬檐）
		0b1111000111ULL, // y1（x=3..5 空）
		0b1111101111ULL, // y0 底（x=4 空）
	};
	TetrisMap tsd_map(10, 40);
	const int top_tsd = static_cast<int>(tsd_rows.size()) - 1;
	for (int i = 0; i <= top_tsd; ++i) tsd_map.set_row(top_tsd - i, tsd_rows[static_cast<std::size_t>(i)]);
	tsd_map.update();

	const std::array<Piece, 5> q_unknown{ Piece::None, Piece::None, Piece::None, Piece::None, Piece::None };
	const std::array<Piece, 5> q_no_t{ Piece::I, Piece::O, Piece::L, Piece::J, Piece::S };
	const double sc_has_t = pw::evaluate_board_map(tsd_map, tsd_map.roof, false, 0, 0, Piece::T, Piece::I, q_no_t, 0x7Fu);
	const double sc_horizon_unk = pw::evaluate_board_map(tsd_map, tsd_map.roof, false, 0, 0, Piece::None, Piece::None, q_unknown, 0x7Fu);
	const double sc_verified_no_t = pw::evaluate_board_map(tsd_map, tsd_map.roof, false, 0, 0, Piece::None, Piece::Z, q_no_t, 0x7Fu);
	aver::verify(sc_has_t > sc_horizon_unk && sc_horizon_unk > sc_verified_no_t + 200.0,
		"B2：有 T > 视界未知 None (bag 含 T) > 已证实无 T，消除视界 -22pt 断崖同时保留防废 T");

	// 2) B6：virtual_garbage_ 虚拟上涨垃圾必须叠加至 spawn_h 触发中列二次方危险，并触发 check_top_out
	// 从下往上看：y0..y10 仅中列 x=3..6 叠高至 11 行（最右位=x=0）
	TetrisMap mid_stack(10, 40);
	for (int y = 0; y < 11; ++y) {
		mid_stack.set_row(y, 0b0001111000ULL); // y0..y10（中列 x=3..6 实心，高度=11）
	}
	mid_stack.update();
	const double sc_no_rise = pw::evaluate_board_map(mid_stack, 11, false, 0, 0, Piece::None, Piece::I, q_no_t, 0x7Fu);
	const double sc_rise5 = pw::evaluate_board_map(mid_stack, 16, false, 0, 0, Piece::None, Piece::I, q_no_t, 0x7Fu);
	aver::verify(sc_no_rise - sc_rise5 > 1500.0,
		"B6：虚拟垃圾上涨 5 行叠加至 spawn_h=16 必须触发出生区二次方重罚 (>1500 分)");

	// 3) B4：空 Hold 双移位精确追踪 cur_det_ / hold_det_，耗尽确定预览后空 Hold 必置 stochastic_path_
	TetrisMap empty_map(10, 40);
	const std::vector<Piece> bag5{ Piece::I, Piece::O, Piece::L, Piece::J, Piece::S };
	pw::TetrisEnv env_det(empty_map, Piece::Z, Piece::None, true, bag5, 0, 0, 0, kDefaultDySpawn, 4242u);
	env_det.reset_search_path();
	env_det.enable_virtual_garbage();
	// 前 5 步不 Hold，依次打出已知的 Z, I, O, L, J，此时 cur_=S (已知)，但 q_det_mask_ == 0
	for (int s = 0; s < 5; ++s) {
		pw::TetrisEnv::Action raw[160];
		const int rn = env_det.enumerate_raw_actions(raw, 160);
		int pick = -1;
		for (int i = 0; i < rn; ++i) if (!raw[i].use_hold) { pick = i; break; }
		aver::verify(pick >= 0, "空盘面必须存在非 Hold 合法落点");
		env_det.step(raw[pick]);
		aver::verify(!env_det.saw_stochastic(), "B4：消耗确定预览块期间绝不可误判 stochastic_path_");
	}
	// 第 6 步强行空 Hold（打出未知 q_[0]）：必须立即标记 stochastic_path_ = true！
	const TetrisNode hold_drop = TetrisNode::spawn(env_det.next_piece(), &env_det.board_map(), kDefaultDySpawn).drop(env_det.board_map());
	env_det.step(pw::TetrisEnv::Action{ hold_drop, true });
	aver::verify(env_det.saw_stochastic(), "B4：耗尽已知预览后执行空 Hold 消耗未知块必须标记 stochastic_path_");
}

void test_pw_hbts_pv_continuity_and_delegator_inheritance() {
	// 1) 连续两回合平静局面：TreeContext 必须跨步 BFS 继承子树 + NodeCache
	TetrisMap open_map(10, 40);
	const std::vector<Piece> bag_open{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	pw::TetrisEnv env(open_map, Piece::Z, Piece::None, true, bag_open, 0, 0, 0, kDefaultDySpawn, 20260777u);
	TreeContext tree;
	StaticSearchContext cfg{ 800, 0, 20260777u, {} };
	const auto r1 = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(r1.found, "第 1 回合必须找到最佳走法");
	env.step(r1.best);
	cfg.seed += 17u;
	const auto r2 = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(r2.found && r2.inherited_nodes > 0 && r2.inherited_visits > 0,
		"跨步紧凑 TreeNode + NodeCache 继承必须命中并保留子树节点与访问次数");

	// 2) TetrisDelegator 跨步接口与树继承实测（连续两步平静推进必须命中 inh > 0）
	TetrisDelegator::Config dcfg{};
	dcfg.thread_num = 1;
	dcfg.search_budget = 600;
	dcfg.search_seed = 7788u;
	TetrisDelegator deleg(dcfg);
	TetrisMap f(10, 40);
	std::vector<Piece> q1{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S };
	TetrisDelegator::GameState gs{};
	gs.dySpawn = kDefaultDySpawn;
	gs.field = f;
	gs.cur = TetrisNode::spawn(Piece::Z, &f, kDefaultDySpawn);
	gs.bag = q1;
	gs.canHold = true;
	gs.hold = Piece::None;
	deleg.run(gs, 500);
	TetrisDelegator::OutInfo out1{};
	const auto path1 = deleg.suggest(gs, out1);
	aver::verify(path1.has_value() && out1.landpoint.has_value(), "TetrisDelegator 第 1 步必须输出合法落点与路径");
	// 推进到第 2 回合（应用第 1 步落点与出块）
	const bool held1 = (!path1->empty() && path1->front() == Oper::Hold);
	(void)out1.landpoint->attach(f);
	gs.field = f;
	if (held1) {
		gs.hold = Piece::Z;
		gs.cur = TetrisNode::spawn(q1[1], &f, kDefaultDySpawn);
		gs.bag = std::vector<Piece>{ q1[2], q1[3], q1[4], q1[5], Piece::Z, Piece::I };
	}
	else {
		gs.cur = TetrisNode::spawn(q1[0], &f, kDefaultDySpawn);
		gs.bag = std::vector<Piece>{ q1[1], q1[2], q1[3], q1[4], q1[5], Piece::Z };
	}
	deleg.run(gs, 500);
	TetrisDelegator::OutInfo out2{};
	const auto path2 = deleg.suggest(gs, out2);
	aver::verify(path2.has_value() && out2.landpoint.has_value(), "TetrisDelegator 第 2 步必须输出合法落点与路径");
	aver::verify(out2.info.find("inh=0/0") == std::string::npos,
		"TetrisDelegator 连续两回合平静推进必须触发跨步树继承（inh > 0）");
}

void test_pw_hbts_t_discipline_and_anti_fake_overhang() {
	// 1) 反悬空假屋檐：中空悬檐（T 脚下方 y=1..0 全空，未坐实地板）绝不可获得 partial_roof 奖励！
	// 从下往上看（最右位=x=0）：y4 顶 x=3 悬空檐，y3 空，y2 x=3,5 有壁但 x=4 中列 y=0..2 全空无底支撑
	const std::array<std::uint64_t, 5> float_rows = {
		0b0000001000ULL, // y4 顶（x=3 悬空檐）
		0b0000000000ULL, // y3（空）
		0b0000101000ULL, // y2（x=3,5 支壁，h2=2）
		0b0000101000ULL, // y1（x=4 深坑无底支撑）
		0b0000101000ULL, // y0 底（x=4 深坑无底支撑）
	};
	TetrisMap float_map(10, 40);
	const int top_f = static_cast<int>(float_rows.size()) - 1;
	for (int i = 0; i <= top_f; ++i) float_map.set_row(top_f - i, float_rows[static_cast<std::size_t>(i)]);
	float_map.update();
	const auto ts_float = pw::scan_tslots(float_map, 3);
	aver::verify(ts_float.count == 0 && ts_float.partial_roof == 0 && !ts_float.has_roof,
		"悬空假屋檐（未坐实地板）严禁被 scan_tslots 识别为 partial_roof 或 has_roof");

	// 2) 低盘面 mh=4 废 T 纪律：无洞 mh=4 非 PC 窗口绝不可触发 /6 减免漏洞，必须吃满强废 T 惩罚
	const TetrisNode t_waste(Piece::T, 3, 2, 0);
	const double sc_waste_t = pw::evaluate_action(t_waste, false, 0, false, false, false, 0, false,
		0, 0, 0, 4, {}, 0, 0, 0, 0, 0);
	aver::verify(sc_waste_t <= -700.0,
		"mh=4 低盘面干放 T 块必须吃满废 T 重罚 (<= -700)，严禁 /6 绕过漏洞回归");
}

void test_pw_hbts_mcts_architecture_and_arbitrary_previews() {
	// 1) 编译期架构契约校验：TreeContext 必须显式继承 PwHbtsPolicy 与 MCTSEngine，且 TetrisEnv 满足 GameEnv 概念
	static_assert(std::derived_from<TreeContext, pw::PwHbtsPolicy>, "TreeContext 必须继承 pw::PwHbtsPolicy");
	static_assert(std::derived_from<TreeContext, mcts::MCTSEngine<pw::PwHbtsPolicy, pw::TetrisEnv>>, "TreeContext 必须继承 mcts::MCTSEngine");
	static_assert(mcts::GameEnv<pw::TetrisEnv>, "pw::TetrisEnv 必须满足 mcts::GameEnv 概念");

	// 2) 任意预览长度支持校验：0 / 1 / 6 / 20 预览均无硬编码截断且可正常搜索与决策
	TetrisMap m(10, 40);
	const std::array<std::size_t, 4> preview_lens{ 0, 1, 6, 20 };
	const std::array<Piece, 7> cycle{ Piece::I, Piece::O, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	for (const std::size_t len : preview_lens) {
		std::vector<Piece> nexts;
		nexts.reserve(len);
		for (std::size_t i = 0; i < len; ++i) nexts.push_back(cycle[i % cycle.size()]);

		pw::TetrisEnv env(m, Piece::T, Piece::None, true, nexts, 0, 0, 0, kDefaultDySpawn, 20260900u + len);
		aver::verify(env.known_preview_count() == len, "known_preview_count 必须精确等于外部传入预览长度");
		aver::verify(env.max_det_depth() == 1 + len, "max_det_depth 必须精确等于 1 + 预览长度（支持 0..∞ 无硬编码截断）");
		aver::verify(env.known_preview().size() == len, "known_preview 导出长度必须与输入完全一致");
		if (len > 0) {
			aver::verify(env.preview_at(0) == nexts.front(), "preview_at(0) 必须与首预览块一致");
			aver::verify(env.preview_at(len - 1) == nexts.back(), "preview_at(len-1) 必须无损访问任意深预览块");
		}
		aver::verify(env.preview_at(len) == Piece::None, "超出已知预览范围的 preview_at 必须返回 Piece::None");

		TreeContext tree;
		StaticSearchContext cfg{ 120, 0, 20260900u + len, {} };
		const auto res = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
			std::chrono::steady_clock::now() + std::chrono::seconds(2));
		aver::verify(res.found && res.sims > 0, "任意预览长度下 TreeContext::search 必须产出合法决策");

		TetrisDelegator deleg({ .thread_num = 1u, .search_budget = 80, .search_seed = 9001u });
		TetrisDelegator::GameState gs{};
		gs.dySpawn = kDefaultDySpawn;
		gs.field = m;
		gs.cur = TetrisNode::spawn(Piece::T, &m, kDefaultDySpawn);
		gs.bag = nexts;
		gs.canHold = true;
		gs.hold = Piece::None;
		deleg.run(gs, 200);
		TetrisDelegator::OutInfo out{};
		const auto path = deleg.suggest(gs, out);
		aver::verify(path.has_value() && out.landpoint.has_value(), "TetrisDelegator 在任意预览长度下必须产出合法落点与路径");
	}
}

void test_exact_spawn_overlap_death_detection() {
	// 1) 已知下一块时：仅当该确定下一块的出生占位与场地重叠才判死亡（严格对齐 main Evaluator::getSafe）
	// 从下往上看（最右位=x=0）：仅 x=6 在 y=20 有一格（I 块出生占 x=3..6,y=20 -> 死；O 块占 x=4..5,y=20..21 -> 活！）
	TetrisMap blk_x6_y20(10, 40);
	blk_x6_y20.set_row(20, 0b0001000000ULL); // y20 仅 x=6 占位
	blk_x6_y20.update();
	aver::verify(!pw::TetrisEnv::next_spawn_blocked(blk_x6_y20, Piece::O, kDefaultDySpawn, 0),
		"已知 next=O 时，仅 (6,20) 占位不得误判死亡");
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x6_y20, Piece::I, kDefaultDySpawn, 0),
		"已知 next=I 时，(6,20) 与 I 出生区重叠必须判死亡");

	// 仅 (4,21) 占位（y=20 全空）：已知 next=I 必须存活，已知 next=T/O 必须死亡
	TetrisMap blk_x4_y21(10, 40);
	blk_x4_y21.set_row(21, 0b0000010000ULL); // y21 仅 x=4 占位
	blk_x4_y21.update();
	aver::verify(!pw::TetrisEnv::next_spawn_blocked(blk_x4_y21, Piece::I, kDefaultDySpawn, 0),
		"已知 next=I 时，仅 (4,21) 占位不得误判死亡");
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x4_y21, Piece::T, kDefaultDySpawn, 0),
		"已知 next=T 时，(4,21) 与 T 出生区重叠必须判死亡");
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x4_y21, Piece::O, kDefaultDySpawn, 0),
		"已知 next=O 时，(4,21) 与 O 出生区重叠必须判死亡");

	// 2) 未知下一块（0 预览 / Piece::None）：必须穷举全部 7 种块，任一重叠即判死亡！
	//    (6,20) 仅卡 I；(3,21) 仅卡 J/Z；(5,21) 仅卡 L/S —— 任一存在都必须判死亡
	TetrisMap blk_x3_y21(10, 40);
	blk_x3_y21.set_row(21, 0b0000001000ULL); // y21 仅 x=3 占位（仅卡 J/Z，不卡 T）
	blk_x3_y21.update();
	TetrisMap blk_x5_y21(10, 40);
	blk_x5_y21.set_row(21, 0b0000100000ULL); // y21 仅 x=5 占位（仅卡 L/S，不卡 T）
	blk_x5_y21.update();
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x6_y20, Piece::None, kDefaultDySpawn, 0),
		"未知下一块时，(6,20) 卡 I 必须判死亡（不可漏检）");
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x3_y21, Piece::None, kDefaultDySpawn, 0),
		"未知下一块时，(3,21) 卡 J/Z 必须判死亡（不可只检 T 块）");
	aver::verify(pw::TetrisEnv::next_spawn_blocked(blk_x5_y21, Piece::None, kDefaultDySpawn, 0),
		"未知下一块时，(5,21) 卡 L/S 必须判死亡（不可只检 T 块）");

	// 边列高堆（x=0 堆到 y=24，出生区 x=3..6 全空）：无论已知还是未知下一块都必须存活！
	TetrisMap side_tall(10, 40);
	for (int y = 0; y <= 24; ++y) side_tall.set_row(y, 0b0000000001ULL); // y0..y24 仅 x=0 实心
	side_tall.update();
	aver::verify(!pw::TetrisEnv::next_spawn_blocked(side_tall, Piece::None, kDefaultDySpawn, 0),
		"边列 x=0 堆高至 y=24 且出生区全空，7 块皆可出生，严禁按 roof>=24 误杀");

	// 3) 端到端 inspect_action & 0 预览检查（杜绝 root 泄漏随机 q_[0]）
	const pw::TetrisEnv::Action drop_left_o{ TetrisNode(Piece::O, 0, 0, 0), false };
	pw::TetrisEnv env_known_o(blk_x6_y20, Piece::O, Piece::None, false, std::vector<Piece>{ Piece::O }, 0, 0, 0, kDefaultDySpawn, 101u);
	pw::TetrisEnv env_known_i(blk_x6_y20, Piece::O, Piece::None, false, std::vector<Piece>{ Piece::I }, 0, 0, 0, kDefaultDySpawn, 102u);
	pw::TetrisEnv env_unk0(blk_x6_y20, Piece::O, Piece::None, false, std::vector<Piece>{}, 0, 0, 0, kDefaultDySpawn, 103u);
	aver::verify(!env_known_o.inspect_action(drop_left_o).lethal_now, "已知 next=O 时 (6,20) 占位 inspect_action 必须存活");
	aver::verify(env_known_i.inspect_action(drop_left_o).lethal_now, "已知 next=I 时 (6,20) 占位 inspect_action 必须判死");
	aver::verify(env_unk0.inspect_action(drop_left_o).lethal_now, "0 预览未知下一块时 (6,20) 占位 inspect_action 必须穷举 7 块判死");

	// 4) 垃圾上涨（虚拟垃圾 + 真实 apply_garbage）精确位偏移死亡检测
	// 场景 A：边列 x=0 高 18，中心全空，吃 4 行垃圾后 x=0 升至 y=22，但出生区仍全空 -> 必须存活！
	TetrisMap side_g(10, 40);
	for (int y = 0; y < 18; ++y) side_g.set_row(y, 0b0000000001ULL); // y0..y17 仅 x=0 实心
	side_g.update();
	pw::TetrisEnv env_real_g(side_g, Piece::O, Piece::None, false, std::vector<Piece>{ Piece::T, Piece::I }, 4, 0, 0, kDefaultDySpawn, 201u);
	const pw::TetrisEnv::Action drop_right_o{ TetrisNode(Piece::O, 8, 0, 0), false };
	aver::verify(!env_real_g.inspect_action(drop_right_o).lethal_now && env_real_g.inspect_action(drop_right_o).safe_vs_up,
		"边列 x=0 顶起至 y=22 时出生区全空，inspect_action 必须判安全存活");
	env_real_g.step(drop_right_o);
	aver::verify(!env_real_g.is_terminal(), "真实 apply_garbage 仅将边列 x=0 顶起至 y=22 时严禁误杀顶出");

	// 场景 B：x=6 高 17（最高格 y=16），吃 4 行垃圾后 x=6 升至 y=20 -> next=O 存活，next=I 死亡，0 预览死亡！
	TetrisMap col6_g(10, 40);
	for (int y = 0; y < 17; ++y) col6_g.set_row(y, 0b0001000000ULL); // y0..y16 仅 x=6 实心
	col6_g.update();
	pw::TetrisEnv env_g_o(col6_g, Piece::O, Piece::None, false, std::vector<Piece>{ Piece::O }, 4, 0, 0, kDefaultDySpawn, 202u);
	pw::TetrisEnv env_g_i(col6_g, Piece::O, Piece::None, false, std::vector<Piece>{ Piece::I }, 4, 0, 0, kDefaultDySpawn, 203u);
	pw::TetrisEnv env_g_u(col6_g, Piece::O, Piece::None, false, std::vector<Piece>{}, 4, 0, 0, kDefaultDySpawn, 204u);
	aver::verify(!env_g_o.inspect_action(drop_right_o).lethal_now, "涨 4 行后 x=6 达 y=20，已知 next=O 必须存活");
	aver::verify(env_g_i.inspect_action(drop_right_o).lethal_now, "涨 4 行后 x=6 达 y=20，已知 next=I 必须判死");
	aver::verify(env_g_u.inspect_action(drop_right_o).lethal_now, "涨 4 行后 x=6 达 y=20，0 预览穷举 7 块必须判死");

	// 虚拟垃圾推演验证：0 预览下步进吃 4 行虚拟垃圾，check_top_out 必须穷举 7 块判顶死
	env_g_u.enable_virtual_garbage();
	env_g_u.reset_search_path();
	env_g_u.step(drop_right_o);
	aver::verify(env_g_u.is_terminal(), "0 预览虚拟垃圾涨 4 行导致 (6,20) 阻塞 I 时，check_top_out 必须判终局");
}

void test_phase1_search_integrity_and_kick4() {
	// 1) Search::make_path 必须保留 kick4 标记（防止 Full T-Spin 回放退化为 Mini）
	// 从下往上看（最右位=x=0）：仅占位 (4,2), (5,4), (6,0), (6,2)
	// 从 T(2,5,rs=2) 出发（can180=false）：
	//   - 非 kick4 路径：DropToBottom(2) + Right(1) + Right(1) + Cw(1) = cost 5（抵达 T(4,0,rs=3) 但 kick4=false -> Mini！）
	//   - kick4 路径：Cw(1) + Cw(1) + Right(1) + DropToBottom(2) + Ccw(1) = cost 6（经 0->3 kick#4 (+1,-2) 抵达 -> Full T-Spin！）
	TetrisMap k4_map(10, 40);
	constexpr std::uint64_t k4_rows[] = {
		0b0000100000ULL, // y4 顶（x=5 阻塞 0->3 kick#1/#2）
		0b0000000000ULL, // y3
		0b0001010000ULL, // y2（x=4,6：阻塞 0->3 kick#0/#3 并构成 3 角中的 2 角）
		0b0000000000ULL, // y1（x=2..6 底层通道开放，允许 rs=2 低代价滑入）
		0b0001000000ULL, // y0 底（x=6：第 3 个角，前角仅占 (4,2) 1/2 -> 无 kick4 判 Mini、有 kick4 判 Full）
	};
	constexpr int k4_top = static_cast<int>(std::size(k4_rows)) - 1;
	for (int i = 0; i <= k4_top; ++i) k4_map.set_row(k4_top - i, k4_rows[i]);
	k4_map.update();

	const TetrisNode k4_start(Piece::T, 2, 5, 2);
	TetrisNode k4_target(Piece::T, 4, 0, 3);
	k4_target.lastRotate = true;
	k4_target.spin = true;
	k4_target.kick4 = true;
	k4_target.mini = false;
	k4_target.typeTSpin = TSpinType::TSpin;

	const auto k4_path = Search::make_path(k4_start, k4_target, k4_map, false, false);
	aver::verify(!k4_path.empty(), "kick4 Full T-Spin 目标必须能规划出合法路径");
	TetrisNode k4_sim = k4_start;
	for (Oper op : k4_path) {
		if (op == Oper::Left) k4_sim = *TetrisNode::shift(k4_sim, k4_map, -1, 0);
		else if (op == Oper::Right) k4_sim = *TetrisNode::shift(k4_sim, k4_map, 1, 0);
		else if (op == Oper::SoftDrop) k4_sim = *TetrisNode::shift(k4_sim, k4_map, 0, -1);
		else if (op == Oper::DropToBottom) k4_sim.y -= k4_sim.getDrop(k4_map);
		else if (op == Oper::Cw) k4_sim = *TetrisNode::rotate<true>(k4_sim, k4_map);
		else if (op == Oper::Ccw) k4_sim = *TetrisNode::rotate<false>(k4_sim, k4_map);
		else if (op == Oper::Rot180) k4_sim = *TetrisNode::rotate180(k4_sim, k4_map);
		else if (op == Oper::HardDrop) k4_sim.y -= k4_sim.getDrop(k4_map);
	}
	aver::verify(k4_sim == k4_target && k4_sim.lastRotate && k4_sim.kick4,
		"Search::make_path 必须严格保留 kick4 路径，禁止退化为更短的非 kick4 Mini 路径");

	// 2) prepare_root 跨步继承不得产生 -1e30 best_v 中毒，且根节点访问不得严重塌缩到单一走法
	TetrisMap open_map(10, 40);
	const std::vector<Piece> nexts{ Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z, Piece::O, Piece::T };
	pw::TetrisEnv env1(open_map, Piece::O, Piece::None, true, nexts, 0, 0, 0, kDefaultDySpawn, 20261231u);
	TreeContext tree;
	StaticSearchContext cfg{};
	cfg.budget = 1800;
	cfg.seed = 20261231u;
	const auto res1 = tree.search(env1, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(res1.found && res1.roots.size() >= 8, "Phase-1 搜索必须展开至少 8 个根分支");
	std::size_t total_v1 = 0, top1_v1 = 0;
	int well_visited = 0;
	for (const auto& st : res1.roots) {
		total_v1 += st.visits;
		top1_v1 = (std::max)(top1_v1, st.visits);
		if (st.visits >= 15) ++well_visited;
	}
	aver::verify(top1_v1 * 100 < total_v1 * 88 && well_visited >= 6,
		"Phase-1 宽浅探索：根节点不得出现 >88% 访问塌缩，且至少 6 个候选须获 >=15 次访问");

	// 步进至最佳子节点并验证跨步继承无 -1e30 毒化
	pw::TetrisEnv env2 = env1;
	env2.step(res1.best);
	const auto res2 = tree.search(env2, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(res2.found && res2.inherited_nodes > 0, "跨步后必须触发有效子树继承");
	for (const auto& st : res2.roots) {
		if (!st.all_dead && st.visits >= 5) {
			aver::verify(st.has_best && st.best_v > -1e20,
				"prepare_root 跨步继承回归：存活且已访问根分支严禁残留 -1e30 best_v 中毒");
		}
	}

	// 3) pw_rank_roots 最小置信门限不得高于 d0_min_top_cap（防止 30 次访问的高分真优走法被一刀切淘汰）
	pw::SearchParams sp{};
	std::vector<TreeContext::ActionStats> fake_roots(2);
	fake_roots[0].action = { TetrisNode(Piece::O, 0, 0, 0), false };
	fake_roots[0].visits = 1600;
	fake_roots[0].has_best = true;
	fake_roots[0].best_v = 90.0;
	fake_roots[0].ci = { 89.0, 0.5, 88.0, 90.0 };
	fake_roots[1].action = { TetrisNode(Piece::O, 8, 0, 0), false };
	fake_roots[1].visits = std::size_t(sp.d0_min_top_cap);
	fake_roots[1].has_best = true;
	fake_roots[1].best_v = 98.0;
	fake_roots[1].ci = { 96.0, 1.0, 94.0, 98.0 };
	pw::PwHbtsPolicy::pw_rank_roots(fake_roots, 1800, 0, sp);
	aver::verify(fake_roots.front().action.land.x == 8,
		"pw_rank_roots 门限回归：达到 d0_min_top_cap 访问量且显著更高分的根分支不得被 min_rel 硬淘汰");
}

void test_phase2_eval_tspin_and_discipline() {
	// 1) 顶部被多层封死的深埋假 T2 洞穴严禁被 scan_tslots 误判为可引爆 T2 槽
	// 从下往上看（最右位=x=0）：y=1..2 为 T2 形状、y=3 为 x=3 悬檐，但 y=4..5 在 x=3..5 上方完全封顶（top[4]=6 > y+3）
	TetrisMap buried_t2(10, 40);
	constexpr std::uint64_t bt2_rows[] = {
		0b0000111000ULL, // y5 顶（x=3,4,5 实心封顶）
		0b0000111000ULL, // y4（x=3,4,5 实心封顶）
		0b0000001000ULL, // y3（x=3 悬檐）
		0b1111000111ULL, // y2（x=3,4,5 空）
		0b1111101111ULL, // y1（x=4 空）
		0b1111111111ULL, // y0 底
	};
	constexpr int bt2_top = static_cast<int>(std::size(bt2_rows)) - 1;
	for (int i = 0; i <= bt2_top; ++i) buried_t2.set_row(bt2_top - i, bt2_rows[i]);
	buried_t2.update();
	const auto ts_bt2 = pw::scan_tslots(buried_t2, 2);
	aver::verify(ts_bt2.count == 0 && ts_bt2.t2_slots == 0,
		"Phase-2 门禁：顶部封死深埋的假 T2 洞穴严禁被 scan_tslots 计为可引爆 T2 槽");

	// 2) 合法 T2 仅豁免 T-Slot 所在列，严禁放行全盘其他列的孤立次级井（sec_well）
	// 从下往上看（最右位=x=0）：y=1..2 为 x=4 真实接地 2 行 T2，x=9 为主井（y=3..5 空），
	// messy_t2 在远离 T2 列的 x=1 处额外形成 3 格深孤立次级井（x=0,2 高至 y=5）
	TetrisMap clean_t2(10, 40), messy_t2(10, 40);
	constexpr std::uint64_t ct2_rows[] = {
		0b0111000000ULL, // y5 顶（x=6..8 高墙衬托 x=9 主井，左侧平滑）
		0b0111000000ULL, // y4
		0b0111001000ULL, // y3（x=3 悬檐）
		0b1111000111ULL, // y2（7 格满，x=3,4,5 空）
		0b1111101111ULL, // y1（9 格满，x=4 接地 T-stem）
		0b0111111111ULL, // y0 底（x=9 留空避免 y0 满行被连消）
	};
	constexpr std::uint64_t mt2_rows[] = {
		0b0111000101ULL, // y5 顶（x=0,2 围墙使 x=1 成为 3 格深孤立次级井）
		0b0111000101ULL, // y4
		0b0111001101ULL, // y3（x=3 悬檐 + x=0,2 围墙）
		0b1111000111ULL, // y2（7 格满，x=3,4,5 空）
		0b1111101111ULL, // y1（9 格满，x=4 接地 T-stem）
		0b0111111111ULL, // y0 底（x=9 留空避免 y0 满行被连消）
	};
	for (int i = 0; i <= 5; ++i) {
		clean_t2.set_row(5 - i, ct2_rows[i]);
		messy_t2.set_row(5 - i, mt2_rows[i]);
	}
	clean_t2.update(); messy_t2.update();
	const auto ts_ct2 = pw::scan_tslots(clean_t2, 2);
	const auto ts_mt2 = pw::scan_tslots(messy_t2, 2);
	aver::verify(ts_ct2.t2_slots == 1 && ts_ct2.slot_col == 4 && ts_mt2.t2_slots == 1,
		"接地真 T2 必须被准确检出并记录 slot_col=4");
	const int sw_exempt = pw::detail::get_sec_well_sum_raw(messy_t2.data, messy_t2.top, 9, messy_t2.roof, ts_mt2.slot_col);
	aver::verify(sw_exempt > 0, "存在 T2 时，远离 T-Slot 列的孤立次级井仍必须计入 sec_well 惩罚");
	const std::array<Piece, 5> t_next{ Piece::T, Piece::I, Piece::O, Piece::L, Piece::J };
	const double ev_clean_t2 = pw::evaluate_board_map(clean_t2, clean_t2.roof, false, 0, 0, Piece::None, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	const double ev_messy_t2 = pw::evaluate_board_map(messy_t2, messy_t2.roof, false, 0, 0, Piece::None, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	aver::verify(ev_clean_t2 > ev_messy_t2 + 150.0, "Phase-2 门禁：含额外次级井的 T2 盘面得分必须显著低于干净 T2 盘面");

	// 3) 行满度门控 TST 预构 + B2B 增幅：空盘意外自造洞不得触发 tst_setup；满度达标的真 TST 塔须检出且 B2B 时权重更高
	TetrisMap fake_tst(10, 40), real_tst(10, 40);
	// fake_tst：仅 x=3..5 局部 3 块构成沟与凸耳（每行仅 2~3 格，远低于 18/30 行满度门限）
	constexpr std::uint64_t ftst_rows[] = {
		0b0000001000ULL, // y2 顶（x=3 凸耳顶）
		0b0000100000ULL, // y1（x=5 右墙，x=3 空，x=4 沟）
		0b0000101000ULL, // y0 底（x=3,5 支撑，x=4 沟）
	};
	// real_tst：x=4 为 3 行深竖井，x=3 凸耳悬檐，3 目标行填充度分别为 8/7/8 = 23 >= 18
	constexpr std::uint64_t rtst_rows[] = {
		0b1111101110ULL, // y2 顶（8 格满，x=4 沟，x=3 凸耳顶）
		0b1111100110ULL, // y1（7 格满，x=3,4 空）
		0b1111101110ULL, // y0 底（8 格满，x=4 沟，x=3 凸耳底）
	};
	for (int i = 0; i <= 2; ++i) {
		fake_tst.set_row(2 - i, ftst_rows[i]);
		real_tst.set_row(2 - i, rtst_rows[i]);
	}
	fake_tst.update(); real_tst.update();
	aver::verify(pw::detail::find_tst_setup_col(fake_tst, fake_tst.top, 9) < 0,
		"Phase-2 门禁：低行满度意外自造沟洞严禁伪装触发 tst_setup");
	aver::verify(pw::detail::find_tst_setup_col(real_tst, real_tst.top, 9) == 4,
		"行满度达标的真 TST 塔形必须准确识别竖井列 x=4");
	const double ev_tst_nob2b = pw::evaluate_board_map(real_tst, real_tst.roof, false, 0, 0, Piece::None, Piece::T, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	const double ev_tst_b2b = pw::evaluate_board_map(real_tst, real_tst.roof, true, 0, 0, Piece::None, Piece::T, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	const pw::Weights w_def{};
	aver::verify((ev_tst_b2b - ev_tst_nob2b) > double(w_def.leaf_b2b_bonus) + 100.0,
		"B2B 状态下真 TST 预构必须获得超额联动增幅（超出单纯 leaf_b2b_bonus）");

	// 4) tier==1 中盘非下挖碎单消（nren==2）与断 B2B 纪律 + 长连击（nren>=4）逃生阀
	const TetrisNode l_skim(Piece::L, 5, 10, 0);
	const double sc_t1_b2b_skim = pw::evaluate_action(l_skim, false, 1, true, false, false, 2, false, 0, 1, 0, 11, {}, 1, 0, 0, 0, 0, 0, 0);
	const double sc_t1_b2b_c4 = pw::evaluate_action(l_skim, false, 1, true, false, false, 4, false, 0, 2, 0, 11, {}, 1, 0, 0, 0, 0, 0, 0);
	aver::verify(sc_t1_b2b_skim < 260.0, "tier==1 无压非揭洞 nren==2 单消碎 B2B 严禁获得高额净正激励");
	aver::verify(sc_t1_b2b_c4 > sc_t1_b2b_skim + 1000.0, "nren>=4 深连击逃生阀必须畅通无阻");

	// 5) 连续高度/受压进攻衰减（offense_att）：高压/待吃垃圾时纸面 T2 边际溢价必须显著低于低盘面
	TetrisMap flat_ref(10, 40);
	for (int y = 0; y < 3; ++y) flat_ref.set_row(y, 0b0111111111ULL); // y0..y2 平整单井
	flat_ref.update();
	const double t2_gain_low = pw::evaluate_board_map(clean_t2, 4, false, 0, 0, Piece::T, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false)
		- pw::evaluate_board_map(flat_ref, 4, false, 0, 0, Piece::T, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	const double t2_gain_high = pw::evaluate_board_map(clean_t2, 14, false, 0, 4, Piece::T, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false)
		- pw::evaluate_board_map(flat_ref, 14, false, 0, 4, Piece::T, Piece::I, t_next, 0x7FU, {}, nullptr, 2, nullptr, false);
	aver::verify(t2_gain_low > t2_gain_high + 1000.0,
		"Phase-2 门禁：高压受压时纸面 T2 相对平整盘面的边际溢价必须平滑衰减，杜绝高压恋战");
}

void test_phase3_nnue_v3_tactical_features_and_horizon() {
	// 1) 构建零饱和 NNUE v3（ver=3, 128-32-32, ctx_feats=544），逐通道严格校验全部 8 组新增战术特征槽 512..543
	const auto v3_path = std::filesystem::current_path() / "test_phase3_nnue_v3.nnue";
	{
		constexpr int H1 = 128, H2 = 32, H3 = 32;
		std::ofstream out(v3_path, std::ios::binary);
		const std::uint32_t head[5]{ 0x45554E4Eu, 3u, H1, H2, H3 };
		out.write(reinterpret_cast<const char*>(head), sizeof(head));
		std::vector<std::int16_t> re(20 * 1024 * H1, 0);
		std::vector<std::int16_t> ce(544 * H1, 0);
		for (int s = 512; s <= 519; ++s) ce[static_cast<std::size_t>(s) * H1 + 0] = static_cast<std::int16_t>(16 + 12 * (s - 512)); // t_dist
		for (int s = 520; s <= 527; ++s) ce[static_cast<std::size_t>(s) * H1 + 1] = static_cast<std::int16_t>(16 + 12 * (s - 520)); // garb_blk
		for (int s = 528; s <= 535; ++s) ce[static_cast<std::size_t>(s) * H1 + 2] = static_cast<std::int16_t>(16 + 12 * (s - 528)); // sec_well
		for (int s = 536; s <= 539; ++s) ce[static_cast<std::size_t>(s) * H1 + 3] = static_cast<std::int16_t>(20 + 24 * (s - 536)); // t2_bucket
		ce[540ULL * H1 + 4] = 64; // b2b x t2
		ce[541ULL * H1 + 5] = 64; // t2 x t_dist<=2
		ce[542ULL * H1 + 6] = 64; // garb_open
		ce[543ULL * H1 + 7] = 64; // cd >= 4
		std::array<std::int16_t, H1> b0{};
		std::vector<std::int8_t> w1(H2 * H1, 0), w2(H3 * H2, 0);
		for (int ch = 0; ch < 8; ++ch) { w1[ch * H1 + ch] = 64; w2[ch * H2 + ch] = 64; }
		std::array<std::int32_t, H2> b1{};
		std::array<std::int32_t, H3> b2{};
		std::array<std::int8_t, H3> vw{}, pw{};
		const int v_primes[8]{ 1, 2, 3, 5, 7, 11, 13, 17 };
		const int p_primes[8]{ 17, 13, 11, 7, 5, 3, 2, 1 };
		for (int ch = 0; ch < 8; ++ch) { vw[ch] = static_cast<std::int8_t>(v_primes[ch]); pw[ch] = static_cast<std::int8_t>(p_primes[ch]); }
		std::int32_t vb = 0, pb = 0;
		auto wr = [&](const void* p, std::size_t n) { out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
		wr(re.data(), re.size() * 2); wr(ce.data(), ce.size() * 2); wr(b0.data(), sizeof(b0));
		wr(w1.data(), w1.size()); wr(b1.data(), sizeof(b1)); wr(w2.data(), w2.size()); wr(b2.data(), sizeof(b2));
		wr(vw.data(), sizeof(vw)); wr(&vb, 4); wr(pw.data(), sizeof(pw)); wr(&pb, 4);
	}

	NNUEEngine nn3;
	aver::verify(nn3.load(v3_path.string()) && nn3.version() == 3u, "NNUE v3 模型必须成功加载且版本为 3");

	auto make_td = [](std::initializer_list<std::uint64_t> rows) {
		TetrisMap m(10, 40);
		int y = static_cast<int>(rows.size()) - 1;
		for (std::uint64_t r : rows) m.set_row(y--, r);
		m.update();
		return m;
	};
	auto check_v3 = [&](const char* name, const TetrisMap& m, std::uint8_t cur, std::uint8_t hold,
		const std::uint8_t nq[5], std::uint8_t b2b, std::initializer_list<int> slots) {
		std::uint16_t r20[20]{};
		m.to_rows20(r20);
		NNUEAcc acc{};
		nn3.refresh_board(acc, r20, m.roof);
		const auto out = nn3.eval(acc, m.data, cur, hold, nq, b2b, 0, 0, std::uint8_t((std::min)(19, m.roof)), 0);
		const int base_off[8]{ 512, 520, 528, 536, 540, 541, 542, 543 };
		const int vp[8]{ 1, 2, 3, 5, 7, 11, 13, 17 };
		const int pp[8]{ 17, 13, 11, 7, 5, 3, 2, 1 };
		int ev_i = 0, ep_i = 0;
		for (int s : slots) {
			int ch = 7;
			for (int k = 0; k < 7; ++k) if (s >= base_off[k] && s < base_off[k + 1]) { ch = k; break; }
			const int raw = (ch >= 4) ? 64 : ((ch == 3) ? (20 + 24 * (s - 536)) : (16 + 12 * (s - base_off[ch])));
			const int a1 = (raw * raw) >> 7;
			ev_i += a1 * vp[ch];
			ep_i += a1 * pp[ch];
		}
		const float ev = static_cast<float>(ev_i) / (127.0f * 64.0f);
		const float ep = static_cast<float>(ep_i) / (127.0f * 64.0f);
		const std::string msg = std::format("NNUE v3 特征槽校验失败 ({}): got=({:.6f},{:.6f}) exp=({:.6f},{:.6f})", name, out.value, out.policy_logit, ev, ep);
		aver::verify(std::abs(out.value - ev) < 1e-6f && std::abs(out.policy_logit - ep) < 1e-6f, msg);
	};

	// 用例 A：现成接地 T2 + B2B + next[0]=T（t_dist=1, garb_blk=0, sec_well=0, t2=3, 540/541/542 全亮）
	// 从下往上看（最右位=x=0）：y=1 缺 x=4（clean9 行！），y=2 缺 x=3..5，y=3 仅 x=3 悬檐，y=0 缺 x=9
	const TetrisMap m_t2_b2b = make_td({
		0b0000001000ULL, // y3 顶（x=3 悬檐）
		0b1111000111ULL, // y2（7 格满，x=3,4,5 空）
		0b1111101111ULL, // y1（9 格满，x=4 空 -> clean9 且 garb_blk=0）
		0b0111111111ULL, // y0 底（x=9 空）
	});
	const std::uint8_t nq_t1[5]{ 2, 0, 1, 3, 4 };
	check_v3("t2_b2b_ready", m_t2_b2b, 0, 7, nq_t1, 1, { 513, 520, 528, 539, 540, 541, 542 });

	// 用例 B：压死 3 格垃圾井 + 独立 3 格深次级井 + 确认 6 块无 T（t_dist=7, garb_blk=3, sec_well=6/2=3, t2=0）
	// 从下往上看（最右位=x=0）：y=0 为 clean9（仅 x=4 空），x=4 上方 y=1..3 全实心（garb_blk=3）；
	// x=1 在 y=1..3 空且左右 x=0,2 实心（深度 3 次级井，主井 x=9 空）
	const TetrisMap m_buried = make_td({
		0b0111111101ULL, // y3 顶（x=1,9 空）
		0b0111111101ULL, // y2（x=1,9 空）
		0b0111111101ULL, // y1（x=1,9 空）
		0b1111101111ULL, // y0 底（clean9 仅 x=4 空，被 y=1..3 压 3 格）
	});
	const std::uint8_t nq_no_t[5]{ 0, 1, 3, 4, 5 };
	check_v3("buried_garb_secwell", m_buried, 0, 7, nq_no_t, 0, { 519, 523, 531, 536 });

	// 用例 C：接地半成型 T 悬檐 + 手持 T（t_dist=0, t2_bucket=1）
	// 从下往上看（最右位=x=0）：y=2 仅 x=3 悬檐，y=1 空，y=0 在 x=3,5 有支撑（x=4 空），无满行
	const TetrisMap m_partial = make_td({
		0b0000001000ULL, // y2 顶（x=3 悬檐）
		0b0000000000ULL, // y1（x=3,4,5 空）
		0b0000101000ULL, // y0 底（x=3,5 支撑，x=4 空）
	});
	check_v3("partial_t_overhang", m_partial, 2, 7, nq_no_t, 0, { 512, 520, 528, 537 });

	// 用例 D：深干枯盘面（x=4 在 y=4 悬顶封盖 y=0..3，y=4 仅 1 格实心 -> clear_dist==6 >= 4 -> 543 亮灯）
	// 从下往上看（最右位=x=0）：仅 (4,4) 实心，y=0..3 在 x=4 处均为被压空洞，y=4 需填 9 列×5 行 -> cd=6
	const TetrisMap m_dry = make_td({
		0b0000010000ULL, // y4 顶（仅 x=4 实心）
		0b0000000000ULL, // y3（x=4 下方为空洞，整行受阻）
		0b0000000000ULL, // y2
		0b0000000000ULL, // y1
		0b0000000000ULL, // y0 底
	});
	check_v3("deep_dry_cd4", m_dry, 0, 7, nq_no_t, 0, { 519, 520, 528, 536, 543 });

	// 2) 轻量 Top-4 horizon_solve<true> (nn_horizon_enable=true) 端到端搜索验证
	TetrisMap open_m(10, 40);
	const std::vector<Piece> nexts{ Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	pw::TetrisEnv env(open_m, Piece::O, Piece::None, true, nexts, 0, 0, 0, kDefaultDySpawn, 20261231u, &nn3, false, false, true);
	pw::SearchParams sp{};
	sp.nn_horizon_enable = true;
	env.set_search_params(sp);
	TreeContext tree;
	StaticSearchContext cfg{ 160, 0, 20261231u, {}, sp };
	const auto res = tree.search(env, cfg, [](std::size_t, auto&& fn) { fn(0); }, 1,
		std::chrono::steady_clock::now() + std::chrono::seconds(5));
	aver::verify(res.found && res.sims >= 80 && !res.roots.empty() && std::isfinite(res.roots.front().best_v),
		"Phase-3 门禁：NNUE v3 + Top-4 horizon_solve<true> 必须正常完成搜索并产出有限最优值");

	std::filesystem::remove(v3_path);
}

void test_console_ansi_filter() {
	const auto path = std::filesystem::current_path() / "tetris_console_ansi_test.txt";
	{
		std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
		utils::console(ofs, "\033[31mred\033[0m plain\n").wait();
	}
	std::ifstream ifs(path, std::ios::binary);
	const std::string content{ std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>() };
	ifs.close();
	aver::verify(content.find("red") != std::string::npos, "正文缺失");
	if constexpr (utils::strip_ansi_for_file_stream) aver::verify(content.find('\033') == std::string::npos, "ANSI 未过滤");
	std::filesystem::remove(path);
}

}  // namespace

int main() {
	utils::fatal::Install();
	utils::log().prefix = "[unit] ";
	utils::log().cout_color = "";

	test_basics_and_map();
	test_recorder_and_game();
	test_movegen_completeness_and_tspin();
	test_nnue_binding_and_simd();
	test_delegator_and_b2b_metric();
	test_new_metrics_and_burned_cells();
	test_compound_tslot_and_soft_gating();
	test_tspin_forced_candidate_and_tree_inheritance();
	test_dual_score_and_depth_fairness();
	test_death_pruning_and_upatt_defense();
	test_soft_drop_penalty_and_non_pruning();
	test_pw_hbts_asymptotic_completeness();
	test_h16_critical_clean_downstack_and_depth();
	test_anti_bridge_cave_and_floating_overhang();
	test_v6_breakthrough_fixes();
	test_v7_anti_idle_and_combo_tempo();
	test_180_kick_and_pathfinding();
	test_pw_hbts_node_layout_and_perf();
	test_pw_hbts_belief_and_c5_calibration();
	test_pw_hbts_solved_and_dead_backprop_integrity();
	test_pw_hbts_horizon_and_virtual_garbage_safety();
	test_pw_hbts_pv_continuity_and_delegator_inheritance();
	test_pw_hbts_t_discipline_and_anti_fake_overhang();
	test_pw_hbts_mcts_architecture_and_arbitrary_previews();
	test_exact_spawn_overlap_death_detection();
	test_phase1_search_integrity_and_kick4();
	test_phase2_eval_tspin_and_discipline();
	test_phase3_nnue_v3_tactical_features_and_horizon();
	test_console_ansi_filter();

	utils::console("all unit tests passed!\n").wait();
	return 0;
}
