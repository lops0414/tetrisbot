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
	const double root_b = e1.leaf_board_score();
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
	test_h16_critical_clean_downstack_and_depth();
	test_anti_bridge_cave_and_floating_overhang();
	test_console_ansi_filter();

	utils::console("all unit tests passed!\n").wait();
	return 0;
}
