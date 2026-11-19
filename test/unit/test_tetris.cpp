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
	auto bot = TetrisDelegator::launch({ .use_static = true, .delete_byself = true, .thread_num = 1 });
	aver::verify(static_cast<unsigned>(bot.thread_num) == 1u, "默认线程数应为 1");

	bot.thread_num = 2;
	aver::verify(static_cast<unsigned>(bot.thread_num) == 2u, "写入 Property 后线程数应为 2");

	bot.use_static = false;
	aver::verify(!static_cast<bool>(bot.use_static), "use_static 写入失败");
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
	test_console_file_stream_ansi();

	utils::console("all unit tests passed\n");
	return utils::fatal::kExitAssert == 3 ? 0 : 1;
}