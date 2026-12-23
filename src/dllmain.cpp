// ============================================================================
//  dllmain.cpp —— MisaMino v2 AI 插件 DLL（原生 x64 C++23 模块实现）
//  适配当前 Tetris 模块（PW-HBTS + AVX2 NNUE + 搜索树继承 + 线程安全多槽位）
//  说明：若宿主为 32 位 misamino_V1.4.5.exe，请使用 Win32 构建产物
//        tetris_ai.dll（misamino_bridge_x86.cpp）+ x64 tetris_ai_server.exe。
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

import std;
import Tetris;
import utils.console;

namespace {

HMODULE g_hModule = nullptr;

struct BotConfig {
	unsigned int threads = 1u;
	std::size_t budget = 60000u;
	std::string nnue_mode = "none";
	int fixed_time_ms = 0; // 0 = 按 MisaMino level 动态计算 pow(100, level/8)
	std::string nnue_path;
};

std::string get_dll_dir() {
	char buf[MAX_PATH]{};
	if (!g_hModule) return ".";
	const DWORD len = GetModuleFileNameA(g_hModule, buf, MAX_PATH);
	if (len == 0 || len >= MAX_PATH) return ".";
	std::filesystem::path p(buf);
	return p.has_parent_path() ? p.parent_path().string() : std::string(".");
}

std::string trim_copy(std::string_view sv) {
	while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
	while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) sv.remove_suffix(1);
	return std::string(sv);
}

BotConfig load_config(const std::string& dir) {
	BotConfig cfg{};
	const auto ini_path = std::filesystem::path(dir) / "tetrisbot.ini";
	if (std::ifstream f(ini_path); f) {
		std::string line;
		while (std::getline(f, line)) {
			const auto hash = line.find_first_of("#;");
			if (hash != std::string::npos) line.resize(hash);
			const auto eq = line.find('=');
			if (eq == std::string::npos) continue;
			const std::string k = trim_copy(std::string_view(line).substr(0, eq));
			const std::string v = trim_copy(std::string_view(line).substr(eq + 1));
			if (k == "threads" && !v.empty()) cfg.threads = static_cast<unsigned int>((std::max)(1, std::stoi(v)));
			else if (k == "budget" && !v.empty()) cfg.budget = static_cast<std::size_t>((std::max)(100, std::stoi(v)));
			else if (k == "nnue_mode" && !v.empty()) cfg.nnue_mode = v;
			else if (k == "time_ms" && !v.empty()) cfg.fixed_time_ms = (std::max)(0, std::stoi(v));
			else if (k == "nnue" && !v.empty()) cfg.nnue_path = v;
		}
	}
	char env_buf[1024]{};
	if (GetEnvironmentVariableA("TETRISBOT_NNUE_MODE", env_buf, sizeof(env_buf)) > 0) cfg.nnue_mode = env_buf;
	if (GetEnvironmentVariableA("TETRISBOT_NNUE", env_buf, sizeof(env_buf)) > 0) cfg.nnue_path = env_buf;
	if (GetEnvironmentVariableA("TETRISBOT_THREADS", env_buf, sizeof(env_buf)) > 0)
		cfg.threads = static_cast<unsigned int>((std::max)(1, std::atoi(env_buf)));
	if (GetEnvironmentVariableA("TETRISBOT_TIME_MS", env_buf, sizeof(env_buf)) > 0)
		cfg.fixed_time_ms = (std::max)(0, std::atoi(env_buf));
	if (GetEnvironmentVariableA("TETRISBOT_BUDGET", env_buf, sizeof(env_buf)) > 0)
		cfg.budget = static_cast<std::size_t>((std::max)(100, std::atoi(env_buf)));

	if (cfg.nnue_path.empty()) {
		const std::filesystem::path base(dir);
		const std::array<std::filesystem::path, 6> candidates = {
			base / "best.nnue",
			base / "champ.nnue",
			base / "tetrisbot.nnue",
			base.parent_path() / "runs" / "best.nnue",
			base.parent_path() / "runs" / "champ.nnue",
			std::filesystem::path("runs") / "champ.nnue",
		};
		for (const auto& c : candidates) {
			std::error_code ec;
			if (std::filesystem::exists(c, ec) && std::filesystem::file_size(c, ec) > 10000) {
				cfg.nnue_path = c.string();
				break;
			}
		}
	}
	return cfg;
}

struct SharedRuntime {
	BotConfig cfg{};
	NNUEEngine nnue{};
	bool nnue_loaded = false;
	std::once_flag init_once;

	void ensure_init() {
		std::call_once(init_once, [this]() {
			cfg = load_config(get_dll_dir());
			if (cfg.nnue_mode != "none" && !cfg.nnue_path.empty()) nnue_loaded = nnue.load(cfg.nnue_path);
		});
	}
};

SharedRuntime& runtime() {
	static SharedRuntime rt;
	rt.ensure_init();
	return rt;
}

struct PlayerSlot {
	std::mutex mtx;
	std::unique_ptr<TetrisDelegator> bot;
	char result[1024]{};

	TetrisDelegator& ensure_bot(const SharedRuntime& rt) {
		if (!bot) {
			TetrisDelegator::Config c{};
			c.thread_num = rt.cfg.threads;
			c.search_budget = rt.cfg.budget;
			c.nnue = rt.nnue_loaded ? &rt.nnue : nullptr;
			c.leaf_only_nnue = (rt.cfg.nnue_mode == "leaf");
			bot = std::make_unique<TetrisDelegator>(c);
		}
		return *bot;
	}
};

PlayerSlot& slot_of(int player) {
	static std::array<PlayerSlot, 8> slots;
	const std::size_t idx = (player >= 0 && player < 8) ? static_cast<std::size_t>(player) : 0u;
	return slots[idx];
}

constexpr Piece type_convert(char type) noexcept {
	switch (type) {
	case 'O': return Piece::O;
	case 'T': return Piece::T;
	case 'L': return Piece::L;
	case 'J': return Piece::J;
	case 'S': return Piece::S;
	case 'Z': return Piece::Z;
	case 'I': return Piece::I;
	default: return Piece::None;
	}
}

std::string oper_convert(const std::vector<Oper>& path) {
	std::string out;
	out.reserve(path.size() + 1);
	for (Oper op : path) {
		switch (op) {
		case Oper::Left: out.push_back('l'); break;
		case Oper::Right: out.push_back('r'); break;
		case Oper::SoftDrop: out.push_back('d'); break;
		case Oper::DropToBottom: out.push_back('D'); break;
		case Oper::HardDrop: out.push_back('V'); break;
		case Oper::Hold: out.push_back('v'); break;
		// 注意：本引擎 make_path 中 Oper::Cw = rotate<true>(CCW) -> MisaMino 'z'，Oper::Ccw = rotate<false>(CW) -> 'c'
		case Oper::Cw: out.push_back('z'); break;
		case Oper::Ccw: out.push_back('c'); break;
		default: break;
		}
	}
	if (out.empty() || out.back() != 'V') out.push_back('V');
	return out;
}

void build_map(const int overfield[], const int field[], TetrisMap& map) noexcept {
	for (int d = 0, s = 22; d < 23; ++d, --s)
		map.set_row(d, static_cast<std::uint64_t>(field[s]) & 0x3FFULL);
	for (int d = 23, s = 0; s < 8; ++d, ++s)
		map.set_row(d, static_cast<std::uint64_t>(overfield[s]) & 0x3FFULL);
	map.update();
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID /*lpReserved*/) {
	if (ul_reason_for_call == DLL_PROCESS_ATTACH) {
		g_hModule = hModule;
		DisableThreadLibraryCalls(hModule);
	}
	return TRUE;
}

extern "C" __declspec(dllexport) char const* __stdcall Name() {
	static std::string s;
	const auto& rt = runtime();
	s = rt.nnue_loaded ? "TetrisBot_NNUE" : "TetrisBot_HBTS";
	if (rt.cfg.threads > 1u) s += "_t" + std::to_string(rt.cfg.threads);
	return s.c_str();
}

extern "C" __declspec(dllexport) int __cdecl AIDllVersion() {
	return 2;
}

extern "C" __declspec(dllexport) char* __cdecl AIName(int level) {
	static char name[200]{};
	const auto& rt = runtime();
	const std::string s = std::format("{} L{}", rt.nnue_loaded ? "TetrisBot NNUE" : "TetrisBot HBTS", level);
	const std::size_t n = (std::min)(s.size(), sizeof(name) - 1);
	std::memcpy(name, s.data(), n);
	name[n] = '\0';
	return name;
}

extern "C" __declspec(dllexport) char* __cdecl TetrisAI(
	int overfield[], int field[], int field_w, int field_h, int b2b,
	int combo, char next[], char hold, bool curCanHold, char active, int x, int y, int spin, bool canhold,
	bool /*can180spin*/, int upcomeAtt, int /*comboTable*/[], int maxDepth, int level, int player) {
	auto& slot = slot_of(player);
	std::lock_guard lk(slot.mtx);
	if (field_w != 10 || field_h != 22) {
		slot.result[0] = 'V';
		slot.result[1] = '\0';
		return slot.result;
	}

	const auto& rt = runtime();
	TetrisMap map(10, 40);
	build_map(overfield, field, map);

	const Piece cur_type = type_convert(active);
	if (cur_type == Piece::None) {
		slot.result[0] = 'V';
		slot.result[1] = '\0';
		return slot.result;
	}

	TetrisNode cur_node = (x == 3 && y == 1 && (spin & 3) == 0)
		? TetrisNode::spawn(cur_type, &map, kDefaultDySpawn)
		: TetrisNode{ cur_type, x, (cur_type == Piece::I ? 19 : 20) - y, spin & 3 };

	std::vector<Piece> bag;
	const int depth = std::clamp(maxDepth, 0, 12);
	bag.reserve(static_cast<std::size_t>(depth));
	for (int i = 0; i < depth; ++i) {
		const Piece p = type_convert(next[i]);
		if (p != Piece::None) bag.push_back(p);
	}

	TetrisDelegator::GameState state{
		.dySpawn = kDefaultDySpawn,
		.upAtt = (std::max)(0, upcomeAtt),
		.bag = std::move(bag),
		.cur = cur_node,
		.field = &map,
		.canHold = canhold && curCanHold,
		.hold = (hold == ' ' || hold == '\0') ? Piece::None : type_convert(hold),
		.b2b = (b2b > 0),
		.combo = static_cast<std::size_t>((std::max)(0, combo)),
		.path_sd = false,
	};

	const int limit_ms = (rt.cfg.fixed_time_ms > 0)
		? rt.cfg.fixed_time_ms
		: static_cast<int>((std::max)(1.0, std::pow(100.0, static_cast<double>(std::clamp(level, 0, 10)) / 8.0)));

	auto& bot = slot.ensure_bot(rt);
	bot.run(state, limit_ms);
	TetrisDelegator::OutInfo tag{};
	auto path = bot.suggest(state, tag);
	const std::string path_str = (path && !path->empty()) ? oper_convert(*path) : std::string("V");

	const std::size_t n = (std::min)(path_str.size(), sizeof(slot.result) - 1);
	std::memcpy(slot.result, path_str.data(), n);
	slot.result[n] = '\0';
	return slot.result;
}
