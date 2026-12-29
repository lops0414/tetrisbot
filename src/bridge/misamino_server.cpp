// ============================================================================
//  misamino_server.cpp —— 原生 x64 高性能引擎常驻服务（配合 32 位桥接 DLL 使用）
//  通过二进制匿名管道与 32 位 MisaMino 插件桥接，单次 IPC 延迟 < 30 us，
//  完整释放 64 位 16-YMM AVX2 稀疏 NNUE + 多线程 PW-HBTS + 搜索树继承算力。
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

import std;
import Tetris;
import utils.console;
import utils.aver;
import utils.fatal_trap;

namespace {

inline constexpr std::uint32_t kRpcMagic = 0x4D495341U; // "MISA"

#pragma pack(push, 1)
struct MisaRpcReq {
	std::uint32_t magic = kRpcMagic;
	std::int32_t cmd = 1; // 0=info/name, 1=think, 2=quit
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
	std::int32_t maxDepth = 0;
	std::int32_t level = 8;
	std::int32_t player = 0;
	char next[16]{};
	char hold = ' ';
	char active = ' ';
	std::uint8_t curCanHold = 1;
	std::uint8_t canhold = 1;
	std::uint8_t can180spin = 0;
	std::uint8_t pad[3]{};
};

struct MisaRpcResp {
	std::uint32_t magic = kRpcMagic;
	std::uint32_t len = 0;
	char data[256]{};
};
#pragma pack(pop)

static_assert(sizeof(MisaRpcReq) == 200);
static_assert(sizeof(MisaRpcResp) == 264);

struct BotConfig {
	unsigned int threads = 1u;       // 默认单线程与 ZZZ TOJ v0.8 公平 1v1
	std::size_t budget = 60000u;     // 上限足够大，使 limit_ms 成为精确时间控制
	std::string nnue_mode = "none";  // "none" (纯极速 PW-HBTS) / "leaf" (叶节点 NNUE 融合) / "full" (全量 NNUE)
	int fixed_time_ms = 0;           // 0 = 按 MisaMino level 动态计算 pow(100, level/8)
	bool debug_log = false;
	std::string nnue_path;
};

std::string get_exe_dir() {
	char buf[MAX_PATH]{};
	const DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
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
	if (GetEnvironmentVariableA("TETRISBOT_DEBUG", env_buf, sizeof(env_buf)) > 0)
		cfg.debug_log = (std::atoi(env_buf) != 0);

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
		case Oper::Cw: out.push_back('z'); break;
		case Oper::Ccw: out.push_back('c'); break;
		case Oper::Rot180: out.push_back('x'); break;
		default: break;
		}
	}
	if (out.empty() || out.back() != 'V') out.push_back('V');
	return out;
}

bool read_exact(HANDLE h, void* dst, std::size_t n) noexcept {
	auto* p = static_cast<std::uint8_t*>(dst);
	std::size_t got = 0;
	while (got < n) {
		DWORD chunk = 0;
		if (!ReadFile(h, p + got, static_cast<DWORD>(n - got), &chunk, nullptr) || chunk == 0)
			return false;
		got += chunk;
	}
	return true;
}

bool write_exact(HANDLE h, const void* src, std::size_t n) noexcept {
	const auto* p = static_cast<const std::uint8_t*>(src);
	std::size_t sent = 0;
	while (sent < n) {
		DWORD chunk = 0;
		if (!WriteFile(h, p + sent, static_cast<DWORD>(n - sent), &chunk, nullptr) || chunk == 0)
			return false;
		sent += chunk;
	}
	return true;
}

}  // namespace

int main() {
	utils::fatal::Install();

	const HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
	const HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
	aver::verify(h_in != INVALID_HANDLE_VALUE && h_out != INVALID_HANDLE_VALUE, "Invalid stdio pipe handles");

	const std::string exe_dir = get_exe_dir();
	const BotConfig cfg = load_config(exe_dir);
	std::ofstream dbg_file;
	if (cfg.debug_log) {
		dbg_file.open(std::filesystem::path(exe_dir) / "hbts_debug.log", std::ios::out | std::ios::trunc);
	}
	NNUEEngine nnue;
	const bool use_nnue = (cfg.nnue_mode != "none");
	const bool nnue_ok = use_nnue && !cfg.nnue_path.empty() && nnue.load(cfg.nnue_path);
	const bool leaf_only = (cfg.nnue_mode == "leaf");

	std::array<std::unique_ptr<TetrisDelegator>, 8> slots;
	auto get_bot = [&](int player) -> TetrisDelegator& {
		const std::size_t idx = (player >= 0 && player < 8) ? static_cast<std::size_t>(player) : 0u;
		if (!slots[idx]) {
			TetrisDelegator::Config c{};
			c.thread_num = cfg.threads;
			c.search_budget = cfg.budget;
			c.nnue = nnue_ok ? &nnue : nullptr;
			c.leaf_only_nnue = leaf_only;
			slots[idx] = std::make_unique<TetrisDelegator>(c);
		}
		return *slots[idx];
	};

	MisaRpcReq req{};
	while (read_exact(h_in, &req, sizeof(req))) {
		if (req.magic != kRpcMagic) break;
		if (req.cmd == 2) break;

		MisaRpcResp resp{};
		std::string reply = "V";
		if (req.cmd == 0) {
			const char* tag = nnue_ok ? (leaf_only ? "HBTS-LeafNN" : "HBTS-NNUE") : "PW-HBTS";
			reply = std::format("{} T{} L{}", tag, cfg.threads, req.level);
		}
		else if (req.cmd == 1 && req.field_w == 10 && req.field_h == 22) {
			TetrisMap map(10, 40);
			for (int d = 0, s = 22; d < 23; ++d, --s)
				map.set_row(d, static_cast<std::uint64_t>(req.field[s]) & 0x3FFULL);
			for (int d = 23, s = 0; s < 8; ++d, ++s)
				map.set_row(d, static_cast<std::uint64_t>(req.overfield[s]) & 0x3FFULL);
			map.update();

			const Piece cur_type = type_convert(req.active);
			if (cur_type != Piece::None) {
				TetrisNode cur_node = (req.x == 3 && req.y == 1 && (req.spin & 3) == 0)
					? TetrisNode::spawn(cur_type, &map, kDefaultDySpawn)
					: TetrisNode{ cur_type, req.x, (cur_type == Piece::I ? 19 : 20) - req.y, req.spin & 3 };

				std::vector<Piece> bag;
				const int depth = std::clamp(req.maxDepth, 0, 16);
				bag.reserve(static_cast<std::size_t>(depth));
				for (int i = 0; i < depth; ++i) {
					const Piece p = type_convert(req.next[i]);
					if (p != Piece::None) bag.push_back(p);
				}

				const Piece hold_p = (req.hold == ' ' || req.hold == '\0') ? Piece::None : type_convert(req.hold);
				const bool can_hold_now = (req.canhold != 0) && (req.curCanHold != 0);
				const int limit_ms = (cfg.fixed_time_ms > 0)
					? cfg.fixed_time_ms
					: static_cast<int>((std::max)(1.0, std::pow(100.0, static_cast<double>(std::clamp(req.level, 0, 10)) / 8.0)));

				TetrisDelegator::GameState state{
					.dySpawn = kDefaultDySpawn,
					.upAtt = (std::max)(0, req.upcomeAtt),
					.bag = std::move(bag),
					.cur = cur_node,
					.field = &map,
					.canHold = can_hold_now,
					.hold = hold_p,
					.b2b = (req.b2b > 0),
					.combo = static_cast<std::size_t>((std::max)(0, req.combo)),
					.path_sd = false,
					.can180 = (req.can180spin != 0),
				};
				auto& bot = get_bot(req.player);
				bot.run(state, limit_ms);
				TetrisDelegator::OutInfo tag{};
				auto path = bot.suggest(state, tag);
				if (path && !path->empty()) reply = oper_convert(*path);
				if (dbg_file) {
					dbg_file << "p=" << req.player << " up=" << req.upcomeAtt << " h=" << map.roof
						<< " b2b=" << req.b2b << " cmb=" << req.combo << " " << tag.info << " -> " << reply << "\n";
					dbg_file.flush();
				}
			}
		}

		const std::size_t n = (std::min)(reply.size(), sizeof(resp.data) - 1);
		resp.len = static_cast<std::uint32_t>(n);
		std::memcpy(resp.data, reply.data(), n);
		resp.data[n] = '\0';
		if (!write_exact(h_out, &resp, sizeof(resp))) break;
	}
	return 0;
}
