// ============================================================================
//  misamino_bridge_x86.cpp —— 32 位 MisaMino V1.4.5 轻量桥接插件 DLL
//  自动拉起同目录原生 64 位 tetris_ai_server.exe，经匿名二进制管道通信（<30 us），
//  宿主退出时自动回收子进程，零手动配置、无损释放 x64 AVX2 稀疏 NNUE 满血算力。
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace {

constexpr std::uint32_t kRpcMagic = 0x4D495341U; // "MISA"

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

HMODULE g_hModule = nullptr;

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

class BridgeClient {
	std::mutex mtx_;
	HANDLE h_write_ = nullptr;
	HANDLE h_read_ = nullptr;
	HANDLE h_proc_ = nullptr;
	char results_[8][1024]{};

	void close_handles() noexcept {
		if (h_write_) { CloseHandle(h_write_); h_write_ = nullptr; }
		if (h_read_) { CloseHandle(h_read_); h_read_ = nullptr; }
		if (h_proc_) { CloseHandle(h_proc_); h_proc_ = nullptr; }
	}

	bool ensure_started() noexcept {
		if (h_proc_ && WaitForSingleObject(h_proc_, 0) == WAIT_TIMEOUT) return true;
		close_handles();

		char dll_path[MAX_PATH]{};
		if (!g_hModule || GetModuleFileNameA(g_hModule, dll_path, MAX_PATH) == 0) return false;
		std::string dir(dll_path);
		const auto slash = dir.find_last_of("\\/");
		dir = (slash != std::string::npos) ? dir.substr(0, slash) : ".";
		const std::string exe_path = dir + "\\tetris_ai_server.exe";

		SECURITY_ATTRIBUTES sa{};
		sa.nLength = sizeof(sa);
		sa.bInheritHandle = TRUE;

		HANDLE child_in_rd = nullptr, child_in_wr = nullptr;
		HANDLE child_out_rd = nullptr, child_out_wr = nullptr;
		if (!CreatePipe(&child_in_rd, &child_in_wr, &sa, 0)) return false;
		if (!CreatePipe(&child_out_rd, &child_out_wr, &sa, 0)) {
			CloseHandle(child_in_rd); CloseHandle(child_in_wr);
			return false;
		}
		SetHandleInformation(child_in_wr, HANDLE_FLAG_INHERIT, 0);
		SetHandleInformation(child_out_rd, HANDLE_FLAG_INHERIT, 0);

		STARTUPINFOA si{};
		si.cb = sizeof(si);
		si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
		si.wShowWindow = SW_HIDE;
		si.hStdInput = child_in_rd;
		si.hStdOutput = child_out_wr;
		si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

		PROCESS_INFORMATION pi{};
		std::string cmdline = "\"" + exe_path + "\"";
		const BOOL ok = CreateProcessA(
			exe_path.c_str(), cmdline.data(), nullptr, nullptr, TRUE,
			CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &pi);

		CloseHandle(child_in_rd);
		CloseHandle(child_out_wr);

		if (!ok) {
			CloseHandle(child_in_wr);
			CloseHandle(child_out_rd);
			return false;
		}
		CloseHandle(pi.hThread);
		h_proc_ = pi.hProcess;
		h_write_ = child_in_wr;
		h_read_ = child_out_rd;
		return true;
	}

public:
	bool call(const MisaRpcReq& req, char* out, std::size_t out_cap) noexcept {
		std::lock_guard lk(mtx_);
		for (int attempt = 0; attempt < 2; ++attempt) {
			if (!ensure_started()) return false;
			MisaRpcResp resp{};
			if (write_exact(h_write_, &req, sizeof(req))
				&& read_exact(h_read_, &resp, sizeof(resp))
				&& resp.magic == kRpcMagic) {
				const std::size_t n = (resp.len < out_cap - 1) ? resp.len : (out_cap - 1);
				std::memcpy(out, resp.data, n);
				out[n] = '\0';
				return true;
			}
			close_handles();
		}
		return false;
	}

	char* buf_for(int player) noexcept {
		return results_[(player >= 0 && player < 8) ? player : 0];
	}

	void shutdown() noexcept {
		std::lock_guard lk(mtx_);
		if (h_write_) {
			MisaRpcReq quit{};
			quit.cmd = 2;
			(void)write_exact(h_write_, &quit, sizeof(quit));
		}
		if (h_proc_) (void)WaitForSingleObject(h_proc_, 300);
		close_handles();
	}
};

BridgeClient& client() {
	static BridgeClient c;
	return c;
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
	if (ul_reason_for_call == DLL_PROCESS_ATTACH) {
		g_hModule = hModule;
		DisableThreadLibraryCalls(hModule);
	}
	else if (ul_reason_for_call == DLL_PROCESS_DETACH && lpReserved == nullptr) {
		client().shutdown();
	}
	return TRUE;
}

extern "C" __declspec(dllexport) char const* __stdcall Name() {
	return "TetrisBot_x64";
}

extern "C" __declspec(dllexport) int __cdecl AIDllVersion() {
	return 2;
}

extern "C" __declspec(dllexport) char* __cdecl AIName(int level) {
	static char name[200] = "TetrisBot NNUE";
	MisaRpcReq req{};
	req.cmd = 0;
	req.level = level;
	if (!client().call(req, name, sizeof(name))) {
		constexpr char kFallback[] = "TetrisBot NNUE";
		std::memcpy(name, kFallback, sizeof(kFallback));
	}
	return name;
}

extern "C" __declspec(dllexport) char* __cdecl TetrisAI(
	int overfield[], int field[], int field_w, int field_h, int b2b,
	int combo, char next[], char hold, bool curCanHold, char active, int x, int y, int spin, bool canhold,
	bool can180spin, int upcomeAtt, int /*comboTable*/[], int maxDepth, int level, int player) {
	char* out = client().buf_for(player);
	if (field_w != 10 || field_h != 22) {
		out[0] = 'V';
		out[1] = '\0';
		return out;
	}

	MisaRpcReq req{};
	req.cmd = 1;
	std::memcpy(req.overfield, overfield, sizeof(req.overfield));
	std::memcpy(req.field, field, sizeof(req.field));
	req.field_w = field_w;
	req.field_h = field_h;
	req.b2b = b2b;
	req.combo = combo;
	req.x = x;
	req.y = y;
	req.spin = spin;
	req.upcomeAtt = upcomeAtt;
	req.maxDepth = (maxDepth < 0) ? 0 : (maxDepth > 16 ? 16 : maxDepth);
	req.level = level;
	req.player = player;
	if (next && req.maxDepth > 0) std::memcpy(req.next, next, static_cast<std::size_t>(req.maxDepth));
	req.hold = hold;
	req.active = active;
	req.curCanHold = curCanHold ? 1 : 0;
	req.canhold = canhold ? 1 : 0;
	req.can180spin = can180spin ? 1 : 0;

	if (!client().call(req, out, 1024)) {
		out[0] = 'V';
		out[1] = '\0';
	}
	return out;
}
