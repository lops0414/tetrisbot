// ============================================================================
//  zzz_worker_x86.cpp —— 32 位通用 MisaMino v2 AI DLL 无头子进程宿主
//  通过匿名二进制管道向 64 位训练/评估引擎暴露任意 32 位 MisaMino v2 DLL
//  （如 zzz_toj_v08.dll），零 GUI 渲染开销、支持多进程并发、管道断开自动退出。
//  严格公平：只通过标准公开导出的 AIDllVersion / AIName / TetrisAI 接口调用。
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstring>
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

using FnAIDllVersion = int(__cdecl*)();
using FnAIName = char* (__cdecl*)(int level);
using FnTetrisAI = char* (__cdecl*)(
	int overfield[], int field[], int field_w, int field_h, int b2b,
	int combo, char next[], char hold, bool curCanHold, char active, int x, int y, int spin, bool canhold,
	bool can180spin, int upcomeAtt, int comboTable[], int maxDepth, int level, int player);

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

int main(int argc, char** argv) {
	// 抑制 Windows 错误弹窗，保证通宵训练无人值守稳定
	SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);

	std::string dll_path;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--dll") == 0 && i + 1 < argc) {
			dll_path = argv[++i];
		}
		else if (dll_path.empty() && argv[i][0] != '-') {
			dll_path = argv[i];
		}
	}
	if (dll_path.empty()) return 2;

	HMODULE hmod = LoadLibraryA(dll_path.c_str());
	if (!hmod) return 3;

	const auto fn_ver = reinterpret_cast<FnAIDllVersion>(GetProcAddress(hmod, "AIDllVersion"));
	const auto fn_name = reinterpret_cast<FnAIName>(GetProcAddress(hmod, "AIName"));
	const auto fn_ai = reinterpret_cast<FnTetrisAI>(GetProcAddress(hmod, "TetrisAI"));
	if (!fn_ai) {
		FreeLibrary(hmod);
		return 4;
	}
	if (fn_ver && fn_ver() < 2) {
		FreeLibrary(hmod);
		return 5;
	}

	const HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
	const HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
	if (h_in == INVALID_HANDLE_VALUE || h_out == INVALID_HANDLE_VALUE) {
		FreeLibrary(hmod);
		return 6;
	}

	// TOJ 标准连击表（对齐 misamino.ini combo_table_style=1，-1 结尾）
	int combo_table[16] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, -1, -1, -1, -1 };

	MisaRpcReq req{};
	while (read_exact(h_in, &req, sizeof(req))) {
		if (req.magic != kRpcMagic) break;
		if (req.cmd == 2) break;

		MisaRpcResp resp{};
		const char* out_str = "V";
		if (req.cmd == 0) {
			if (fn_name) {
				const char* nm = fn_name(req.level);
				if (nm && nm[0] != '\0') out_str = nm;
			}
			else {
				out_str = "MisaMinoDLL";
			}
		}
		else if (req.cmd == 1) {
			int overfield[8]{};
			int field[23]{};
			for (int i = 0; i < 8; ++i) overfield[i] = static_cast<int>(req.overfield[i]);
			for (int i = 0; i < 23; ++i) field[i] = static_cast<int>(req.field[i]);
			char next_buf[17]{};
			const int md = (req.maxDepth < 0) ? 0 : (req.maxDepth > 16 ? 16 : req.maxDepth);
			if (md > 0) std::memcpy(next_buf, req.next, static_cast<std::size_t>(md));
			next_buf[md] = '\0';

			const char* ret = fn_ai(
				overfield, field, req.field_w, req.field_h, req.b2b, req.combo,
				next_buf, req.hold, req.curCanHold != 0, req.active,
				req.x, req.y, req.spin, req.canhold != 0, req.can180spin != 0,
				req.upcomeAtt, combo_table, md, req.level, req.player);
			if (ret && ret[0] != '\0') out_str = ret;
		}

		std::size_t n = std::strlen(out_str);
		if (n >= sizeof(resp.data)) n = sizeof(resp.data) - 1;
		resp.len = static_cast<std::uint32_t>(n);
		std::memcpy(resp.data, out_str, n);
		resp.data[n] = '\0';
		if (!write_exact(h_out, &resp, sizeof(resp))) break;
	}

	FreeLibrary(hmod);
	return 0;
}
