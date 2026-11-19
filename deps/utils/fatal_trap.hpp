// 崩溃/断言自报设施（诊断用途，不属于产品逻辑）。
//
// 背景：MSVC Debug 运行库在 `std::vector::operator[]` 越界、无效参数、purecall 等
// 路径上会调 `_CrtDbgReport` → 弹出「Debug Assertion Failed!」模态框。模态框会
// **挂住进程**，自动化脚本既拿不到退出码也不知道卡在哪；等人点「中止」才能继续。
//
// 本文件做两件事：
//   1. 装 CRT report hook / invalid-parameter / purecall / terminate / SEH 过滤器，
//      任何一条致命路径都变成「写证据 → TerminateProcess(非 0 退出码)」，永不弹窗。
//   2. 在死亡现场用 DbgHelp 把调用栈就地符号化成 `函数名 (文件:行)`。
//      本机没有 cdb/windbg，这是唯一能定位"越界发生在哪一行"的途径。
//
// 用法：在测试 TU 里 `import utils.fatal_trap;`，`utils::fatal::Install()` 会安装钩子；
// 头文件内还提供静态初始化期的自动安装对象，导入即生效。
//
// 退出码约定：3 = 断言/CRT 致命错误，4 = 未处理 SEH 异常（访问冲突等）。
//
// 模块说明：本文件是模块接口单元（文件名保持 .hpp）。
// 系统头依赖宏与 CRT 声明，因此放在 `module;` 全局模块片段（旧头文件原料区）中，
// 只有诊断设施本身进入模块净区并被导出。

module;                 // ---- 旧头文件原料区：只允许 #include / #pragma ----

#include <windows.h>
#include <dbghelp.h>
#include <crtdbg.h>
#include <stdlib.h>

#pragma comment(lib, "dbghelp.lib")

export module utils.fatal_trap;   // ---- 模块净区 ----

export import std;

export namespace utils::fatal {

inline constexpr int kExitAssert = 3;      // CRT 断言 / 无效参数 / purecall / terminate
inline constexpr int kExitException = 4;   // 未处理 SEH 异常（0xC0000005 等）

namespace detail {

// 无堆缓冲：崩溃路径上不能再依赖 CRT 堆（堆本身可能就是坏的那一环）。
inline constexpr std::size_t kBufferBytes = 64 * 1024;
inline char g_text[kBufferBytes];
inline std::size_t g_len = 0;
inline bool g_symbolsReady = false;

inline void AppendRaw(const char* text, std::size_t len) {
    if (text == nullptr || len == 0) {
        return;
    }
    const std::size_t room = kBufferBytes - 1 - g_len;
    if (len > room) {
        len = room;
    }
    std::memcpy(g_text + g_len, text, len);
    g_len += len;
    g_text[g_len] = '\0';
}

inline void Append(const char* text) {
    if (text != nullptr) {
        AppendRaw(text, std::strlen(text));
    }
}

inline void AppendW(const wchar_t* text) {
    if (text == nullptr) {
        return;
    }
    char narrow[2048];
    const int written = ::WideCharToMultiByte(CP_UTF8, 0, text, -1, narrow,
                                              static_cast<int>(sizeof(narrow)) - 1, nullptr, nullptr);
    if (written > 1) {
        AppendRaw(narrow, static_cast<std::size_t>(written - 1));
    }
}

inline void Appendf(const char* format, ...) {
    char temp[2048];
    va_list args;
    va_start(args, format);
    const int written = std::vsnprintf(temp, sizeof(temp), format, args);
    va_end(args);
    if (written > 0) {
        AppendRaw(temp, static_cast<std::size_t>(written));
    }
}

inline void AppendDec(std::size_t value) {
    char temp[32];
    std::snprintf(temp, sizeof(temp), "%llu", static_cast<unsigned long long>(value));
    Append(temp);
}

// stderr 在 WIN32 子系统里可能没接上：先看继承来的句柄，没有再试着挂父控制台。
inline HANDLE StderrHandle() {
    HANDLE handle = ::GetStdHandle(STD_ERROR_HANDLE);
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) {
        if (::AttachConsole(ATTACH_PARENT_PROCESS) != FALSE) {
            handle = ::GetStdHandle(STD_ERROR_HANDLE);
        }
    }
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    if (::GetFileType(handle) == FILE_TYPE_UNKNOWN && ::GetLastError() != NO_ERROR) {
        return nullptr;
    }
    return handle;
}

inline void WriteAll(HANDLE handle) {
    if (handle == nullptr || g_len == 0) {
        return;
    }
    DWORD offset = 0;
    while (offset < static_cast<DWORD>(g_len)) {
        DWORD written = 0;
        if (::WriteFile(handle, g_text + offset, static_cast<DWORD>(g_len) - offset, &written, nullptr) == FALSE ||
            written == 0) {
            return;
        }
        offset += written;
    }
}

// 双写：控制台（有就写）+ exe 同目录 fatal_trap.txt。双击启动时前者为空，后者仍是证据。
inline void Flush() {
    WriteAll(StderrHandle());

    wchar_t path[MAX_PATH] = {};
    const DWORD length = ::GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) {
        return;
    }
    for (DWORD i = length; i > 0; --i) {
        if (path[i - 1] == L'\\' || path[i - 1] == L'/') {
            path[i - 1] = L'\0';
            break;
        }
    }
    if (std::wcslen(path) + 16 >= MAX_PATH) {
        return;
    }
    wcscat_s(path, MAX_PATH, L"\\fatal_trap.txt");
    HANDLE file = ::CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        WriteAll(file);
        ::CloseHandle(file);
    }
}

[[noreturn]] inline void FlushAndExit(int code) {
    Flush();
    ::TerminateProcess(::GetCurrentProcess(), static_cast<UINT>(code));
    for (;;) {
        // TerminateProcess 理论上必成功；万一被拦在这里也不能弹窗。
        std::_Exit(code);
    }
}

inline void EnsureSymbols() {
    if (g_symbolsReady) {
        return;
    }
    g_symbolsReady = true;
    ::SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES |
                    SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_NO_PROMPTS | SYMOPT_INCLUDE_32BIT_MODULES);
    ::SymInitializeW(::GetCurrentProcess(), nullptr, TRUE);
}

// 一行一个帧：`#03 0x... app.hpp:1234 函数名+偏移`。有 pdb 时给出文件行号。
inline void AppendFrame(void* address, int index) {
    Appendf("\n  #%02d ", index);
    EnsureSymbols();

    const DWORD64 addr = reinterpret_cast<DWORD64>(address);
    Appendf("%p ", reinterpret_cast<void*>(address));

    alignas(SYMBOL_INFOW) char storage[sizeof(SYMBOL_INFOW) + (MAX_SYM_NAME + 1) * sizeof(wchar_t)] = {};
    auto* symbol = reinterpret_cast<SYMBOL_INFOW*>(storage);
    symbol->SizeOfStruct = sizeof(SYMBOL_INFOW);
    symbol->MaxNameLen = MAX_SYM_NAME;

    DWORD64 displacement = 0;
    const bool hasSymbol = ::SymFromAddrW(::GetCurrentProcess(), addr, &displacement, symbol) != FALSE;

    IMAGEHLP_LINEW64 line = {};
    line.SizeOfStruct = sizeof(IMAGEHLP_LINEW64);
    DWORD lineOffset = 0;
    const bool hasLine = ::SymGetLineFromAddrW64(::GetCurrentProcess(), addr, &lineOffset, &line) != FALSE;

    if (hasLine) {
        const wchar_t* base = line.FileName;
        for (const wchar_t* p = line.FileName; p != nullptr && *p != L'\0'; ++p) {
            if (*p == L'\\' || *p == L'/') {
                base = p + 1;
            }
        }
        AppendW(base);
        Appendf(":%lu  ", static_cast<unsigned long>(line.LineNumber + lineOffset));
    }
    if (hasSymbol) {
        AppendW(symbol->Name);
        if (displacement != 0) {
            Appendf("+0x%llx", static_cast<unsigned long long>(displacement));
        }
    }
    if (!hasSymbol && !hasLine) {
        Append("<no symbols>");
    }
}

inline void AppendStack(int skip) {
    void* frames[48] = {};
    const USHORT count = ::RtlCaptureStackBackTrace(static_cast<DWORD>(skip), 48, frames, nullptr);
    Append("\n  call stack (outermost last):");
    for (USHORT i = 0; i < count; ++i) {
        AppendFrame(frames[i], static_cast<int>(i));
    }
    AppendRaw("\n", 1);
}

inline void Begin(const char* title) {
    g_len = 0;
    g_text[0] = '\0';
    Append("\n===== FATAL: ");
    Append(title);
    Append(" =====\n");
}

inline int __cdecl CrtReportHookW(int reportType, wchar_t* message, int* returnValue) {
    if (reportType == _CRT_WARN) {
        return FALSE;  // 普通 warn 交给 file 模式，不拦
    }
    Begin(reportType == _CRT_ASSERT ? "CRT assertion (assert/STL _STL_VERIFY)" : "CRT error");
    Append("message: ");
    AppendW(message);
    AppendStack(2);
    if (returnValue != nullptr) {
        *returnValue = 1;
    }
    FlushAndExit(kExitAssert);
}

// 同一套逻辑的窄字符版本（_CrtDbgReport 走这个）。
inline int __cdecl CrtReportHookA(int reportType, char* message, int* returnValue) {
    if (reportType == _CRT_WARN) {
        return FALSE;
    }
    Begin(reportType == _CRT_ASSERT ? "CRT assertion (assert/STL _STL_VERIFY)" : "CRT error");
    Append("message: ");
    Append(message);
    AppendStack(2);
    if (returnValue != nullptr) {
        *returnValue = 1;
    }
    FlushAndExit(kExitAssert);
}

inline void __cdecl InvalidParameterHandler(const wchar_t* expression, const wchar_t* function,
                                            const wchar_t* file, unsigned int line, std::uintptr_t) {
    Begin("CRT invalid parameter");
    Append("expression: ");
    AppendW(expression);
    Append("\nfunction: ");
    AppendW(function);
    Append("\nfile: ");
    AppendW(file);
    Appendf(":%u", line);
    AppendStack(2);
    FlushAndExit(kExitAssert);
}

inline void __cdecl PurecallHandler() {
    Begin("pure virtual call");
    AppendStack(2);
    FlushAndExit(kExitAssert);
}

inline void TerminateHandler() {
    Begin("std::terminate");
    if (const std::exception_ptr current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const std::exception& error) {
            Append("what(): ");
            Append(error.what());
        } catch (...) {
            Append("non-std exception");
        }
    } else {
        Append("no active exception (aver::verify 或 std::terminate 直调)");
    }
    AppendStack(1);
    FlushAndExit(kExitAssert);
}

inline LONG WINAPI UnhandledFilter(EXCEPTION_POINTERS* info) {
    Begin("unhandled SEH exception");
    if (info != nullptr && info->ExceptionRecord != nullptr) {
        Appendf("code: 0x%08lx", static_cast<unsigned long>(info->ExceptionRecord->ExceptionCode));
        Appendf("\naddress: %p", info->ExceptionRecord->ExceptionAddress);
        if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
            info->ExceptionRecord->NumberParameters >= 2) {
            Appendf("\naccess: %s 0x%llx",
                    info->ExceptionRecord->ExceptionInformation[0] == 0 ? "read" : "write",
                    static_cast<unsigned long long>(info->ExceptionRecord->ExceptionInformation[1]));
        }
    }
    AppendStack(1);
    FlushAndExit(kExitException);
    return EXCEPTION_EXECUTE_HANDLER;
}

}  // namespace detail

// 幂等：多处安装只生效一次。
inline void Install() {
    static bool installed = false;
    if (installed) {
        return;
    }
    installed = true;

    // 所有报告类别都走文件/钩子，绝不进弹窗。
    // 注意：_CrtSetReportMode/_CrtSetReportFile/_CrtSetReportHook* 只在 _DEBUG 下声明，
    // Release 配置里 CRTH 本来就无弹窗，只有 SEH 过滤器起作用。
#ifdef _DEBUG
    (void)::_CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_FILE);
    (void)::_CrtSetReportFile(_CRT_WARN, _CRTDBG_FILE_STDERR);
    (void)::_CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    (void)::_CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    (void)::_CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    (void)::_CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    // UNICODE 构建里 _STL_VERIFY 走 _CrtDbgReportW → 只认宽字符 hook；
    // 窄的也装一份，防止某条路径用 _CrtDbgReport。
    (void)::_CrtSetReportHookW2(_CRT_RPTHOOK_INSTALL, &detail::CrtReportHookW);
    (void)::_CrtSetReportHook2(_CRT_RPTHOOK_INSTALL, &detail::CrtReportHookA);
#endif

    (void)::_set_invalid_parameter_handler(&detail::InvalidParameterHandler);
    (void)::_set_purecall_handler(&detail::PurecallHandler);
    // 0 = 不打 "abort() has been called" 文本、不调 ReportFault（后者会拉 WER 弹窗）。
    (void)::_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);

    std::set_terminate(&detail::TerminateHandler);
    std::set_new_handler(nullptr);
    ::SetUnhandledExceptionFilter(&detail::UnhandledFilter);
}

}  // namespace utils::fatal

// 模块私有区：导入本模块即自动安装钩子（Install 自身幂等）。
module :private;

namespace {
struct FatalTrapAutoInstall {
    FatalTrapAutoInstall() { ::utils::fatal::Install(); }
};
[[maybe_unused]] const FatalTrapAutoInstall g_fatalTrapAutoInstall{};
}  // namespace
