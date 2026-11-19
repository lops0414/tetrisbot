// ============================================================================
//  utils.aver —— 断言 / 校验设施
//
//  规则：
//    * 全部断言、测试校验必须使用 aver::verify(condition, "message")。
//    * 它同时支持运行期与编译期：
//          constexpr bool ok = aver::verify(1 + 1 == 2);   // 编译期求值通过
//          aver::verify(ptr != nullptr, "ptr 不能为空");    // 运行期失败 → terminate
//    * 不受 NDEBUG / Release 影响：Release 下 assert 被抹掉，aver::verify 不会。
//    * 本文件是模块接口单元，文件名保持 .hpp。
// ============================================================================
export module utils.aver;

export import std;

export namespace aver {

struct source_msg {
	std::string_view text;
	std::source_location loc;

	template <class S>
		requires std::constructible_from<std::string_view, const S&>
	constexpr source_msg(const S& s, std::source_location l = std::source_location::current())
		: text(s), loc(l) {}
};

// 编译期求值失败时调用：该函数不是 constexpr，因此在常量求值中调用即为
// “非恒量表达式”，编译失败。
inline void compile_time_assertion_failed() {}

constexpr bool verify(bool condition, source_msg msg = "Assertion failed") {
	if (!condition) {
		if (std::is_constant_evaluated()) {
			compile_time_assertion_failed();
		}
		else {
			const std::string_view full_path = msg.loc.file_name();
			const auto pos = full_path.find_last_of("\\/");
			const std::string_view file_name =
				(pos == std::string_view::npos) ? full_path : full_path.substr(pos + 1);
			std::cerr << "[ASSERTION FAILED] " << msg.text << "\n  at [" << file_name << ":"
				<< msg.loc.line() << ":" << msg.loc.column() << " "
				<< msg.loc.function_name() << "]\n";
			std::cerr.flush();
			std::terminate();
		}
	}
	return true;
}

}  // namespace aver