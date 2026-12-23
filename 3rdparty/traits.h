// ============================================================================
//  traits —— 编译期 / 模板元编程精简工具集
// ============================================================================
export module traits;

export import std;

export template <class Enum>
constexpr std::underlying_type_t<Enum> enum_type_value(Enum e) noexcept {
	return static_cast<std::underlying_type_t<Enum>>(e);
}

// 同时持有 值 / 指针 / 常量指针 的轻量化三态引用视图（无 const_cast UB）
export template <class T>
struct type_all_t : std::variant<T, T*, const T*> {
	using base_type = std::variant<T, T*, const T*>;
	using base_type::base_type;
	using base_type::operator=;
	using type = T;

	const T& get() const noexcept {
		return std::visit([](const auto& arg) -> const T& {
			if constexpr (std::is_pointer_v<std::decay_t<decltype(arg)>>) return *arg;
			else return arg;
		}, *this);
	}

	operator const T& () const noexcept { return get(); }
	const T& operator()() const noexcept { return get(); }
	const T& operator*() const noexcept { return get(); }
	const T* operator->() const noexcept { return &get(); }
};

export constexpr int BitCount(auto... v) noexcept {
	return (static_cast<int>(std::popcount(static_cast<unsigned>(v))) + ...);
}

// 例：1001111111_r -> 按低位优先二进制解析的整数（供地形字面量使用）
export template <char... num>
constexpr int operator"" _r() noexcept {
	int value = 0, n = 0;
	((value |= (num - '0') << n++), ...);
	return value;
}
