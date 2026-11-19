// ============================================================================
//  traits —— 只放编译期 / 模板元编程设施（traits helper）
//
//  【规则】本文件（模块 traits）只允许出现：
//      * 类型萃取、可变参数展开、编译期序列 / 编译期数组等模板元编程；
//      * constexpr 工具函数与字面量（如 operator""_r、BitCount）。
//  【禁止】不要在这里放运行期的容器、锁、线程、协程等类。
//
//  运行期组件已拆分到同目录，各自成为独立模块：
//      3rdparty/tool/bitwise.h    -> tool.bitwise    : bitwise::min / max / abs
//      3rdparty/tool/containers.h -> tool.containers : trivail_vector / dynamic_bitset
//      3rdparty/tool/sync.h       -> tool.sync       : Spinlock / exclusive_lock /
//                                                      atomic_mutex / atomic_shared_mutex
//      3rdparty/tool/stack.h      -> tool.stack      : lock_free_stack
//      3rdparty/tool/coro.h       -> tool.coro       : coro::async_manual_reset_event / coro::task
// ============================================================================
export module traits;

export import std;

// ---------------------------------------------------------------------------
//  基础类型萃取
// ---------------------------------------------------------------------------

export template <class Enum>
constexpr std::underlying_type_t<Enum> enum_type_value(Enum e) noexcept {
	return static_cast<std::underlying_type_t<Enum>>(e);
}

export template<template<class...Ts> class Container, class T>
using type_all_type = Container<T, T*, const T*>;

export template<class T>
using no_const_pointer_t = std::add_pointer_t<std::remove_cv_t<std::remove_pointer_t<T>>>;

// 同时持有 值 / 指针 / 常量指针 的“三态引用”容器。
export template<class T>
struct type_all_t : public type_all_type<std::variant, T> {
	using base_type = type_all_type<std::variant, T>;
	using base_type::base_type;
	using base_type::operator=;
	using type = T;

	inline static struct {
		template<class U>
		auto operator()(U&& arg) -> std::conditional_t<std::is_const_v<std::remove_reference_t<U>>, const type&, type&> {
			if constexpr (std::is_pointer_v<std::decay_t<U>>)
				return *const_cast<no_const_pointer_t<std::decay_t<U>>>(arg);
			else
				return arg;
		};
	} visitor;

	operator T& () {
		return std::visit(visitor, *this);
	}

	operator const T& () const {
		return std::visit(visitor, *this);
	}

	T& operator()() {
		return std::visit(visitor, *this);
	}

	const T& operator()() const {
		return std::visit(visitor, *this);
	}

	T& operator*() {
		return std::visit(visitor, *this);
	}

	const T& operator*() const {
		return std::visit(visitor, *this);
	}

	T* operator->() {
		return &std::visit(visitor, *this);
	}

	const T* operator->() const {
		return &std::visit(visitor, *this);
	}
};

// ---------------------------------------------------------------------------
//  编译期极值：extremum_v<Cmp, v0, v1, ...> -> std::pair{min, max}
// ---------------------------------------------------------------------------

export template <auto ... Is>
struct List {};

export template<auto Cmp, class List_t>
struct extremum;

template<auto Cmp, auto I0>
struct extremum<Cmp, List<I0>> {
	template<bool reverse>
	static constexpr auto select = reverse ^ Cmp(I0, I0) ? I0 : I0;
	static constexpr auto value = std::pair{ select<false>, select<true> };
};

template<auto Cmp, auto I0, auto ...Is>
struct extremum<Cmp, List<I0, Is...>> {
	using rest = extremum<Cmp, List<Is...>>;
	template<bool reverse>
	static constexpr auto select = reverse ^ Cmp(I0, rest::template select<reverse>) ? I0 : rest::template select<reverse>;
	static constexpr auto value = std::pair{ select<false>, select<true> };
};

export template<auto Cmp, auto...Val>
constexpr auto extremum_v = extremum<Cmp, List<Val...>>::value;

// ---------------------------------------------------------------------------
//  函数 / 成员函数萃取
// ---------------------------------------------------------------------------

export template <class T>
struct remove_noexcept {
	using type = T;
};
template <class R, class...Ts>
struct remove_noexcept<R(Ts...) noexcept> {
	using type = R(Ts...);
};
export template<class T>
using remove_noexcept_t = typename remove_noexcept<T>::type;

export template <class T>
struct function_traits : public function_traits<decltype(&std::remove_reference_t<T>::operator())> {};
template <class R, class C, class... Ts>
struct function_traits<R(C::*)(Ts...) const noexcept> : public function_traits<R(*)(Ts...)> {};
template <class R, class C, class... Ts>
struct function_traits<R(C::*)(Ts...) const> : public function_traits<R(*)(Ts...)> {};
template <class R, class C, class... Ts>
struct function_traits<R(C::*)(Ts...) noexcept> : public function_traits<R(*)(Ts...)> {};
template <class R, class C, class... Ts>
struct function_traits<R(C::*)(Ts...)> : public function_traits<R(*)(Ts...)> {};
template <class R, class... Ts>
struct function_traits<R(*)(Ts...)> : public function_traits<R(Ts...)> {};
template <class R, class... Ts>
struct function_traits<R(Ts...)> {
	using result_type = R;
	using arg_tuple = std::tuple<Ts...>;
	using ptr = R(*)(Ts...);
	static constexpr auto arity = sizeof...(Ts);
};

// 把成员函数指针展开成“自带 this 参数”的普通函数指针类型。
export template<class T>
struct self_args_func {
	template<class R, class...Ts>
	struct functor_from_tuple { using type = R(*)(Ts...); };

	template<class R, class...Ts>
	struct functor_from_tuple<R, std::tuple<Ts...>> : functor_from_tuple <R, Ts...> {};

	template<class F>
	struct class_member_type;

	template<class F, class U>
	struct class_member_type<U F::*> {
		using object_t = F;
		using object_pointer_t = F*;
		using member_t = U;
	};

	template<class... input_t>
	using tuple_cat_t = decltype(std::tuple_cat(std::declval<input_t>()...));

	using func_t = function_traits<T>;
	using Self = std::tuple<T>;

	using caller_from_this = std::conditional_t<std::is_member_function_pointer_v<T>,
		std::tuple<typename class_member_type<T>::object_pointer_t>, std::tuple<>>;

	using Concat = tuple_cat_t<Self, caller_from_this, typename func_t::arg_tuple>;
	using merged_type = functor_from_tuple<typename func_t::result_type, Concat>::type;
};

export template<auto K>
using self_args_func_t = self_args_func<decltype(K)>::merged_type;

// 就地重建（析构 + 定位 new）。
export template<class T, class...Ts>
void initial_place_with(T& obj, Ts&&...args) {
	std::destroy_at(&obj);
	new (&obj) T(std::forward<Ts>(args)...);
}

export using voidfun = void(*)();

// 把 lambda 转成无捕获函数指针（每线程一份拷贝）。
export template<class F>
auto lambda_to_void_function(F&& lambda) -> voidfun {
	static thread_local typename std::decay_t<F> lambda_copy = std::forward<F>(lambda);
	if constexpr (std::is_same_v<voidfun, std::decay_t<F>>)
		return lambda;
	initial_place_with(lambda_copy, lambda);
	return []() {
		return (*std::launder(&lambda_copy))();
		};
}

export template<class F>
auto lambda_to_pointer(F&& lambda) -> typename function_traits<std::remove_reference_t<F>>::ptr {
	static thread_local typename std::decay_t<F> lambda_copy = std::forward<F>(lambda);
	if constexpr (std::is_same_v<typename function_traits<std::remove_reference_t<F>>::ptr, std::decay_t<F>>)
		return lambda;
	initial_place_with(lambda_copy, lambda);
	return[]<class...Args>(Args...args) {
		return (*std::launder(&lambda_copy))(args...);
	};
}

export template<auto K, class F>
auto lambda_to_pointer_from(F&& lambda) -> self_args_func_t<K> {
	static thread_local typename std::decay_t<F> lambda_copy = std::forward<F>(lambda);
	if constexpr (std::is_same_v<self_args_func_t<K>, std::decay_t<F>>)
		return lambda;
	initial_place_with(lambda_copy, lambda);
	return[]<class...Args>(Args...args) {
		return (*std::launder(&lambda_copy))(args...);
	};
}

// ---------------------------------------------------------------------------
//  编译期整数序列工具
// ---------------------------------------------------------------------------

export template<std::size_t...I, class F>
constexpr auto with_sequence_impl(F&& func, std::index_sequence<I...>) {
	return func(std::integral_constant<std::size_t, I>{}...);
}

export template<std::size_t N, class F>
constexpr auto with_sequence(F&& func) {
	return with_sequence_impl(std::forward<F>(func), std::make_index_sequence<N>{});
}

export template <auto Pred, class Type, Type... I>
struct filter_integer_sequence_impl {
	template <class... T>
	static constexpr auto Unpack(std::tuple<T...>) {
		return std::integer_sequence<Type, T::value...>();
	}

	template <Type Val>
	using Keep = std::tuple<std::integral_constant<Type, Val>>;
	using Ignore = std::tuple<>;
	using Tuple = decltype(std::tuple_cat(std::conditional_t<(*Pred)(I), Keep<I>, Ignore>()...));
	using Result = decltype(Unpack(Tuple()));
};

export template <class T, T... As, T... Bs>
constexpr std::integer_sequence<T, As..., Bs...> operator+(std::integer_sequence < T, As...>,
	std::integer_sequence < T, Bs...>)
{
	return {};
}

export template <class F, class T, T Val>
constexpr auto filter_single(std::integer_sequence<T, Val>, F predicate) {
	if constexpr (predicate(Val)) {
		return std::integer_sequence<T, Val>{};
	}
	else {
		return std::integer_sequence<T>{};
	}
}

export template <class F, class T, T... Vals>
constexpr auto filter(std::integer_sequence<T, Vals...>, F predicate) {
	return (filter_single(std::integer_sequence<T, Vals>{}, predicate) + ...);
}

export template <class Pred, class Type, Type... I>
constexpr auto filter_integer_sequence(std::integer_sequence<Type, I...> sequence, Pred p) {
	return filter(sequence, p);
}

export template<std::size_t N>
constexpr auto bit_seq_tuple(std::size_t v) {
	return with_sequence<N>([&](auto...c) {
		return std::make_tuple(1 & v >> c...);
		});
}

export template<class... Args>
constexpr auto tuple_to_array(const std::tuple<Args...>& t) {
	constexpr auto N = sizeof...(Args);
	return with_sequence<N>([&](auto...c) {
		return std::array{ std::get<c.value>(t)... };
		});
}

export template<class T, class...Ts>
constexpr auto any_is_same_v = (std::is_same_v<T, Ts> || ...);

// ---------------------------------------------------------------------------
//  编译期友好的位计数与数字字面量
// ---------------------------------------------------------------------------

export auto BitCount(auto...v) {
	return (std::popcount(static_cast<unsigned>(v)) + ...);
}

// 例：1001111111_r -> 按二进制位解析的整数。
export template<char...num>
constexpr int operator"" _r()
{
	auto value = 0, n = 0;
	return ((value = num - '0' << n++ | value), ...);
}

// 就地重建（运行期小工具，模板形态，故保留在此）。
export template <class T, class... Args>
inline void InitClass(T& t, Args... args)
{
	t.~T();
	new (&t) T(args...);
}