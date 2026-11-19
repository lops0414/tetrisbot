// ============================================================================
//  utils.property —— 统一属性（property）设施
//
//  规则：
//    * 本文件是模块接口单元，文件名保持 .hpp，不使用 .cppm。
//    * 所有 set_xxx / get_xxx 风格的可变配置，一律用 common::Property 表达：
//          common::Property<int> threshold { getter, setter };
//          threshold = 10;                 // 写入（经过拦截器 / setter / 变更回调）
//          int v = threshold;              // 读取（getter，缺省返回 T{}）
//    * 本模块只导出 Property 及其配套类型，实现细节不导出。
// ============================================================================
export module utils.property;

export import std;

export namespace common {

template <typename T>
class Property {
public:
	using Getter = std::function<T()>;
	using Setter = std::function<void(const T&)>;

	// 返回 true 表示“拦截本次写入”，属性值保持不变。
	using WriteInterceptor = std::function<bool(const T&)>;
	using ChangedCallback = std::function<void(const T&)>;

	Property() = default;

	explicit Property(Getter getter)
		: getter_(std::move(getter)) {
	}

	Property(Getter getter, Setter setter)
		: getter_(std::move(getter)), setter_(std::move(setter)) {
	}

	Property(const Property&) = delete;
	Property& operator=(const Property&) = delete;
	Property(Property&&) = default;
	Property& operator=(Property&&) = default;

	template <typename U>
		requires (!std::same_as<std::remove_cvref_t<U>, Property>) && std::constructible_from<T, U>
	Property& operator=(U&& value) {
		T typed(std::forward<U>(value));
		if (interceptor_ && interceptor_(typed)) {
			return *this;
		}
		if (setter_) {
			setter_(typed);
		}
		if (changed_) {
			changed_(typed);
		}
		return *this;
	}

	void ChangedInvolve(ChangedCallback callback) {
		changed_ = std::move(callback);
	}

	void SetWriteInterceptor(WriteInterceptor interceptor) {
		interceptor_ = std::move(interceptor);
	}

	[[nodiscard]] bool HasWriteInterceptor() const {
		return static_cast<bool>(interceptor_);
	}

	// 只读访问；未绑定 getter 时返回 T{}。
	[[nodiscard]] T Get() const {
		return getter_ ? getter_() : T{};
	}

	operator T() const {
		return Get();
	}

private:
	Getter getter_;
	Setter setter_;
	WriteInterceptor interceptor_;
	ChangedCallback changed_;
};

}  // namespace common