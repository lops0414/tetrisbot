// ============================================================================
//  tool.containers —— 运行期容器（从旧 tool.h 拆出）
//
//  trivail_vector : 只支持可平凡拷贝类型的紧凑动态数组
//  dynamic_bitset : 基于 trivail_vector<int32_t> 的位图
//
//  文件名保持 .h，本文件是模块接口单元。
// ============================================================================
export module tool.containers;

export import std;

export template<class T, std::enable_if_t<std::is_trivially_copyable_v<T>, int> = 0>
class trivail_vector {
private:
	T* ptr = nullptr;
	std::size_t capacity = 0, count = 0;

	auto grow_capcity(std::size_t capacity) {
		return capacity < 8 ? 8 : capacity << 1;
	}

	void free_array(std::size_t oldCount) {
		reallocate(type_size * oldCount, 0);
	}

	void grow_array(std::size_t oldCount, std::size_t newCount) {
		reallocate(type_size * oldCount, type_size * newCount);
	}

	bool reallocate(std::size_t oldSize, std::size_t newSize) {
		if (newSize == 0) {
			std::free(ptr);
			return false;
		}
		decltype(ptr) prev = nullptr;
		if (ptr = static_cast<T*>(std::realloc(prev = ptr, newSize))) {
			return true;
		}
		else {
			ptr = prev;
			throw std::bad_alloc{};
			return false;
		}
	}

	void expand() {
		auto old_capacity = capacity;
		capacity = grow_capcity(old_capacity);
		grow_array(old_capacity, capacity);
	}

	void copy(T* dest, const T* src) {
		if constexpr (std::is_trivial_v<T>) {
			std::memcpy(dest, src, type_size);
		}
		else {
			dest->operator = (*src);
		}
	}

public:
	static const auto type_size = sizeof(T);

	class Iterator
	{
	public:
		using iterator_category = std::forward_iterator_tag;
		using difference_type = std::ptrdiff_t;
		using value_type = T;
		using pointer = T*;
		using reference = T&;

		pointer m_ptr;

		Iterator(pointer ptr) noexcept : m_ptr(ptr) {}
		reference operator[](int n) { return *(m_ptr + n); }
		reference operator*() const { return *m_ptr; }
		pointer operator->() { return m_ptr; }
		Iterator& operator++() { m_ptr++; return *this; }
		Iterator operator++(int) { Iterator tmp = *this; ++(*this); return tmp; }
		Iterator& operator--() { m_ptr--; return *this; }
		Iterator operator--(int) { Iterator tmp = *this; --(*this); return tmp; }
		difference_type operator-(const Iterator& n) const { return m_ptr - n.m_ptr; }
		Iterator& operator+=(int n) { m_ptr += n; return *this; }
		Iterator& operator-=(int n) { m_ptr -= n; return *this; }
		friend Iterator operator- (const Iterator& a, int n) { Iterator temp = a; return temp -= n; };
		friend Iterator operator+ (const Iterator& a, int n) { Iterator temp = a; return temp += n; };
		friend Iterator operator+ (int n, const Iterator& a) { Iterator temp = a; return temp += n; };
		friend bool operator== (const Iterator& a, const Iterator& b) { return a.m_ptr == b.m_ptr; };
		friend bool operator!= (const Iterator& a, const Iterator& b) { return a.m_ptr != b.m_ptr; };
		friend bool operator< (const Iterator& a, const Iterator& b) { return a.m_ptr < b.m_ptr; };
		friend bool operator> (const Iterator& a, const Iterator& b) { return a.m_ptr > b.m_ptr; };
		friend bool operator>= (const Iterator& a, const Iterator& b) { return !(a.m_ptr < b.m_ptr); };
		friend bool operator<= (const Iterator& a, const Iterator& b) { return !(a.m_ptr > b.m_ptr); };
	};

public:
	trivail_vector() {
	}

	~trivail_vector() {
		std::free(ptr);
	}

	trivail_vector(std::initializer_list<T> list) {
		count = list.size();
		reserve(count);
		std::memcpy(ptr, std::data(list), type_size * count);
	}

	trivail_vector(std::size_t _count) {
		reserve(_count);
		count = _count;
		if (ptr) {
			std::memset(ptr, 0, type_size * count);
		}
	}

	trivail_vector(const trivail_vector& p) {
		operator=(p);
	}

	trivail_vector& operator=(const trivail_vector& p) {
		if (this != &p) {
			if (capacity != p.size()) {
				free(ptr);
				reallocate(type_size * capacity, type_size * p.size());
			}
			capacity = p.count;
			count = p.count;
			memcpy(ptr, p.ptr, p.size() * p.type_size);
		}
		return *this;
	}

	T* data() {
		return ptr;
	}

	void reserve(std::size_t _capacity) {
		if (_capacity <= capacity) {
			return;
		}
		auto* grown = static_cast<T*>(std::realloc(ptr, type_size * _capacity));
		if (grown == nullptr) {
			throw std::bad_alloc{};
		}
		ptr = grown;
		capacity = _capacity;
	}

	void resize(std::size_t _count) {
		count = _count;
	}

	auto size() const {
		return count;
	}

	auto capacitys() const {
		return capacity;
	}

	void push_back(const T& value) {
		if (capacity < count + 1) {
			expand();
		}
		copy(ptr + count, &value);
		count++;
	}

	template<class...Ts>
	void emplace_back(Ts&&...ts) {
		if (capacity < count + 1) {
			expand();
		}
		new (ptr + count) T(std::forward<Ts>(ts)...);
		count++;
	}

	T& front() { return ptr[0]; }
	T& back() { return ptr[count - 1]; }
	bool empty() { return count == 0; }
	void clear() { count = 0; }

	Iterator insert(Iterator pos, const T& value) {
		auto ptr = pos.get();
		if (capacity < count + 1) {
			expand();
		}
		auto len = end().get() - ptr;
		std::memmove(ptr + 1, ptr, len * type_size);
		copy(ptr, &value);
		count++;
		return pos;
	}

	Iterator erase(Iterator pos) {
		auto ptr = pos.get();
		auto len = end().get() - ptr;
		std::memmove(ptr - 1, ptr, len * type_size);
		count--;
		return pos;
	}

	T& operator[](std::size_t index) noexcept {
		return ptr[index];
	}

	Iterator begin() { return Iterator(&ptr[0]); }
	Iterator end() { return Iterator(&ptr[count]); }
};

export class dynamic_bitset {
private:
	int section(int n) {
		return n >> 5;
	}

	int index(int n) {
		return n & 31;
	}

	trivail_vector<std::int32_t> bits;

public:
	dynamic_bitset(int n) noexcept : bits(std::ceil(n / 32.)) {
	}

	template<bool value>
	void set_value(int n) {
		if constexpr (value)
			bits[section(n)] |= 1 << index(n);
		else
			bits[section(n)] &= ~(1 << index(n));
	}

	bool has_value(int n) {
		return bits[section(n)] & (1 << index(n));
	}
};