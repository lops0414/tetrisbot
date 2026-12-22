// ============================================================================
//  Tetris:Base —— 基础数据结构（棋盘 / 方块 / 操作 / 查找表）
//
//  规则：本文件是模块分区接口单元，文件名保持 .h。
//  基础分区不依赖 Game / Core，只依赖编译期工具与容器模块。
// ============================================================================
export module Tetris:Base;

export import std;
import traits;           // 编译期 / 模板元编程（minoData 的旋转表）
import tool.bitwise;     // bitwise::min / max
import tool.containers;  // trivail_vector / dynamic_bitset
import utils.console;    // 所有打印统一走 utils::console

export enum class Piece : int { Trash = -2, None = -1, O, I, T, L, J, S, Z };
export enum class Oper { None = -1, Left, Right, SoftDrop, HardDrop, Hold, Cw, Ccw, DropToBottom };
export enum class TSpinType { None = -1, TSpinMini, TSpin };

// 说明：不再向 namespace std 塞东西（那属于未定义行为）。
// 这些自由函数位于全局命名空间，ADL 足以让 `os << piece` 工作。
export std::string to_string(const Oper&);
export std::string to_string(const Piece&);
export std::string to_string(const TSpinType&);
export std::string to_string(const std::vector<Oper>&);

export template<class T>
auto operator<<(std::ostream& os, T const& t) -> decltype(t.print(os), os)
{
	t.print(os);
	return os;
}

export std::ostream& operator<<(std::ostream&, const Oper&);
export std::ostream& operator<<(std::ostream& out, const std::vector<Oper>&);
export std::ostream& operator<<(std::ostream&, const Piece&);
export std::ostream& operator<<(std::ostream&, const TSpinType&);

export struct Pos {
	Pos() noexcept = default;
	constexpr Pos(int _x, int _y) noexcept : x(_x), y(_y) {}
	bool operator==(const Pos& a) const {
		return x == a.x && y == a.y;
	}
	int x, y;

	friend Pos operator+(const Pos& lhs, const Pos& rhs) {
		return Pos{ lhs.x + rhs.x, lhs.y + rhs.y };
	}

};

export template<class T>
struct minoDatas {
	T points;
	Pos x_range;
	Pos y_range;
};

template< class T, class... U >
minoDatas(T, U...) -> minoDatas<T>;

export template<std::size_t...Is>
struct minoData {
	constexpr static std::size_t len = sizeof...(Is);
	static constexpr auto matrix = tuple_to_array(std::tuple_cat(bit_seq_tuple<len>(Is)...));

	template <std::size_t n = 1, class T, std::size_t N>
	static constexpr auto matrix_cw(std::size_t  l, const std::array<T, N>& seq) -> std::array<T, N>{
		if constexpr (n == 0)
			return seq;
		else {
			return matrix_cw<n - 1>(l, with_sequence<N>([&](auto...c) {
				return std::array{ seq[(static_cast<int>(c.value % l)) * l + l - 1 - static_cast<int>(c.value / l)]... }; }
			));
		}
	}

	template<auto...ts>
	struct from_minoPoints{
		static constexpr auto get() {
			auto rangexs = extremum_v < [](auto p1, auto p2) {return p1.x < p2.x; }, ts... > ;
			auto rangeys = extremum_v < [](auto p1, auto p2) {return p1.y < p2.y; }, ts... > ;
			return minoDatas{ 
				std::array{ ts... },
				Pos{ rangexs.first.x, rangexs.second.x },
				Pos{ rangeys.first.y, rangeys.second.y }
			};
		}
	};

	template<std::size_t n>
	static constexpr auto point() {
		return with_sequence_impl(
			[&](auto...Ints) {return from_minoPoints < Pos{ Ints.value % len, Ints.value / len }... > ::get(); },
			filter_integer_sequence(std::make_index_sequence<len * len>(), [&](auto c) {return matrix_cw<n>(len, matrix)[c]; })
		);
	}

	static constexpr auto points = with_sequence<4>([](auto...c) {
		return std::array{ point<c>()... };
		});

};

export template<class TetrisMap>
struct TetrisMapDelegate {
	TetrisMap& map;
	std::initializer_list<std::size_t> rows;

	TetrisMapDelegate(TetrisMap& _map, const std::initializer_list<std::size_t>& _rows) :
		map(_map), rows(_rows) {}

	TetrisMapDelegate& operator=(std::initializer_list<std::size_t> bits) {
		auto row_it = rows.begin();
		int i = 0;
		for (auto& value : bits) {
			if (row_it != rows.end()) {
				i = static_cast<int>(*row_it);
				++row_it;
			}
			else {
				++i;
			}
			map.set_row(i, static_cast<std::uint64_t>(value));
		}
		return *this;
	}
};


export class TetrisMap {
public:
	int width, height, roof, count;
	// 竖板存储：data[x] 的 bit y 表示 (x, y) 被占用（y=0 为底部）。
	// 行级接口（operator[] / set_row / row）保留，供旧的初始化与渲染代码使用。
	std::uint64_t* data;
	int* top;

	struct RowRef {
		TetrisMap& map;
		int y;

		RowRef& operator=(std::uint64_t bits) noexcept {
			map.set_row(y, bits);
			return *this;
		}
		RowRef& operator|=(std::uint64_t bits) noexcept {
			map.set_row(y, map.row(y) | bits);
			return *this;
		}
		RowRef& operator&=(std::uint64_t bits) noexcept {
			map.set_row(y, map.row(y) & bits);
			return *this;
		}
		operator std::uint64_t() const noexcept { return map.row(y); }
	};

	TetrisMap(int _width = 0, int _height = 0) noexcept : width(_width), height(_height), roof(0), count(0), data(nullptr), top(nullptr) {
		data = new std::uint64_t[width]();
		top = new int[width]();
	}

	TetrisMap(int _width, int _height, std::initializer_list<std::pair<int, int>> list) noexcept : TetrisMap(_width, _height) {
		for (const auto& [idx, v] : list) {
			set_row(idx, static_cast<std::uint64_t>(v));
		}
		update();
	}

	TetrisMap(const TetrisMap& p) noexcept {
		width = p.width, height = p.height, roof = p.roof, count = p.count;
		data = new std::uint64_t[width];
		top = new int[width];
		std::copy(p.data, p.data + width, data);
		std::copy(p.top, p.top + width, top);
	}

	TetrisMap(TetrisMap&& p) noexcept {
		width = p.width, height = p.height, roof = p.roof, count = p.count;
		data = std::exchange(p.data, nullptr);
		top = std::exchange(p.top, nullptr);
	}

	TetrisMap& operator=(const TetrisMap& p) noexcept {
		if (this != &p) {
			if (width != p.width) {
				delete[] data, delete[] top;
				data = new std::uint64_t[p.width];
				top = new int[p.width];
			}
			width = p.width, height = p.height, roof = p.roof, count = p.count;
			std::copy(p.data, p.data + width, data);
			std::copy(p.top, p.top + width, top);
		}
		return *this;
	}

	TetrisMap& operator=(TetrisMap&& p) noexcept {
		if (this != &p) {
			width = p.width, height = p.height, roof = p.roof, count = p.count;
			delete[] data, delete[] top;
			data = std::exchange(p.data, nullptr);
			top = std::exchange(p.top, nullptr);
		}
		return *this;
	}

	~TetrisMap() {
		delete[] data, delete[] top;
		data = nullptr;
		top = nullptr;
	}

	bool operator==(const TetrisMap& p) const {
		return width == p.width && height == p.height && count == p.count
			&& (!std::memcmp(data, p.data, static_cast<std::size_t>(width) * sizeof(std::uint64_t)));
	}

	[[nodiscard]] std::uint64_t row_bits() const noexcept {
		return (height >= 64) ? ~0ULL : ((1ULL << height) - 1ULL);
	}

	[[nodiscard]] std::uint64_t full_row_bits() const noexcept {
		return (width >= 64) ? ~0ULL : ((1ULL << width) - 1ULL);
	}

	// 参考实现 ColBoard::clear 的位图消行，返回被消除的行号（升序）。
	auto clear() {
		std::vector<int> change;
		std::uint64_t mask = ~0ULL;
		for (int x = 0; x < width; ++x) {
			mask &= data[x];
		}
		mask &= row_bits();
		if (mask == 0ULL) {
			return change;
		}
		for (int y = 0; y < height; ++y) {
			if ((mask >> y) & 1ULL) {
				change.push_back(y);
			}
		}

		const int tz = std::countr_zero(mask);
		const std::uint64_t sh = mask >> tz;
		for (int x = 0; x < width; ++x) {
			const std::uint64_t low = data[x] & ((1ULL << tz) - 1ULL);
			std::uint64_t hi = data[x] >> tz;
			switch (sh) {
			case 0b0001: hi >>= 1; break;
			case 0b0011: hi >>= 2; break;
			case 0b0111: hi >>= 3; break;
			case 0b1111: hi >>= 4; break;
			case 0b0101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 3) << 1); break;
			case 0b1001: hi = ((hi >> 1) & 0b0011ULL) | ((hi >> 4) << 2); break;
			case 0b1011: hi = ((hi >> 2) & 0b0001ULL) | ((hi >> 4) << 1); break;
			case 0b1101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 4) << 1); break;
			default: {
				std::uint64_t nw = low;
				int dst = tz;
				for (int b = tz; b < height; ++b) {
					if (((mask >> b) & 1ULL) == 0ULL) {
						if (((data[x] >> b) & 1ULL) != 0ULL) {
							nw |= (1ULL << dst);
						}
						++dst;
					}
				}
				data[x] = nw;
				continue;
			}
			}
			data[x] = low | (hi << tz);
		}

		count -= static_cast<int>(change.size()) * width;
		roof = 0;
		for (int x = 0; x < width; ++x) {
			top[x] = 64 - std::countl_zero(data[x]);
			roof = bitwise::max(roof, top[x]);
		}
		return change;
	}

	// 行读取：把 10 列的第 y 位拼回行掩码（供旧的行级接口使用）。
	[[nodiscard]] std::uint64_t row(int y) const noexcept {
		if (y < 0 || y >= height) {
			return 0ULL;
		}
		std::uint64_t r = 0ULL;
		for (int x = 0; x < width; ++x) {
			if ((data[x] >> y) & 1ULL) {
				r |= (1ULL << x);
			}
		}
		return r;
	}

	void set_row(int y, std::uint64_t bits) noexcept {
		if (y < 0 || y >= height) {
			return;
		}
		const std::uint64_t bit = 1ULL << y;
		for (int x = 0; x < width; ++x) {
			if ((bits >> x) & 1ULL) {
				data[x] |= bit;
			}
			else {
				data[x] &= ~bit;
			}
		}
	}

	// 整行上移：底部写入 bits（游戏模式发垃圾行 / 挖掘用）。
	void push_row(std::uint64_t bits) noexcept {
		for (int x = 0; x < width; ++x) {
			data[x] = (data[x] << 1) | ((bits >> x) & 1ULL);
		}
		update();
	}

	template<bool value = true> void set(int x, int y) {
		if constexpr (value) data[x] |= (1ULL << y);
		else data[x] &= ~(1ULL << y);
	}

	int operator()(int x, int y) const {
		if (y < 0 || y > height - 1 || x < 0 || x > width - 1) return 1;
		else return (data[x] >> y) & 1;
	}

	TetrisMapDelegate<TetrisMap> operator[](std::initializer_list<std::size_t> list) {
		return { *this, list };
	}

	RowRef operator[](std::size_t index) noexcept {
		return RowRef{ *this, static_cast<int>(index) };
	}

	std::uint64_t operator[](std::size_t index) const noexcept {
		return row(static_cast<int>(index));
	}

	void update() {
		roof = count = 0;
		for (int x = 0; x < width; ++x) {
			const int h = 64 - std::countl_zero(data[x]);
			top[x] = h;
			count += std::popcount(data[x]);
			roof = bitwise::max(roof, h);
		}
	}

	void print(std::ostream& out) const {
		for (int y = height - 1; y >= 0; --y) { // draw field
			out << std::setw(2) << y << " ";
			for (int x = 0; x < width; x++)
			{
				out << ((*this)(x, y) ? "[]" : "  ");
			}
			out << "\n";
		}
	}

	void tops() {
		std::string msg = "top:";
		for (auto i = 0; i < width; i++) {
			msg += std::format("{}  ", top[i]);
		}
		utils::console("{}\n", msg);
	}
};

export class TetrisMapEx : public TetrisMap {
public:
	using colorDatasType = std::vector<std::vector<Piece>>;
	using pieceArrType = std::vector<Piece>;
	TetrisMapEx(int _width = 0, int _height = 0) noexcept : TetrisMap(_width, _height) {
		colorDatas.clear();
		colorDatas.insert(colorDatas.begin(), height, pieceArrType(_width, Piece::None));
	}

	TetrisMapEx(const TetrisMapEx& p) noexcept : TetrisMap(p) { colorDatas = p.colorDatas; }
	TetrisMapEx(TetrisMapEx&& p) noexcept :TetrisMap(std::move(p)) { colorDatas = std::move(p.colorDatas); }

	TetrisMapEx& operator=(const TetrisMapEx& p) noexcept {
		if (this != &p) {
			TetrisMap::operator=(p);
			colorDatas = p.colorDatas;
		}
		return *this;
	}

	TetrisMapEx& operator=(TetrisMapEx&& p) noexcept {
		if (this != &p) {
			TetrisMap::operator=(p);
			colorDatas = std::move(p.colorDatas);
		}
		return *this;
	}

	auto clear() {
		std::vector<int> change = TetrisMap::clear();
		auto offset = 0;
		for (const auto& i : change) {
			colorDatas.erase(colorDatas.begin() + i - offset);
			colorDatas.emplace_back(pieceArrType(width, Piece::None));
			offset++;
		}
		return change;
	}

	void update(bool isColor = true) {
		roof = count = 0;
		for (auto y = 0; y < height; y++)
			for (auto x = 0; x < width; x++) {
				if ((*this)(x, y)) {
					roof = bitwise::max(roof, y + 1), top[x] = bitwise::max(top[x], y + 1);
					count++;
					if (isColor && colorDatas[y][x] == Piece::None)
						colorDatas[y][x] = Piece::Trash;
				}
				else if (isColor) 
					colorDatas[y][x] = Piece::None;
			}
	}
	colorDatasType colorDatas;
};

export namespace customHash {
	template <class... Rest>
	inline void hashCombine(std::size_t& seed, const Rest&... rest) {
		((seed ^= std::hash<Rest>()(rest) + 0x9e3779b9 + (seed << 6) + (seed >> 2)), ...);
	}
}

export template<class TetrisNode>
class printNode {
	const TetrisMap& map;
	const TetrisNode& node;
	bool simple;
public:
	printNode(const TetrisMap& _map, const TetrisNode& _node, bool _simple)
		:map(_map), node(_node), simple(_simple) {}

	void print(std::ostream& out) const {
		auto points = node.data(node.rs).points;
		std::sort(points.begin(), points.end(), [](auto& lhs, auto& rhs) {return lhs.y == rhs.y ? lhs.x < rhs.x : lhs.y > rhs.y; });
		auto it = points.begin();
		for (int y = (!simple ? map.height - 1 : map.roof - 1); y >= 0; --y) {//draw field
			out << std::setw(2) << y << " ";
			for (int x = 0; x < map.width; x++)
			{
				if (it != points.end() && it->y + node.y == y && it->x + node.x == x) {
					out << (map(x, y) ? "XX" : "<>");
					++it;
				}
				else 
					out << (map(x, y) == 1 ? "[]" : "  ");
			}
			out << "\n";
		}
	}
};


export class TetrisNode {
public:
	Piece type;
	int x, y, rs;
	int step, moves;
	TSpinType typeTSpin;
	bool mini : 1;
	bool spin : 1;
	bool lastRotate : 1;

	TetrisNode(Piece _type, int _x, int _y, int _rs) noexcept :
		type(_type), x(_x), y(_y), rs(_rs),
		step(0), moves(0),
		mini(false), spin(false), lastRotate(false), typeTSpin(TSpinType::None) {}

	TetrisNode() = default;

	bool operator!=(const TetrisNode& rhs) const {
		return !operator==(rhs);
	}
	bool operator==(const TetrisNode& rhs) const {
		return type == rhs.type && x == rhs.x && y == rhs.y && rs == rhs.rs;
	}
	bool operator<(const TetrisNode& rhs) const {
		return type == rhs.type ? rs == rhs.rs ? x == rhs.x ? y < rhs.y : x < rhs.x : rs < rhs.rs :
			enum_type_value(type) < enum_type_value(rhs.type);
	}
	bool operator>(const TetrisNode& rhs) const {
		return type == rhs.type ? rs == rhs.rs ? x == rhs.x ? y > rhs.y : x > rhs.x : rs > rhs.rs :
			enum_type_value(type) > enum_type_value(rhs.type);
	}

	auto& data(int _rs) const {
		return rotateDatas[static_cast<int>(type)][_rs];
	}

	auto& data() const {
		return rotateDatas[static_cast<int>(type)][rs];
	}

	void shift(int dx, int dy) {
		x += dx, y += dy;
	}

	template<bool reverse = true>
	void rotate(int index = 1) {
		if constexpr (reverse) rs -= index;
		else rs += index;
		rs &= 3;
	}

	bool check(const TetrisMap& map, int x, int  y, int rs) const {
		const auto& points = data(rs).points;
		for (auto& point : points) {
			if (map(point.x + x, point.y + y)) 
				return false;
		}
		return true;
	}

	bool check(const TetrisMap& map, int x, int  y) const { return check(map, x, y, rs); }
	bool check(const TetrisMap& map) const { return check(map, x, y); }

	std::tuple<std::vector<Pos>, std::vector<int>> attachs(TetrisMapEx& map, int x, int y, int rs) const {
		std::vector<Pos> change;
		const auto& points = data(rs).points;
		for (auto& point : points) {
			auto py = point.y + y, px = point.x + x;
			map.set<true>(px, py);
			change.push_back(Pos{ px,py });
			map.colorDatas[py][px] = type;
			map.roof = bitwise::max(py + 1, map.roof);
			map.top[px] = bitwise::max(py + 1, map.top[px]);
			++map.count;
		}
		return { change, map.clear() };
	}

	template<bool clear = true>
	std::size_t attach(TetrisMap& map, int x, int y, int rs) {
		const auto& points = data(rs).points;
		for (auto& point : points) {
			auto px = point.x + x, py = point.y + y;
			map.set<true>(px, py);
			map.roof = bitwise::max(py + 1, map.roof);
			map.top[px] = bitwise::max(py + 1, map.top[px]);
			++map.count;
		}
		if constexpr(clear)
			return map.clear().size();
		else
			return 0;
	}

	std::size_t fillRows(TetrisMap& map, int x, int y, int rs, int* erase_piece = nullptr) const {
		const auto& points = data(rs).points;
		std::size_t count = 0;
		int full = (1 << map.width) - 1, pre = -1, erase_count = 0, row{};
		for (auto& point : points) {
			auto px = point.x + x, py = point.y + y;
			auto diff = pre != py;
			row = diff * static_cast<int>(map.row(py)) | !diff * row;
			row |= 1 << px;
			count += (row == full);
			erase_count += (row == full) * BitCount(row ^ static_cast<int>(map.row(py)));
			pre = py;
		}
		if (erase_piece)
			*erase_piece = erase_count;
		return count;
	}

	template<class T>
	auto& getHoriZontalNodes(const TetrisMap& map, T& out) const {
		auto node = *this;
		auto trans = 1 << 2 * (type != Piece::O);
		out.reserve(trans * map.width);
		for (auto i = 0; i++ < 4;) {
			const auto& points = data(node.rs).points;
			auto& [p0, p1] = data(node.rs).x_range;
			for (int n = -p0; n < map.width - p1; ++n) {
				out.emplace_back(type, n, node.y, node.rs);
			}
			if (type == Piece::O) 
				return out;
			node.rotate();
		}
		return out;
	}

	std::tuple<std::vector<Pos>, std::vector<int>> attachs(TetrisMapEx& map) { return attachs(map, x, y, rs); }
	template<bool clear = true>
	std::size_t attach(TetrisMap& map) { return attach<clear>(map, x, y, rs); }

	int getDrop(const TetrisMap& map) {
		const auto& points = data(rs).points;
		auto res = y + points.front().y - map.top[x + points.front().x];
		for (auto it = points.begin() + 1; it != points.end() && res >= 0; ++it) {
			res = bitwise::min(res, y + it->y - map.top[x + it->x]);
		}
		if (res < 0) {
			auto i = 0;
			if (!check(map, x, y)) 
				res = -1;
			else {
				while (check(map, x, y - i - 1)) ++i;
				res = i;
			}
		}
		return res;
	}

	auto& getkickDatas(bool dirReverse = false) {
		auto& r1 = rs;
		int i = (r1 << 1) + !dirReverse;
		return kickDatas[type == Piece::I][i];
	}

	bool open(const TetrisMap& map) const{
		const auto& points = data(rs).points;
		for (auto& point : points) {
			if (point.y + y < map.top[point.x + x]) return false;
		}
		return true;
	}

	TetrisNode drop(const TetrisMap& map) const {
		auto next = *this;
		next.shift(0, -next.getDrop(map));
		return next;
	}

	static TetrisNode spawn(Piece _type, const TetrisMap* map = nullptr, int dy = 0) {
		return TetrisNode{ _type, 3, dy + (_type == Piece::I ? -1 : 0) + (map != nullptr ? map->height - 3 : 0), 0 };
	}

	static std::optional<TetrisNode> shift(TetrisNode& tn, const TetrisMap& map, int x, int y) {
		if (tn.check(map, tn.x + x, tn.y + y)) {
			return std::make_optional<TetrisNode>(tn.type, tn.x + x, tn.y + y, tn.rs);
		}
		return std::nullopt;
	}

	template<bool reverse = true>
	static std::optional<TetrisNode> rotate(TetrisNode& tn, const TetrisMap& map) {
		if (tn.type == Piece::O) return std::nullopt;
		auto& kd = tn.getkickDatas(reverse);
		auto trans = tn.rs;
		if constexpr (reverse) trans--;
		else trans++;
		trans &= 3;
		if (!tn.check(map, tn.x, tn.y, trans)) {
			for (std::size_t i = 0; i < kd.size(); i += 2) {
				if (tn.check(map, tn.x + kd[i], tn.y + kd[i + 1], trans)) {
					return std::make_optional<TetrisNode>(tn.type, tn.x + kd[i], tn.y + kd[i + 1], trans);
				}
			}
			return std::nullopt;
		}
		return std::make_optional<TetrisNode>(tn.type, tn.x, tn.y, trans);
	}

	template<bool save = false>
	std::tuple<bool, bool> corner3(const TetrisMap& map) {
		auto mini = 0, sum = 0;
		switch (rs) {
		case 0:mini = map(x + 1, y); break;
		case 1:mini = map(x, y + 1); break;
		case 2:mini = map(x + 1, y + 2); break;
		case 3:mini = map(x + 2, y + 1); break;
		}
		sum = map(x, y) + map(x, y + 2) + map(x + 2, y) + map(x + 2, y + 2);
		if constexpr (save){
			this->spin = sum > 2;
			this->mini = mini;
		}
		return { sum > 2, mini };
	}

	void getTSpinType() {
		if (lastRotate) {
			if (mini && spin) typeTSpin = TSpinType::TSpinMini;
			else if (spin) typeTSpin = TSpinType::TSpin;
			else typeTSpin = TSpinType::None;
		}
	}

	int mean_y() const{
		//const auto& points = data(rs).points;
		auto& [y0, y1] = data(rs).y_range;
		//auto [y0, y1] = std::minmax_element(points.begin(), points.end(), [](auto& p0, auto& p1) {return p0.y < p1.y; });
		return ((y0 + y) + (y1 + y)) / 2;
	}

	void print(std::ostream& out) const {
		out << "Type:" << type << " Pos:[" << x << "," << y << "] Rs:" << rs;
	}

	auto mapping(const TetrisMap& map, bool simple = false) const {
		return printNode{ map, *this, simple };
	}

	static constexpr std::array rotateDatas{
		minoData<0, 6, 6, 0>::points, // O
		minoData<0, 0, 15, 0>::points, // I
		minoData<0, 7, 2>::points, // T
		minoData<0, 7, 4>::points, // L
		minoData<0, 7, 1>::points, // J
		minoData<0, 3, 6>::points, // S
		minoData<0, 6, 3>::points  // Z
	};

	static constexpr std::array kickDatas{
		std::array{//kickDatas for Piece Others
			std::array{ 1, 0, 1, 1, 0, -2, 1, -2},//0->L
			std::array{-1, 0, -1, 1, 0, -2, -1, -2},//0->R
			std::array{ 1, 0, 1, -1, 0, 2, 1, 2},//R->0
			std::array{ 1, 0, 1, -1, 0, 2, 1, 2},//R->2
			std::array{-1, 0, -1, 1, 0, -2, -1, -2},//2->R
			std::array{ 1, 0, 1, 1, 0, -2, 1, -2},//2->L
			std::array{-1, 0, -1, -1, 0, 2, -1, 2},//L->2
			std::array{-1, 0, -1, -1, 0, 2, -1, 2},//L->0
		},
		std::array{//kickDatas for Piece I
			std::array{-1, 0, 2, 0, -1, 2, 2, -1},//0->L
			std::array{-2, 0, 1, 0, -2, -1, 1, 2},//0->R
			std::array{ 2, 0, -1, 0, 2, 1, -1, -2},//R->0
			std::array{-1, 0, 2, 0, -1, 2, 2, -1},//R->2
			std::array{ 1, 0, -2, 0, 1, -2, -2, 1},//2->R
			std::array{ 2, 0, -1, 0, 2, 1, -1, -2},//2->L
			std::array{-2, 0, 1, 0, -2, -1, 1, 2},//L->2
			std::array{ 1, 0, -2, 0, 1, -2, -2, 1},//L->0
		}
	};
};

// 说明：不特化 std::hash（模块内往 namespace std 添加声明属于高风险行为）。
// 需要哈希时显式使用下面的函数对象。
export struct PosHash
{
	std::size_t operator()(const Pos& s) const noexcept
	{
		std::size_t seed = std::hash<int>{}(s.x);
		customHash::hashCombine(seed, s.y);
		return seed;
	}
};

export struct TetrisNodeHash
{
	std::size_t operator()(const TetrisNode& s) const noexcept
	{
		std::size_t seed = std::hash<int>{}(static_cast<int>(s.type));
		customHash::hashCombine(seed, s.x, s.y, s.rs);
		return seed;
	}
};

export struct TetrisMapHash
{
	std::size_t operator()(const TetrisMap& s) const noexcept
	{
		std::size_t seed = std::hash<int>{}(s.count);
		for (auto i = 0; i < s.roof; i++) {
			customHash::hashCombine(seed, s[i]);
		}
		return seed;
	}
};

export struct TetrisNodeMoveEx {
	std::size_t index;
	int step;
	bool locked;
};

export struct OperMark {
	TetrisNode node;
	Oper oper;
};


export template<class T, bool init = true>
class filterLookUp {
private:
	template<class T1, class T2, class T3>
	constexpr auto index(T1 x, T2 y, T3 r) noexcept {
		return (x * height << 2) + (y << 2) + r;
	}

	int width, height, count;

	template<bool is = true>
	auto get_index(const TetrisNode& target) {
		const auto& point_front = target.data().points[0];
		auto n = index(point_front.x + target.x, point_front.y + target.y, is ? target.rs : target.rs & 1);
		return n;
	}

	trivail_vector<T> elem;
	dynamic_bitset exist;

public:
	filterLookUp(const TetrisMap& map) :
		width(map.width), height(map.height), count(map.width* map.height * 4), exist(count)
	{
		elem.reserve(count);
		elem.resize(count);
	}

	template<bool is = true>
	void set(const TetrisNode& target, const T& value) {
		auto n = get_index<is>(target);
		elem[n] = value;
		exist.set_value<true>(n);
	}

	template<bool is = true, class...Ts>
	void set(const TetrisNode& target, Ts&&... value) {
		auto n = get_index<is>(target);
		new (&elem[n]) T(value...);
		exist.set_value<true>(n);
	}

	template<bool is = true>
	void clear(const TetrisNode& target) {
		auto n = get_index<is>(target);
		exist.set_value<false>(n);
	}

	template<bool is = true>
	bool contain(const TetrisNode& target) {
		auto n = get_index<is>(target);
		return exist.has_value(n);
	}

	template<bool is = true>
	T* get(const TetrisNode& target) {
		auto n = get_index<is>(target);
		return exist.has_value(n) ? std::addressof(elem[n]) : nullptr;
	}
};

template<class T>
class filterLookUp<T, false> {
public:
	filterLookUp(const TetrisMap& map) {}
};

// ============================================================================
//  SRS BFS 落点枚举（移植自 ref/pw-hbts-mcts.hpp 的 gather_piece_placements）
//
//  只做“给定方块 + 当前盘面 -> 全部可达落点”的枚举，不参与游戏状态推进。
//  坐标/踢墙/T-Spin 判定与参考实现一致；canon_footprint 按真实占用格去重。
//  目前用于和 Search::search 做速度 / 落点集合对比（见 test/exp/placement_bench.cpp）。
// ============================================================================
export namespace srs {

struct Cell {
	int dx, dy;
};

struct ShapeTable {
	std::array<std::array<std::array<Cell, 4>, 4>, 7> shapes{};
	std::array<std::array<Cell, 5>, 4> jlstz_cw{};
	std::array<std::array<Cell, 5>, 4> i_cw{};
};

consteval ShapeTable build_shapes() {
	ShapeTable t{};
	constexpr std::array<std::array<Cell, 4>, 7> kSpawn = { {
		{ { { 0, 2 }, { 1, 2 }, { 2, 2 }, { 3, 2 } } },
		{ { { 1, 2 }, { 2, 2 }, { 1, 1 }, { 2, 1 } } },
		{ { { 0, 1 }, { 1, 1 }, { 2, 1 }, { 1, 2 } } },
		{ { { 1, 2 }, { 2, 2 }, { 0, 1 }, { 1, 1 } } },
		{ { { 0, 2 }, { 1, 2 }, { 1, 1 }, { 2, 1 } } },
		{ { { 0, 2 }, { 0, 1 }, { 1, 1 }, { 2, 1 } } },
		{ { { 2, 2 }, { 0, 1 }, { 1, 1 }, { 2, 1 } } },
	} };
	constexpr std::array<int, 7> kBoxN = { 4, 4, 3, 3, 3, 3, 3 };
	for (int p = 0; p < 7; ++p) {
		t.shapes[p][0] = kSpawn[p];
		const int n = kBoxN[p];
		for (int r = 1; r < 4; ++r) {
			for (int i = 0; i < 4; ++i) {
				const auto [x, y] = t.shapes[p][r - 1][i];
				t.shapes[p][r][i] = (p == 1) ? Cell{ x, y } : Cell{ y, n - 1 - x };
			}
		}
	}
	t.jlstz_cw[0] = { { { 0, 0 }, { -1, 0 }, { -1, 1 }, { 0, -2 }, { -1, -2 } } };
	t.jlstz_cw[1] = { { { 0, 0 }, { 1, 0 }, { 1, -1 }, { 0, 2 }, { 1, 2 } } };
	t.jlstz_cw[2] = { { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, -2 }, { 1, -2 } } };
	t.jlstz_cw[3] = { { { 0, 0 }, { -1, 0 }, { -1, -1 }, { 0, 2 }, { -1, 2 } } };
	t.i_cw[0] = { { { 0, 0 }, { -2, 0 }, { 1, 0 }, { -2, -1 }, { 1, 2 } } };
	t.i_cw[1] = { { { 0, 0 }, { -1, 0 }, { 2, 0 }, { -1, 2 }, { 2, -1 } } };
	t.i_cw[2] = { { { 0, 0 }, { 2, 0 }, { -1, 0 }, { 2, 1 }, { -1, -2 } } };
	t.i_cw[3] = { { { 0, 0 }, { 1, 0 }, { -2, 0 }, { 1, -2 }, { -2, 1 } } };
	return t;
}

inline constexpr ShapeTable kShapes = build_shapes();

// 参考实现的 piece id：I=0,O=1,T=2,S=3,Z=4,J=5,L=6。
constexpr int ref_id(Piece p) noexcept {
	switch (p) {
	case Piece::I: return 0;
	case Piece::O: return 1;
	case Piece::T: return 2;
	case Piece::S: return 3;
	case Piece::Z: return 4;
	case Piece::J: return 5;
	case Piece::L: return 6;
	default: return -1;
	}
}

struct Action {
	int rot = 0;
	int x = 0;
	int y = 0;
	int spin = 0;   // 0=none, 1=mini, 2=T-Spin

	bool operator==(const Action&) const = default;
};

inline bool fits(const TetrisMap& map, int p, int rot, int x, int y) noexcept {
	for (const auto& c : kShapes.shapes[p][rot]) {
		const int gx = x + c.dx, gy = y + c.dy;
		if (gx < 0 || gx >= map.width || gy < 0 || gy >= map.height) {
			return false;
		}
		if (map(gx, gy) != 0) {
			return false;
		}
	}
	return true;
}

inline bool occupied(const TetrisMap& map, int x, int y) noexcept {
	return (x < 0 || x >= map.width || y < 0 || y >= map.height) ? true : (map(x, y) != 0);
}

inline int detect_tspin(const TetrisMap& map, int rot, int x, int y, bool last_rot, int kidx) noexcept {
	if (!last_rot) {
		return 0;
	}
	const bool tl = occupied(map, x, y + 2), tr = occupied(map, x + 2, y + 2);
	const bool bl = occupied(map, x, y), br = occupied(map, x + 2, y);
	if (int(tl) + int(tr) + int(bl) + int(br) < 3) {
		return 0;
	}
	const int front = (rot == 0) ? (int(tl) + int(tr))
		: ((rot == 1) ? (int(tr) + int(br))
			: ((rot == 2) ? (int(br) + int(bl)) : (int(bl) + int(tl))));
	return (front == 2 || kidx == 4) ? 2 : 1;
}

inline std::uint32_t canonical_footprint(int p, int rot, int x, int y) noexcept {
	std::uint8_t c[4]{};
	const auto& cells = kShapes.shapes[p][rot];
	for (int i = 0; i < 4; ++i) {
		c[i] = static_cast<std::uint8_t>((y + cells[i].dy) * 10 + (x + cells[i].dx));
	}
	auto sw = [](std::uint8_t& a, std::uint8_t& b) { if (a > b) { std::swap(a, b); } };
	sw(c[0], c[1]); sw(c[2], c[3]); sw(c[0], c[2]); sw(c[1], c[3]); sw(c[1], c[2]);
	return std::uint32_t(c[0]) | (std::uint32_t(c[1]) << 8)
		| (std::uint32_t(c[2]) << 16) | (std::uint32_t(c[3]) << 24);
}

inline std::array<Pos, 4> cells(Piece piece, const Action& act) noexcept {
	const int p = ref_id(piece);
	std::array<Pos, 4> out{};
	for (int i = 0; i < 4; ++i) {
		const auto& c = kShapes.shapes[p][act.rot][i];
		out[i] = Pos{ act.x + c.dx, act.y + c.dy };
	}
	return out;
}

struct State {
	int rot;
	int x;
	int y;
	bool last_rot;
	int kick;
};

// 与参考实现相同的 BFS + canonical footprint 去重。
// 把本项目 TetrisNode 的出生锚点换算成参考 SRS 锚点（形状只差一个平移）。
inline Action spawn_action(const TetrisMap& map, Piece piece) {
	Action act{};
	const int p = ref_id(piece);
	if (p < 0) {
		return act;
	}
	const TetrisNode node = TetrisNode::spawn(piece, &map, 0);
	const auto& pts = node.data(0).points;
	int our_min_x = pts[0].x, our_min_y = pts[0].y;
	for (int i = 1; i < 4; ++i) {
		our_min_x = (std::min)(our_min_x, pts[i].x);
		our_min_y = (std::min)(our_min_y, pts[i].y);
	}
	int ref_min_x = kShapes.shapes[p][0][0].dx, ref_min_y = kShapes.shapes[p][0][0].dy;
	for (int i = 1; i < 4; ++i) {
		ref_min_x = (std::min)(ref_min_x, kShapes.shapes[p][0][i].dx);
		ref_min_y = (std::min)(ref_min_y, kShapes.shapes[p][0][i].dy);
	}
	act.rot = 0;
	act.x = node.x + (our_min_x - ref_min_x);
	act.y = node.y + (our_min_y - ref_min_y);
	return act;
}

inline std::vector<Action> enumerate(const TetrisMap& map, Piece piece, bool seed_above = true, bool spawn_seed = false) {
	std::vector<Action> out;
	const int p = ref_id(piece);
	if (p < 0 || map.width <= 0 || map.height <= 0) {
		return out;
	}
	const int H = map.height;
	const int max_h = *std::max_element(map.top, map.top + map.width);
	const int vis_w = 12;   // x ∈ [-2, 9]
	// 参考实现的锚点在方块包围盒左上，落地时 y 可以是 -min_dy（最低 -3）。
	// 这里给 y 加 3 的偏移，避免像参考那样把“O 块贴地”的落点漏掉。
	constexpr int kYOffset = 3;
	const int vis_h = H + kYOffset;
	// 固定缓冲：避免每次枚举的堆分配，也不引入 thread_local 的析构注册。
	constexpr int kMaxVisH = 64 + kYOffset;
	std::array<std::uint8_t, 4 * vis_w * kMaxVisH> visited{};
	auto& visited_ref = visited;
	auto slot = [&](int r, int x, int y) -> std::uint8_t& {
		return visited[(static_cast<std::size_t>(r) * vis_w + (x + 2)) * vis_h + (y + kYOffset)];
	};
	std::array<State, 4096> queue;
	std::size_t queue_size = 0;
	auto push = [&](int r, int x, int y, bool last_rot, int kick) {
		if (x < -2 || x >= map.width || y < -kYOffset || y >= H) {
			return;
		}
		const std::uint8_t bit = last_rot ? 2U : 1U;
		if ((slot(r, x, y) & bit) == 0U && fits(map, p, r, x, y)) {
			slot(r, x, y) |= bit;
			if (queue_size < queue.size()) {
				queue[queue_size++] = State{ r, x, y, last_rot, kick };
			}
		}
	};

	if (spawn_seed) {
		const Action start = spawn_action(map, piece);
		push(start.rot, start.x, start.y, false, -1);
	}
	else if (max_h <= 15) {
		const int sy = max_h + 2;
		const int nr = (p == 1) ? 1 : 4;
		for (int r = 0; r < nr; ++r) {
			for (int x = -2; x < map.width; ++x) {
				if (!fits(map, p, r, x, sy)) {
					continue;
				}
				int yy = sy;
				while (yy > -kYOffset && fits(map, p, r, x, yy - 1)) {
					--yy;
				}
				push(r, x, yy, false, -1);
				if (seed_above) {
					for (int off = 1; off <= 3 && yy + off <= sy; ++off) {
						push(r, x, yy + off, false, -1);
					}
					push(r, x, sy, false, -1);
				}
			}
		}
	}
	else {
		push(0, 3, 18, false, -1);
	}

	struct Unique {
		std::uint32_t footprint;
		Action action;
	};
	std::array<Unique, 96> unique{};
	std::size_t unique_size = 0;

	for (std::size_t head = 0; head < queue_size; ++head) {
		const State st = queue[head];
		if (fits(map, p, st.rot, st.x, st.y - 1)) {
			push(st.rot, st.x, st.y - 1, false, -1);
		}
		else {
			const int spin = (p == 2)
				? detect_tspin(map, st.rot, st.x, st.y, st.last_rot, st.kick)
				: 0;
			const std::uint32_t fp = canonical_footprint(p, st.rot, st.x, st.y);
			bool merged = false;
			for (std::size_t ui = 0; ui < unique_size; ++ui) {
				auto& u = unique[ui];
				if (u.footprint == fp) {
					if (spin > u.action.spin) {
						u.action = Action{ st.rot, st.x, st.y, spin };
					}
					merged = true;
					break;
				}
			}
			if (!merged && unique_size < unique.size()) {
				unique[unique_size++] = Unique{ fp, Action{ st.rot, st.x, st.y, spin } };
			}
		}
		push(st.rot, st.x - 1, st.y, false, -1);
		push(st.rot, st.x + 1, st.y, false, -1);
		if (p != 1) {
			for (int dir : { 1, 3 }) {
				const int nr = (st.rot + dir) & 3;
				const auto& kicks = (p == 0) ? kShapes.i_cw : kShapes.jlstz_cw;
				const int krow = (dir == 1) ? st.rot : nr;
				const int sgn = (dir == 1) ? 1 : -1;
				for (int k = 0; k < 5; ++k) {
					const int nx = st.x + sgn * kicks[krow][k].dx;
					const int ny = st.y + sgn * kicks[krow][k].dy;
					if (fits(map, p, nr, nx, ny)) {
						push(nr, nx, ny, true, k);
						break;
					}
				}
			}
		}
	}

	for (std::size_t ui = 0; ui < unique_size; ++ui) {
		out.push_back(unique[ui].action);
	}
	return out;
}

}  // namespace srs
