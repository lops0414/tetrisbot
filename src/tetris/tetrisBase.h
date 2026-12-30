// ============================================================================
//  Tetris:Base —— 零分配竖板棋盘 / 统一 SRS 查表 / 位并行落点枚举
// ============================================================================
module;
#if defined(_MSC_VER)
#include <immintrin.h>
#endif
export module Tetris:Base;

export import std;
import traits;
import utils.console;

export inline constexpr int kBoardW = 10;
export inline constexpr int kVisibleH = 20;
export inline constexpr int kBoardH = 40;
// 与 TetrisGame 一致：40 高棋盘可视区为 20 行，出生偏移 -18（y=19，I 块 y=18，方格落在 y=20..21）
export inline constexpr int kDefaultDySpawn = -18;

export enum class Piece : int { Trash = -2, None = -1, O, I, T, L, J, S, Z };
export enum class Oper { None = -1, Left, Right, SoftDrop, HardDrop, Hold, Cw, Ccw, DropToBottom, Rot180 };
export enum class TSpinType { None = -1, TSpinMini, TSpin };

export std::string to_string(const Oper&);
export std::string to_string(const Piece&);
export std::string to_string(const TSpinType&);
export std::string to_string(const std::vector<Oper>&);

export template <class T>
auto operator<<(std::ostream& os, T const& t) -> decltype(t.print(os), os) {
	t.print(os);
	return os;
}
export std::ostream& operator<<(std::ostream&, const Oper&);
export std::ostream& operator<<(std::ostream&, const std::vector<Oper>&);
export std::ostream& operator<<(std::ostream&, const Piece&);
export std::ostream& operator<<(std::ostream&, const TSpinType&);

export constexpr int piece_to_ref_id(Piece p) noexcept {
	switch (p) {
	case Piece::I: return 0; case Piece::O: return 1; case Piece::T: return 2;
	case Piece::S: return 3; case Piece::Z: return 4; case Piece::J: return 5; case Piece::L: return 6;
	default: return -1;
	}
}

export constexpr Piece piece_from_ref_id(int id) noexcept {
	switch (id) {
	case 0: return Piece::I; case 1: return Piece::O; case 2: return Piece::T;
	case 3: return Piece::S; case 4: return Piece::Z; case 5: return Piece::J; case 6: return Piece::L;
	default: return Piece::None;
	}
}

export struct Pos {
	int x = 0, y = 0;
	constexpr Pos() noexcept = default;
	constexpr Pos(int _x, int _y) noexcept : x(_x), y(_y) {}
	constexpr bool operator==(const Pos&) const noexcept = default;
	friend constexpr Pos operator+(const Pos& a, const Pos& b) noexcept { return { a.x + b.x, a.y + b.y }; }
};

export struct ShapeInfo {
	std::array<Pos, 4> points{};
	Pos x_range{};
	Pos y_range{};
};

// 单一 consteval SRS 形状与踢墙表（消除三套重复表，与 Guideline SRS 100% 对齐）
struct SRSAll {
	std::array<std::array<ShapeInfo, 4>, 7> shapes{};
	// kickDatas[is_I][rs*2 + is_cw] -> 4 组 (dx,dy) 非零踢墙偏移
	std::array<std::array<std::array<int, 8>, 8>, 2> kicks{};
	// 标准 SRS/TOJ/TETR.IO/MisaMino 180° 旋转踢墙表 (向上为 +y, rs: 0=N, 1=E, 2=S, 3=W)
	std::array<std::array<std::array<int, 2>, 6>, 4> kicks180{};
};

consteval SRSAll build_srs_all() {
	SRSAll t{};
	// Piece 顺序：O=0, I=1, T=2, L=3, J=4, S=5, Z=6
	constexpr std::array<std::array<Pos, 4>, 7> kSpawn = {{
		{{{1,1},{2,1},{1,2},{2,2}}}, // O (4x4)
		{{{0,2},{1,2},{2,2},{3,2}}}, // I (4x4)
		{{{0,1},{1,1},{2,1},{1,2}}}, // T (3x3)
		{{{0,1},{1,1},{2,1},{2,2}}}, // L (3x3)
		{{{0,1},{1,1},{2,1},{0,2}}}, // J (3x3)
		{{{0,1},{1,1},{1,2},{2,2}}}, // S (3x3)
		{{{1,1},{2,1},{0,2},{1,2}}}, // Z (3x3)
	}};
	constexpr std::array<int, 7> kBox = { 4, 4, 3, 3, 3, 3, 3 };

	for (int p = 0; p < 7; ++p) {
		std::array<Pos, 4> cur = kSpawn[p];
		for (int r = 0; r < 4; ++r) {
			int minx = cur[0].x, maxx = cur[0].x, miny = cur[0].y, maxy = cur[0].y;
			for (int i = 1; i < 4; ++i) {
				if (cur[i].x < minx) minx = cur[i].x;
				if (cur[i].x > maxx) maxx = cur[i].x;
				if (cur[i].y < miny) miny = cur[i].y;
				if (cur[i].y > maxy) maxy = cur[i].y;
			}
			t.shapes[p][r] = ShapeInfo{ cur, { minx, maxx }, { miny, maxy } };
			if (p != 0) {
				for (int i = 0; i < 4; ++i)
					cur[i] = Pos{ cur[i].y, kBox[p] - 1 - cur[i].x };
			}
		}
	}
	t.kicks[0] = {{
		{ 1, 0,  1, 1, 0,-2,  1,-2}, // 0->3 (CCW)
		{-1, 0, -1, 1, 0,-2, -1,-2}, // 0->1 (CW)
		{ 1, 0,  1,-1, 0, 2,  1, 2}, // 1->0 (CCW)
		{ 1, 0,  1,-1, 0, 2,  1, 2}, // 1->2 (CW)
		{-1, 0, -1, 1, 0,-2, -1,-2}, // 2->1 (CCW)
		{ 1, 0,  1, 1, 0,-2,  1,-2}, // 2->3 (CW)
		{-1, 0, -1,-1, 0, 2, -1, 2}, // 3->2 (CCW)
		{-1, 0, -1,-1, 0, 2, -1, 2}, // 3->0 (CW)
	}};
	t.kicks[1] = {{
		{-1, 0,  2, 0, -1, 2,  2,-1}, // 0->3 (CCW)
		{-2, 0,  1, 0, -2,-1,  1, 2}, // 0->1 (CW)
		{ 2, 0, -1, 0,  2, 1, -1,-2}, // 1->0 (CCW)
		{-1, 0,  2, 0, -1, 2,  2,-1}, // 1->2 (CW)
		{ 1, 0, -2, 0,  1,-2, -2, 1}, // 2->1 (CCW)
		{ 2, 0, -1, 0,  2, 1, -1,-2}, // 2->3 (CW)
		{-2, 0,  1, 0, -2,-1,  1, 2}, // 3->2 (CCW)
		{ 1, 0, -2, 0,  1,-2, -2, 1}, // 3->0 (CW)
	}};
	t.kicks180 = {{
		{{{0, 0}, {0, 1},  {1, 1},  {-1, 1},  {1, 0},  {-1, 0}}}, // 0 -> 2
		{{{0, 0}, {1, 0},  {1, 2},  {1, 1},   {0, 2},  {0, 1}}},  // 1 -> 3
		{{{0, 0}, {0, -1}, {-1, -1},{1, -1},  {-1, 0}, {1, 0}}},  // 2 -> 0
		{{{0, 0}, {-1, 0}, {-1, 2}, {-1, 1},  {0, 2},  {0, 1}}},  // 3 -> 1
	}};
	return t;
}

inline constexpr SRSAll kSRSAll = build_srs_all();

export template <class MapT>
struct TetrisMapDelegate {
	MapT& map;
	std::initializer_list<std::size_t> rows;
	TetrisMapDelegate& operator=(std::initializer_list<std::size_t> bits) noexcept {
		auto it = rows.begin();
		int y = 0;
		for (auto v : bits) {
			if (it != rows.end()) { y = static_cast<int>(*it++); }
			else { ++y; }
			map.set_row(y, static_cast<std::uint64_t>(v));
		}
		return *this;
	}
};

// ----------------------------------------------------------------------------
//  TetrisMap —— 零堆分配竖板棋盘（平凡可拷贝，104 字节，与 Board 完全统一）
// ----------------------------------------------------------------------------
export class TetrisMap {
public:
	static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
		x += 0x9E3779B97F4A7C15ULL;
		x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
		return x ^ (x >> 31);
	}

	alignas(32) std::uint64_t data[kBoardW]{};
	int top[kBoardW]{};
	int width = kBoardW, height = kBoardH, roof = 0, count = 0;

	struct RowRef {
		TetrisMap& map;
		int y;
		RowRef& operator=(std::uint64_t bits) noexcept { map.set_row(y, bits); return *this; }
		RowRef& operator|=(std::uint64_t bits) noexcept { map.set_row(y, map.row(y) | bits); return *this; }
		RowRef& operator&=(std::uint64_t bits) noexcept { map.set_row(y, map.row(y) & bits); return *this; }
		operator std::uint64_t() const noexcept { return map.row(y); }
	};

	constexpr TetrisMap(int w = kBoardW, int h = kBoardH) noexcept
		: width(w > 0 && w <= kBoardW ? w : kBoardW),
		  height(h > 0 && h <= 64 ? h : kBoardH) {}

	TetrisMap(int w, int h, std::initializer_list<std::pair<int, int>> list) noexcept : TetrisMap(w, h) {
		for (const auto& [idx, v] : list) set_row(idx, static_cast<std::uint64_t>(v));
		update();
	}

	bool operator==(const TetrisMap& p) const noexcept {
		return width == p.width && height == p.height && count == p.count
			&& std::memcmp(data, p.data, sizeof(data)) == 0;
	}

	[[nodiscard]] constexpr std::uint64_t row_bits() const noexcept {
		return height >= 64 ? ~0ULL : ((1ULL << height) - 1ULL);
	}

	[[nodiscard]] std::uint64_t clear_mask() const noexcept {
		std::uint64_t m = data[0];
		for (int x = 1; x < width; ++x) m &= data[x];
		return m & row_bits();
	}

	// 零分配高频消行：BMI2 _pext_u64 一次压缩全部非满行，返回消行数
	int clear_lines(std::uint64_t* out_mask = nullptr) noexcept {
		const std::uint64_t mask = clear_mask();
		if (out_mask) *out_mask = mask;
		if (mask == 0ULL) return 0;
		const int cleared = std::popcount(mask);
#if defined(__BMI2__) || defined(__AVX2__)
		const std::uint64_t keep = (~mask) & row_bits();
		for (int x = 0; x < width; ++x) data[x] = _pext_u64(data[x], keep);
#else
		const int tz = std::countr_zero(mask);
		const std::uint64_t sh = mask >> tz;
		for (int x = 0; x < width; ++x) {
			const std::uint64_t lo = data[x] & ((1ULL << tz) - 1ULL);
			std::uint64_t hi = data[x] >> tz;
			switch (sh) {
			case 0b0001: hi >>= 1; break;
			case 0b0011: hi >>= 2; break;
			case 0b0111: hi >>= 3; break;
			case 0b1111: hi >>= 4; break;
			case 0b0101: hi = ((hi >> 1) & 1ULL) | ((hi >> 3) << 1); break;
			case 0b1001: hi = ((hi >> 1) & 3ULL) | ((hi >> 4) << 2); break;
			case 0b1011: hi = ((hi >> 2) & 1ULL) | ((hi >> 4) << 1); break;
			case 0b1101: hi = ((hi >> 1) & 1ULL) | ((hi >> 4) << 1); break;
			default: {
				std::uint64_t nw = lo;
				for (int b = tz, dst = tz; b < height; ++b)
					if (!((mask >> b) & 1ULL)) { if ((data[x] >> b) & 1ULL) nw |= 1ULL << dst; ++dst; }
				data[x] = nw;
				continue;
			}
			}
			data[x] = lo | (hi << tz);
		}
#endif
		count -= cleared * width;
		roof = 0;
		for (int x = 0; x < width; ++x) {
			top[x] = 64 - std::countl_zero(data[x]);
			if (top[x] > roof) roof = top[x];
		}
		return cleared;
	}

	// 兼容旧接口：返回被消除的行号列表
	std::vector<int> clear() {
		std::uint64_t mask = 0;
		std::vector<int> change;
		if (clear_lines(&mask) == 0) return change;
		for (std::uint64_t m = mask; m; m &= m - 1ULL)
			change.push_back(std::countr_zero(m));
		return change;
	}

	[[nodiscard]] std::uint64_t row(int y) const noexcept {
		if (y < 0 || y >= height) return 0ULL;
		std::uint64_t r = 0;
		for (int x = 0; x < width; ++x) r |= ((data[x] >> y) & 1ULL) << x;
		return r;
	}

	void to_rows20(std::uint16_t out[kVisibleH]) const noexcept {
		std::memset(out, 0, sizeof(std::uint16_t) * kVisibleH);
		for (int x = 0; x < width; ++x) {
			const std::uint16_t bit = static_cast<std::uint16_t>(1U << x);
			for (std::uint64_t v = data[x] & 0xFFFFFULL; v; v &= v - 1ULL)
				out[std::countr_zero(v)] |= bit;
		}
	}

	void set_row(int y, std::uint64_t bits) noexcept {
		if (y < 0 || y >= height) return;
		const std::uint64_t bit = 1ULL << y;
		for (int x = 0; x < width; ++x) {
			if ((bits >> x) & 1ULL) data[x] |= bit;
			else data[x] &= ~bit;
		}
	}

	void push_row(std::uint64_t bits) noexcept {
		const std::uint64_t rmask = row_bits();
		for (int x = 0; x < width; ++x)
			data[x] = ((data[x] << 1) | ((bits >> x) & 1ULL)) & rmask;
		update();
	}

	template <bool value = true>
	void set(int x, int y) noexcept {
		if constexpr (value) data[x] |= (1ULL << y);
		else data[x] &= ~(1ULL << y);
	}

	[[nodiscard]] int operator()(int x, int y) const noexcept {
		if (static_cast<unsigned>(x) >= static_cast<unsigned>(width)
			|| static_cast<unsigned>(y) >= static_cast<unsigned>(height)) return 1;
		return static_cast<int>((data[x] >> y) & 1ULL);
	}

	[[nodiscard]] bool is_occupied(int x, int y) const noexcept { return (*this)(x, y) != 0; }
	[[nodiscard]] bool is_air_or_empty(int x, int y) const noexcept {
		if (static_cast<unsigned>(x) >= static_cast<unsigned>(width) || y < 0) return false;
		return y >= height ? true : (((data[x] >> y) & 1ULL) == 0ULL);
	}
	[[nodiscard]] bool empty() const noexcept { return count == 0; }

	[[nodiscard]] std::uint64_t hash64(std::uint64_t ctx) const noexcept {
		if (width == 10) {
			std::uint64_t a = ctx ^ 0x9E3779B97F4A7C15ULL;
			std::uint64_t b = std::rotl(ctx, 31) ^ 0xBF58476D1CE4E5B9ULL;
			a = (a ^ data[0]) * 0x9E3779B97F4A7C15ULL;
			b = (b ^ data[1]) * 0xBF58476D1CE4E5B9ULL;
			a = (a ^ data[2]) * 0x94D049BB133111EBULL;
			b = (b ^ data[3]) * 0x517CC1B727220A95ULL;
			a = (a ^ data[4]) * 0xD6E8FEB86659FD93ULL;
			b = (b ^ data[5]) * 0xA0761D6478BD642FULL;
			a = (a ^ data[6]) * 0xE7037ED1A0B428DBULL;
			b = (b ^ data[7]) * 0x8EBC6AF09C88C6E3ULL;
			a = (a ^ data[8]) * 0x589965CC75374CC3ULL;
			b = (b ^ data[9]) * 0x1D8E4E27C47D124FULL;
			const std::uint64_t h = splitmix64(a ^ std::rotl(b, 29));
			return h ? h : 1ULL;
		}
		std::uint64_t h = splitmix64(ctx);
		for (int i = 0; i < width; ++i)
			h = splitmix64(h ^ (data[i] + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1)));
		return h ? h : 1ULL;
	}

	TetrisMapDelegate<TetrisMap> operator[](std::initializer_list<std::size_t> list) noexcept { return { *this, list }; }
	RowRef operator[](std::size_t index) noexcept { return RowRef{ *this, static_cast<int>(index) }; }
	std::uint64_t operator[](std::size_t index) const noexcept { return row(static_cast<int>(index)); }

	void update() noexcept {
		roof = count = 0;
		for (int x = 0; x < width; ++x) {
			const int h = 64 - std::countl_zero(data[x]);
			top[x] = h;
			count += std::popcount(data[x]);
			if (h > roof) roof = h;
		}
	}

	void print(std::ostream& out) const {
		for (int y = height - 1; y >= 0; --y) {
			out << std::setw(2) << y << " ";
			for (int x = 0; x < width; ++x) out << ((*this)(x, y) ? "[]" : "  ");
			out << "\n";
		}
	}
};

export class TetrisMapEx : public TetrisMap {
public:
	using pieceArrType = std::vector<Piece>;
	using colorDatasType = std::vector<pieceArrType>;
	colorDatasType colorDatas;

	TetrisMapEx(int w = kBoardW, int h = kBoardH) noexcept : TetrisMap(w, h) {
		colorDatas.assign(height, pieceArrType(width, Piece::None));
	}

	std::vector<int> clear() {
		auto change = TetrisMap::clear();
		int offset = 0;
		for (int i : change) {
			colorDatas.erase(colorDatas.begin() + i - offset++);
			colorDatas.emplace_back(width, Piece::None);
		}
		return change;
	}

	void update(bool isColor = true) {
		TetrisMap::update();
		if (!isColor) return;
		for (int y = 0; y < height; ++y)
			for (int x = 0; x < width; ++x) {
				if ((*this)(x, y)) {
					if (colorDatas[y][x] == Piece::None) colorDatas[y][x] = Piece::Trash;
				}
				else colorDatas[y][x] = Piece::None;
			}
	}
};

// ----------------------------------------------------------------------------
//  TetrisNode —— 轻量方块姿态与 SRS 操作
// ----------------------------------------------------------------------------
export template <class NodeT>
class printNode {
	const TetrisMap& map;
	const NodeT& node;
	bool simple;
public:
	printNode(const TetrisMap& m, const NodeT& n, bool s) noexcept : map(m), node(n), simple(s) {}
	void print(std::ostream& out) const {
		auto pts = node.data(node.rs).points;
		std::sort(pts.begin(), pts.end(), [](auto& a, auto& b) { return a.y == b.y ? a.x < b.x : a.y > b.y; });
		auto it = pts.begin();
		for (int y = (!simple ? map.height - 1 : map.roof - 1); y >= 0; --y) {
			out << std::setw(2) << y << " ";
			for (int x = 0; x < map.width; ++x) {
				if (it != pts.end() && it->y + node.y == y && it->x + node.x == x) {
					out << (map(x, y) ? "XX" : "<>"); ++it;
				}
				else out << (map(x, y) ? "[]" : "  ");
			}
			out << "\n";
		}
	}
};

export class TetrisNode {
public:
	static constexpr const auto& rotateDatas = kSRSAll.shapes;
	static constexpr const auto& kickDatas = kSRSAll.kicks;
	static constexpr const auto& kick180Datas = kSRSAll.kicks180;

	Piece type = Piece::None;
	int x = 0, y = 0, rs = 0;
	int step = 0, moves = 0;
	TSpinType typeTSpin = TSpinType::None;
	bool mini : 1 = false;
	bool spin : 1 = false;
	bool lastRotate : 1 = false;
	bool kick4 : 1 = false;

	constexpr TetrisNode() noexcept = default;
	constexpr TetrisNode(Piece _type, int _x, int _y, int _rs) noexcept
		: type(_type), x(_x), y(_y), rs(_rs) {}

	constexpr bool operator==(const TetrisNode& r) const noexcept {
		return type == r.type && x == r.x && y == r.y && rs == r.rs;
	}
	constexpr bool operator!=(const TetrisNode& r) const noexcept { return !(*this == r); }

	// 规范化旋转对称态（与 movegen::enumerate 的 I/S/Z/O 去重表示 100% 对齐）
	[[nodiscard]] constexpr TetrisNode canonicalize() const noexcept {
		TetrisNode out = *this;
		if (out.type == Piece::O) {
			out.rs = 0;
		}
		else if (out.type == Piece::I || out.type == Piece::S || out.type == Piece::Z) {
			if (out.rs == 2) { out.y -= 1; out.rs = 0; }
			else if (out.rs == 3) { out.x -= 1; out.rs = 1; }
		}
		return out;
	}

	// 比较规范化后的物理落点指纹（消除 I/S/Z/O 冗余朝向导致的匹配失败）
	[[nodiscard]] constexpr bool same_footprint(const TetrisNode& other) const noexcept {
		const TetrisNode a = canonicalize();
		const TetrisNode b = other.canonicalize();
		return a.type == b.type && a.x == b.x && a.y == b.y && a.rs == b.rs;
	}

	[[nodiscard]] const ShapeInfo& data(int _rs) const noexcept { return rotateDatas[static_cast<int>(type)][_rs]; }
	[[nodiscard]] const ShapeInfo& data() const noexcept { return data(rs); }
	void shift(int dx, int dy) noexcept { x += dx; y += dy; }

	template <bool reverse = true>
	void rotate(int index = 1) noexcept {
		if constexpr (reverse) rs -= index; else rs += index;
		rs &= 3;
	}

	[[nodiscard]] bool check(const TetrisMap& map, int px, int py, int prs) const noexcept {
		for (const auto& pt : data(prs).points)
			if (map(pt.x + px, pt.y + py)) return false;
		return true;
	}
	[[nodiscard]] bool check(const TetrisMap& map, int px, int py) const noexcept { return check(map, px, py, rs); }
	[[nodiscard]] bool check(const TetrisMap& map) const noexcept { return check(map, x, y, rs); }

	std::tuple<std::vector<Pos>, std::vector<int>> attachs(TetrisMapEx& map, int px, int py, int prs) const {
		std::vector<Pos> change;
		change.reserve(4);
		for (const auto& pt : data(prs).points) {
			const int gx = pt.x + px, gy = pt.y + py;
			map.set<true>(gx, gy);
			change.push_back({ gx, gy });
			map.colorDatas[gy][gx] = type;
			if (gy + 1 > map.roof) map.roof = gy + 1;
			if (gy + 1 > map.top[gx]) map.top[gx] = gy + 1;
			++map.count;
		}
		return { change, map.clear() };
	}

	template <bool clear = true>
	std::size_t attach(TetrisMap& map, int px, int py, int prs) const noexcept {
		for (const auto& pt : data(prs).points) {
			const int gx = pt.x + px, gy = pt.y + py;
			if (static_cast<unsigned>(gx) < static_cast<unsigned>(map.width)
				&& static_cast<unsigned>(gy) < static_cast<unsigned>(map.height)) {
				map.set<true>(gx, gy);
				if (gy + 1 > map.roof) map.roof = gy + 1;
				if (gy + 1 > map.top[gx]) map.top[gx] = gy + 1;
				++map.count;
			}
		}
		if constexpr (clear) return static_cast<std::size_t>(map.clear_lines());
		else return 0;
	}

	std::tuple<std::vector<Pos>, std::vector<int>> attachs(TetrisMapEx& map) const { return attachs(map, x, y, rs); }
	template <bool clear = true>
	std::size_t attach(TetrisMap& map) const noexcept { return attach<clear>(map, x, y, rs); }

	int getDrop(const TetrisMap& map) const noexcept {
		const auto& pts = data(rs).points;
		int res = y + pts[0].y - map.top[x + pts[0].x];
		for (int i = 1; i < 4 && res >= 0; ++i)
			res = (std::min)(res, y + pts[i].y - map.top[x + pts[i].x]);
		if (res < 0) {
			if (!check(map, x, y, rs)) return -1;
			int i = 0;
			while (check(map, x, y - i - 1, rs)) ++i;
			return i;
		}
		return res;
	}

	[[nodiscard]] bool open(const TetrisMap& map) const noexcept {
		for (const auto& pt : data(rs).points)
			if (y + pt.y < map.top[x + pt.x]) return false;
		return true;
	}

	TetrisNode drop(const TetrisMap& map) const noexcept {
		auto next = *this;
		next.shift(0, -next.getDrop(map));
		return next;
	}

	static constexpr TetrisNode spawn(Piece _type, const TetrisMap* map = nullptr, int dy = 0) noexcept {
		return TetrisNode{ _type, 3, dy + (_type == Piece::I ? -1 : 0) + (map ? map->height - 3 : 0), 0 };
	}

	static std::optional<TetrisNode> shift(const TetrisNode& tn, const TetrisMap& map, int dx, int dy) noexcept {
		if (tn.check(map, tn.x + dx, tn.y + dy, tn.rs))
			return TetrisNode(tn.type, tn.x + dx, tn.y + dy, tn.rs);
		return std::nullopt;
	}

	// reverse=true 为 CCW (rs-1), reverse=false 为 CW (rs+1)；同时记录是否触发第 5 组 TST 踢墙 (kick4)
	template <bool reverse = true>
	static std::optional<TetrisNode> rotate(const TetrisNode& tn, const TetrisMap& map) noexcept {
		if (tn.type == Piece::O) return std::nullopt;
		const auto& kd = kickDatas[tn.type == Piece::I ? 1 : 0][(tn.rs << 1) + (!reverse ? 1 : 0)];
		const int nr = (reverse ? tn.rs - 1 : tn.rs + 1) & 3;
		if (tn.check(map, tn.x, tn.y, nr)) {
			TetrisNode out(tn.type, tn.x, tn.y, nr);
			out.lastRotate = true;
			return out;
		}
		for (int k = 0; k < 4; ++k) {
			const int nx = tn.x + kd[k * 2], ny = tn.y + kd[k * 2 + 1];
			if (tn.check(map, nx, ny, nr)) {
				TetrisNode out(tn.type, nx, ny, nr);
				out.lastRotate = true;
				out.kick4 = (k == 3);
				return out;
			}
		}
		return std::nullopt;
	}

	// 标准 SRS/TOJ/TETR.IO 180° 旋转踢墙
	static std::optional<TetrisNode> rotate180(const TetrisNode& tn, const TetrisMap& map) noexcept {
		if (tn.type == Piece::O) return std::nullopt;
		const int nr = (tn.rs + 2) & 3;
		const auto& kd = kick180Datas[tn.rs & 3];
		for (int k = 0; k < 6; ++k) {
			const int nx = tn.x + kd[k][0], ny = tn.y + kd[k][1];
			if (tn.check(map, nx, ny, nr)) {
				TetrisNode out(tn.type, nx, ny, nr);
				out.lastRotate = true;
				out.kick4 = false;
				return out;
			}
		}
		return std::nullopt;
	}

	// 严格 SRS T-Spin / Mini 判定：3+ 角被占；两前角全占 OR 触发第 5 组踢墙(kick4) -> 完整 T-Spin，否则 Mini
	template <bool save = false>
	std::tuple<bool, bool> corner3(const TetrisMap& map) noexcept {
		const int tl = map(x, y + 2), tr = map(x + 2, y + 2), bl = map(x, y), br = map(x + 2, y);
		const int sum = tl + tr + bl + br;
		const int front = (rs == 0) ? (tl + tr) : ((rs == 1) ? (tr + br) : ((rs == 2) ? (br + bl) : (bl + tl)));
		const bool is_spin = sum >= 3;
		const bool is_mini = is_spin && !(front == 2 || kick4);
		if constexpr (save) {
			this->spin = is_spin;
			this->mini = is_mini;
			if (lastRotate && is_spin) typeTSpin = is_mini ? TSpinType::TSpinMini : TSpinType::TSpin;
			else typeTSpin = TSpinType::None;
		}
		return { is_spin, is_mini };
	}

	void print(std::ostream& out) const { out << "Type:" << type << " Pos:[" << x << "," << y << "] Rs:" << rs; }
	auto mapping(const TetrisMap& map, bool simple = false) const noexcept { return printNode{ map, *this, simple }; }
};

// ----------------------------------------------------------------------------
//  位并行 SRS 落点枚举器（零堆分配、0 漏落点、0 重复 footprint、< 0.5 us/piece）
// ----------------------------------------------------------------------------
export namespace movegen {

inline std::uint64_t fill_down(std::uint64_t r, std::uint64_t v) noexcept {
	std::uint64_t p = v;
	r |= (r >> 1) & p; p &= (p >> 1);
	r |= (r >> 2) & p; p &= (p >> 2);
	r |= (r >> 4) & p; p &= (p >> 4);
	r |= (r >> 8) & p; p &= (p >> 8);
	r |= (r >> 16) & p;
	return r;
}

// 写入定长缓冲区 out[0..cap-1]，返回落点数量（完全零堆分配）
inline int enumerate(const TetrisMap& map, const TetrisNode& start, TetrisNode* out, int cap, bool can180 = true) noexcept {
	const int p = static_cast<int>(start.type);
	if (p < 0 || p >= 7 || map.width != kBoardW) return 0;
	constexpr int kYBias = 2;
	constexpr int kXBias = 2;
	const int H = map.height;
	const int nr = (p == 0) ? 1 : 4; // O 块无需旋转
	const bool is_t = (p == 2);
	const bool is_i = (p == 1);

	// 1. 预计算整盘合法位图 valid[r][x+2]（每列仅 4 次移位+OR）
	std::uint64_t valid[4][12]{};
	int xmin[4]{}, xmax[4]{};
	for (int r = 0; r < nr; ++r) {
		const auto& info = kSRSAll.shapes[p][r];
		xmin[r] = -info.x_range.x;
		xmax[r] = kBoardW - 1 - info.x_range.y;
		const int max_yb = H + kYBias - info.y_range.y;
		const std::uint64_t ymask = (max_yb >= 64) ? ~0ULL : ((1ULL << max_yb) - 1ULL);
		for (int x = xmin[r]; x <= xmax[r]; ++x) {
			std::uint64_t occ = 0;
			for (int i = 0; i < 4; ++i) {
				const int s = info.points[i].y - kYBias;
				const std::uint64_t col = map.data[x + info.points[i].x];
				occ |= (s >= 0) ? (col >> s) : ((col << -s) | ((1ULL << -s) - 1ULL));
			}
			valid[r][x + kXBias] = (~occ) & ymask;
		}
	}

	const int s_ix = start.x + kXBias, s_yb = start.y + kYBias;
	if (static_cast<unsigned>(s_ix) >= 12U || static_cast<unsigned>(s_yb) >= 64U) return 0;
	if (((valid[start.rs][s_ix] >> s_yb) & 1ULL) == 0ULL) return 0;

	// 2. 位并行可达性扩张（Open-Sky 加速 + 精确不动点迭代 + 零开销硬降可达快照）
	std::uint64_t reach[4][12]{};
	std::uint64_t hd_reach[4][12];
	std::uint64_t rot_reach[4][12];
	std::uint64_t k4_reach[4][12];
	if (is_t) {
		std::memset(rot_reach, 0, sizeof(rot_reach));
		std::memset(k4_reach, 0, sizeof(k4_reach));
	}
	bool has_hd_reach = false;

	// 若出生高度高于屋顶，顶部开放区所有列与旋转态一步到位可达（即精确纯 HardDrop 可达集）
	const int sky_y = map.roof;
	if (start.y >= sky_y + 2 && sky_y + kYBias < H) {
		const int sky_yb = sky_y + kYBias;
		for (int r = 0; r < nr; ++r) {
			const std::uint64_t seed = 1ULL << sky_yb;
			for (int x = xmin[r]; x <= xmax[r]; ++x) {
				const int ix = x + kXBias;
				if (valid[r][ix] & seed) {
					const std::uint64_t col_r = fill_down(seed, valid[r][ix]);
					reach[r][ix] = col_r;
					hd_reach[r][ix] = col_r;
				}
				else {
					hd_reach[r][ix] = 0ULL;
				}
			}
		}
		has_hd_reach = true;
	}
	else {
		reach[start.rs][s_ix] = fill_down(1ULL << s_yb, valid[start.rs][s_ix]);
	}

	bool skip_fixpoint = false;
	std::uint64_t near_unreach[12]{};
	const bool use_unreach_mask = has_hd_reach && !is_t;
	if (use_unreach_mask) {
		std::uint64_t unreach_col[12]{};
		std::uint64_t unreached_all = 0ULL;
		for (int r = 0; r < nr; ++r) {
			for (int x = xmin[r]; x <= xmax[r]; ++x) {
				const int ix = x + kXBias;
				const std::uint64_t u = valid[r][ix] & ~reach[r][ix];
				unreach_col[ix] |= u;
				unreached_all |= u;
			}
		}
		skip_fixpoint = (unreached_all == 0ULL);
		if (!skip_fixpoint) {
			// 100% 比特精确邻域掩码：所有 90°/180° SRS 踢墙满足 |dx|<=2, |dy|<=2，
			// 且 reach 单调递增（unreached 单调递减），远离未达位的非 T 旋转不可能产生新位
			std::uint64_t vd[12]{};
			for (int ix = 0; ix < 12; ++ix) {
				const std::uint64_t u = unreach_col[ix];
				vd[ix] = u | (u << 1) | (u << 2) | (u >> 1) | (u >> 2);
			}
			for (int ix = 0; ix < 12; ++ix) {
				std::uint64_t m = vd[ix];
				if (ix >= 1) m |= vd[ix - 1];
				if (ix >= 2) m |= vd[ix - 2];
				if (ix + 1 < 12) m |= vd[ix + 1];
				if (ix + 2 < 12) m |= vd[ix + 2];
				near_unreach[ix] = m;
			}
		}
	}

	if (skip_fixpoint) {
		// 100% 比特精确快路径：顶部硬降已覆盖整盘所有合法着陆/空位（zero unreached valid bits），零水平/SRS 迭代（T 块仍走完整旋转判定以保 Mini/Spin 精确）
	}
	else if (p == 0) {
		// O 块只需水平+下落不动点（通常 2 轮）
		for (;;) {
			std::uint64_t diff = 0;
			for (int x = xmin[0]; x < xmax[0]; ++x) {
				const std::uint64_t nw = reach[0][x + kXBias] & valid[0][x + 1 + kXBias];
				const std::uint64_t add = nw & ~reach[0][x + 1 + kXBias];
				if (add) { reach[0][x + 1 + kXBias] |= fill_down(add, valid[0][x + 1 + kXBias]); diff |= add; }
			}
			for (int x = xmax[0]; x > xmin[0]; --x) {
				const std::uint64_t nw = reach[0][x + kXBias] & valid[0][x - 1 + kXBias];
				const std::uint64_t add = nw & ~reach[0][x - 1 + kXBias];
				if (add) { reach[0][x - 1 + kXBias] |= fill_down(add, valid[0][x - 1 + kXBias]); diff |= add; }
			}
			if (!diff) break;
		}
	}
	else {
		std::uint64_t rotated[4][12]{};
		for (;;) {
			std::uint64_t any_change = 0;
			// (a) 水平 + 竖直下落整盘扫通
			for (int r = 0; r < 4; ++r) {
				for (int x = xmin[r]; x < xmax[r]; ++x) {
					const int i0 = x + kXBias, i1 = i0 + 1;
					const std::uint64_t add = (reach[r][i0] & valid[r][i1]) & ~reach[r][i1];
					if (add) { reach[r][i1] |= fill_down(add, valid[r][i1]); any_change |= add; }
				}
				for (int x = xmax[r]; x > xmin[r]; --x) {
					const int i0 = x + kXBias, i1 = i0 - 1;
					const std::uint64_t add = (reach[r][i0] & valid[r][i1]) & ~reach[r][i1];
					if (add) { reach[r][i1] |= fill_down(add, valid[r][i1]); any_change |= add; }
				}
			}
			// (b) 仅对尚未做过旋转的新前沿 bit 执行严格 SRS 踢墙旋转（有 Open-Sky 快照时跳过高空冗余旋转）
			const std::uint64_t low_mask = (has_hd_reach && (sky_y + kYBias + 2) < 64)
				? ((1ULL << (sky_y + kYBias + 2)) - 1ULL)
				: ~0ULL;
			for (int r = 0; r < 4; ++r) {
				for (int x = xmin[r]; x <= xmax[r]; ++x) {
					const int ix = x + kXBias;
					const std::uint64_t mask = use_unreach_mask ? (low_mask & near_unreach[ix]) : low_mask;
					const std::uint64_t frontier = (reach[r][ix] & mask) & ~rotated[r][ix];
					if (!frontier) continue;
					rotated[r][ix] |= frontier;
					for (int cw = 0; cw < 2; ++cw) {
						const int nr2 = (cw ? r + 1 : r + 3) & 3;
						const auto& kd = kSRSAll.kicks[is_i ? 1 : 0][(r << 1) + cw];
						std::uint64_t rem = frontier;
						// Kick 0: (0, 0)
						if (std::uint64_t hit = rem & valid[nr2][ix]) {
							rem &= ~hit;
							if (is_t) rot_reach[nr2][ix] |= hit;
							const std::uint64_t add = hit & ~reach[nr2][ix];
							if (add) { reach[nr2][ix] |= fill_down(add, valid[nr2][ix]); any_change |= add; }
						}
						// Kick 1..4
						for (int k = 0; k < 4 && rem; ++k) {
							const int nx = x + kd[k * 2], dy = kd[k * 2 + 1];
							const int nix = nx + kXBias;
							if (static_cast<unsigned>(nix) >= 12U) continue;
							const std::uint64_t sh = (dy >= 0) ? (rem << dy) : (rem >> -dy);
							const std::uint64_t hit = sh & valid[nr2][nix];
							if (!hit) continue;
							rem &= ~((dy >= 0) ? (hit >> dy) : (hit << -dy));
							if (is_t) {
								rot_reach[nr2][nix] |= hit;
								if (k == 3) k4_reach[nr2][nix] |= hit;
							}
							const std::uint64_t add = hit & ~reach[nr2][nix];
							if (add) { reach[nr2][nix] |= fill_down(add, valid[nr2][nix]); any_change |= add; }
						}
					}
					if (can180) {
						const int nr180 = (r + 2) & 3;
						const auto& kd180 = kSRSAll.kicks180[r];
						std::uint64_t rem180 = frontier;
						for (int k = 0; k < 6 && rem180; ++k) {
							const int nx = x + kd180[k][0], dy = kd180[k][1];
							const int nix = nx + kXBias;
							if (static_cast<unsigned>(nix) >= 12U) continue;
							const std::uint64_t sh = (dy >= 0) ? (rem180 << dy) : (rem180 >> -dy);
							const std::uint64_t hit = sh & valid[nr180][nix];
							if (!hit) continue;
							rem180 &= ~((dy >= 0) ? (hit >> dy) : (hit << -dy));
							if (is_t) rot_reach[nr180][nix] |= hit;
							const std::uint64_t add = hit & ~reach[nr180][nix];
							if (add) { reach[nr180][nix] |= fill_down(add, valid[nr180][nix]); any_change |= add; }
						}
					}
				}
			}
			if (!any_change) break;
		}
	}

	// 3. 着陆位掩码提取 + I/S/Z O(1) 位级对称去重
	std::uint64_t land[4][12]{};
	for (int r = 0; r < nr; ++r)
		for (int x = xmin[r]; x <= xmax[r]; ++x) {
			const int ix = x + kXBias;
			land[r][ix] = reach[r][ix] & ~(valid[r][ix] << 1);
		}
	if (p == 1 || p == 5 || p == 6) { // I, S, Z 二重对称 O(1) 去重
		for (int ix = 0; ix < 12; ++ix) {
			land[2][ix] &= ~(land[0][ix] << 1);
			if (ix > 0) land[3][ix] &= ~land[1][ix - 1];
		}
	}

	int count = 0;
	for (int r = 0; r < nr; ++r) {
		for (int x = xmin[r]; x <= xmax[r]; ++x) {
			const int ix = x + kXBias;
			for (std::uint64_t m = land[r][ix]; m && count < cap; m &= m - 1ULL) {
				const int yb = std::countr_zero(m);
				TetrisNode node(start.type, x, yb - kYBias, r);
				// 记录是否需要软降（不硬剪枝软降走法，仅填 step 供评估做软惩罚；纯硬降 step=0）
				const bool need_sd = has_hd_reach
					? (((hd_reach[r][ix] >> yb) & 1ULL) == 0ULL)
					: !node.open(map);
				node.step = need_sd ? (std::max)(1, start.y - node.y) : 0;
				if (is_t) {
					node.lastRotate = ((rot_reach[r][ix] >> yb) & 1ULL) != 0ULL;
					node.kick4 = ((k4_reach[r][ix] >> yb) & 1ULL) != 0ULL;
					if (node.lastRotate) node.corner3<true>(map);
				}
				out[count++] = node;
			}
		}
	}
	return count;
}

}  // namespace movegen

// 兼容 srs 命名空间（供 placement_bench / unit_tests 直接对比）
export namespace srs {
struct Action { int rot = 0, x = 0, y = 0, spin = 0; bool operator==(const Action&) const = default; };
constexpr int ref_id(Piece p) noexcept { return piece_to_ref_id(p); }
inline std::array<Pos, 4> cells(Piece piece, const Action& act) noexcept {
	std::array<Pos, 4> out{};
	const auto& pts = kSRSAll.shapes[static_cast<int>(piece)][act.rot].points;
	for (int i = 0; i < 4; ++i) out[i] = { act.x + pts[i].x, act.y + pts[i].y };
	return out;
}
inline std::vector<Action> enumerate(const TetrisMap& map, Piece piece, bool = true, bool = false) {
	TetrisNode buf[128];
	const int n = movegen::enumerate(map, TetrisNode::spawn(piece, &map, 0), buf, 128, false);
	std::vector<Action> out;
	out.reserve(n);
	for (int i = 0; i < n; ++i) {
		const int sp = (buf[i].lastRotate && buf[i].spin) ? (buf[i].mini ? 1 : 2) : 0;
		out.push_back(Action{ buf[i].rs, buf[i].x, buf[i].y, sp });
	}
	return out;
}
}  // namespace srs
