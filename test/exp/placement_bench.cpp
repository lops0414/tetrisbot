// ============================================================================
//  placement_bench —— 落点枚举对比（诊断用，不是单元测试）
//
//  对比两套“给定盘面 + 方块 -> 全部落点”的实现：
//    * Search::search（本项目原有 BFS/踢墙枚举，按 TetrisNode 状态去重）
//    * srs::enumerate（移植自 ref/pw-hbts-mcts.hpp 的 SRS BFS，按 footprint 去重）
//
//  输出：
//    1) 速度：同样盘面 / 方块下每万次调用的耗时；
//    2) 落点集合：按真实占用格（canonical footprint）比较，统计只在一边出现的
//       落点、T-Spin 标记差异、以及 Search 的重复 footprint 数量。
//
//  用法：placement_bench [reps] [maps]
// ============================================================================
import std;

import Tetris;
import utils.console;
import utils.aver;
import utils.fatal_trap;

namespace {

std::uint64_t pack_footprint(std::array<int, 4> cells) {
	std::sort(cells.begin(), cells.end());
	const auto field = [](int v) { return static_cast<std::uint64_t>(std::clamp(v, 0, 1023)) & 0x3FFULL; };
	return field(cells[0]) | (field(cells[1]) << 10) | (field(cells[2]) << 20) | (field(cells[3]) << 30);
}

std::uint64_t footprint_of_node(const TetrisNode& node);

std::set<std::uint64_t> naive_reachable(const TetrisMap& map, Piece piece) {
	struct St {
		int x, y, rs;
		bool last_rot;
	};
	std::set<std::tuple<int, int, int, bool>> visited;
	std::deque<St> queue;
	std::set<std::uint64_t> landings;
	TetrisNode start = TetrisNode::spawn(piece, &map, 0);
	queue.push_back(St{ start.x, start.y, start.rs, false });
	visited.insert({ start.x, start.y, start.rs, false });
	while (!queue.empty()) {
		const St st = queue.front();
		queue.pop_front();
		TetrisNode node(piece, st.x, st.y, st.rs);
		node.lastRotate = st.last_rot;
		auto push = [&](const TetrisNode& n, bool lr) {
			if (visited.insert({ n.x, n.y, n.rs, lr }).second) {
				queue.push_back(St{ n.x, n.y, n.rs, lr });
			}
		};
		if (auto down = TetrisNode::shift(node, map, 0, -1)) {
			push(*down, false);
		}
		else {
			landings.insert(footprint_of_node(node));
		}
		if (auto left = TetrisNode::shift(node, map, -1, 0)) push(*left, false);
		if (auto right = TetrisNode::shift(node, map, 1, 0)) push(*right, false);
		if (auto cw = TetrisNode::rotate<false>(node, map)) push(*cw, true);
		if (auto ccw = TetrisNode::rotate<true>(node, map)) push(*ccw, true);
	}
	return landings;
}

bool compact_fits(const TetrisMap& map, Piece piece, int x, int y, int rs) {
	const auto& pts = TetrisNode::rotateDatas[static_cast<int>(piece)][rs].points;
	for (const auto& p : pts) {
		const int px = x + p.x, py = y + p.y;
		if (px < 0 || px >= map.width || py < 0 || py >= map.height) return false;
		if (((map.data[px] >> py) & 1ULL) != 0) return false;
	}
	return true;
}

struct CompactResult {
	std::vector<std::uint64_t> footprints;
	std::size_t states = 0;
};

// 完整枚举原型：紧凑状态、原地移动、无 TetrisNode 拷贝/optional。
CompactResult compact_reachable(const TetrisMap& map, Piece piece) {
	struct St {
		std::int16_t x, y;
		std::uint8_t rs, lr;
	};
	constexpr int kYOff = 3;
	const int H = map.height;
	const int vis_h = H + kYOff;
	std::vector<std::uint8_t> vis(static_cast<std::size_t>(4 * 12 * vis_h), 0);
	auto slot = [&](int rs, int x, int y) -> std::uint8_t& {
		return vis[(static_cast<std::size_t>(rs) * 12 + (x + 2)) * vis_h + (y + kYOff)];
	};
	std::array<St, 8192> queue;
	std::size_t head = 0, tail = 0;
	CompactResult result;

	auto push = [&](int rs, int x, int y, bool lr) {
		// 开放区支配：完全高于屋顶的状态，其水平/旋转都自由，统一归并到 y=roof。
		if (y > map.roof) y = map.roof;
		if (x < -2 || x >= map.width || y < -kYOff || y >= H) return;
		lr = (piece == Piece::T) && lr;   // 只有 T 的最后一步旋转会影响 T-Spin
		const std::uint8_t bit = lr ? 2U : 1U;
		auto& v = slot(rs, x, y);
		if ((v & bit) != 0U || !compact_fits(map, piece, x, y, rs)) return;
		v |= bit;
		if (tail < queue.size()) queue[tail++] = St{ static_cast<std::int16_t>(x), static_cast<std::int16_t>(y),
			static_cast<std::uint8_t>(rs), static_cast<std::uint8_t>(lr ? 1 : 0) };
	};

	const auto start = TetrisNode::spawn(piece, &map, 0);
	push(0, start.x, start.y, false);
	const int pidx = static_cast<int>(piece);
	const bool is_i = piece == Piece::I;
	while (head < tail) {
		const St st = queue[head++];
		++result.states;
		if (compact_fits(map, piece, st.x, st.y - 1, st.rs)) {
			push(st.rs, st.x, st.y - 1, false);
		}
		else {			std::array<int, 4> cells{};
			const auto& pts = TetrisNode::rotateDatas[pidx][st.rs].points;
			for (int i = 0; i < 4; ++i) cells[i] = (st.y + pts[i].y) * 10 + (st.x + pts[i].x);
			result.footprints.push_back(pack_footprint(cells));
		}
		if (compact_fits(map, piece, st.x - 1, st.y, st.rs)) push(st.rs, st.x - 1, st.y, false);
		if (compact_fits(map, piece, st.x + 1, st.y, st.rs)) push(st.rs, st.x + 1, st.y, false);
		if (piece != Piece::O) {
			for (int dir : { 1, -1 }) {
				const int nr = (st.rs + dir) & 3;
				const int krow = (dir == 1) ? st.rs : nr;
				const auto& kicks = TetrisNode::kickDatas[is_i ? 1 : 0][(st.rs << 1) + (dir == 1 ? 1 : 0)];
				if (compact_fits(map, piece, st.x, st.y, nr)) {
					push(nr, st.x, st.y, true);
					continue;
				}
				for (int k = 0; k < 4; ++k) {
					// 踢墙表已按方向存好（0->L 与 0->R 是不同数组），不需要再取负。
					const int nx = st.x + kicks[k * 2];
					const int ny = st.y + kicks[k * 2 + 1];
					if (compact_fits(map, piece, nx, ny, nr)) {
						push(nr, nx, ny, true);
						break;
					}
				}
			}
		}
	}
	std::sort(result.footprints.begin(), result.footprints.end());
	result.footprints.erase(std::unique(result.footprints.begin(), result.footprints.end()), result.footprints.end());
	return result;
}

std::uint64_t footprint_of_node(const TetrisNode& node) {
	const auto& points = node.data(node.rs).points;
	std::array<int, 4> cells{};
	for (int i = 0; i < 4; ++i) {
		cells[i] = (node.y + points[i].y) * 10 + (node.x + points[i].x);
	}
	return pack_footprint(cells);
}

int spin_of_node(const TetrisNode& node) {
	return (node.lastRotate && node.spin) ? (node.mini ? 1 : 2) : 0;
}

struct MapSample {
	std::string name;
	TetrisMap map;
};

MapSample make_empty() {
	return { "empty", TetrisMap(10, 40) };
}

MapSample make_flat(int h) {
	TetrisMap map(10, 40);
	for (int y = 0; y < h; ++y) {
		map.set_row(y, 0x3FF);
	}
	map.update();
	return { std::format("flat{}", h), std::move(map) };
}

MapSample make_random(std::mt19937& rng, int heights_min, int heights_max, int holes) {
	TetrisMap map(10, 40);
	for (int x = 0; x < 10; ++x) {
		const int h = heights_min + static_cast<int>(rng() % static_cast<unsigned>(heights_max - heights_min + 1));
		for (int y = 0; y < h; ++y) {
			if (static_cast<int>(rng() % 100) < holes * 100 / (h * 10 + 1)) {
				continue;
			}
			map.set(x, y);
		}
	}
	map.update();
	return { std::format("rnd(h{}..{},p{})", heights_min, heights_max, holes), std::move(map) };
}

struct Totals {
	std::size_t calls = 0;
	std::size_t our_calls = 0, bfs_calls = 0;
	std::size_t our_placements = 0, bfs_placements = 0;
	std::size_t only_our = 0, only_bfs = 0, spin_diff = 0;
	std::size_t our_dup = 0;
	double our_us = 0.0, bfs_us = 0.0;
	std::array<std::size_t, 7> our_by_piece{}, bfs_by_piece{};
};

void compare_one(const TetrisMap& map, Piece piece, std::size_t reps, Totals& total,
	std::size_t& examples, bool seed_above, bool spawn_seed) {
	const auto first = TetrisNode::spawn(piece, &map, 0);

	std::vector<TetrisNode> ours;
	std::vector<srs::Action> bfs;

	const auto t0 = std::chrono::steady_clock::now();
	for (std::size_t i = 0; i < reps; ++i) {
		auto result = Search::search(first, map);
		if (i + 1 == reps) {
			ours.assign(result.begin(), result.end());
		}
	}
	const auto t1 = std::chrono::steady_clock::now();
	for (std::size_t i = 0; i < reps; ++i) {
		auto result = srs::enumerate(map, piece, seed_above, spawn_seed);
		if (i + 1 == reps) {
			bfs = std::move(result);
		}
	}
	const auto t2 = std::chrono::steady_clock::now();

	total.our_us += std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
	total.bfs_us += std::chrono::duration<double, std::micro>(t2 - t1).count() / static_cast<double>(reps);
	total.calls += 1;
	total.our_calls += ours.size();
	total.bfs_calls += bfs.size();

	const int pidx = static_cast<int>(piece);
	total.our_by_piece[pidx] += ours.size();
	total.bfs_by_piece[pidx] += bfs.size();

	struct Entry {
		int spin = 0;
		TetrisNode node{};
	};
	std::unordered_map<std::uint64_t, Entry> our_set;
	for (const auto& node : ours) {
		const auto fp = footprint_of_node(node);
		const int spin = spin_of_node(node);
		auto [it, inserted] = our_set.try_emplace(fp, Entry{ spin, node });
		if (!inserted) {
			total.our_dup += 1;
			if (spin > it->second.spin) {
				it->second.spin = spin;
				it->second.node = node;
			}
		}
	}
		struct BfsEntry {
		int spin = 0;
		srs::Action action{};
	};
	std::unordered_map<std::uint64_t, BfsEntry> bfs_set;
	for (const auto& action : bfs) {
		const auto cells = srs::cells(piece, action);
		std::array<int, 4> list{};
		for (int i = 0; i < 4; ++i) {
			list[i] = cells[i].y * 10 + cells[i].x;
		}
		const auto fp = pack_footprint(list);
		auto [it, inserted] = bfs_set.try_emplace(fp, BfsEntry{ action.spin, action });
		if (!inserted && action.spin > it->second.spin) {
			it->second.spin = action.spin;
			it->second.action = action;
		}
	}

	total.our_placements += our_set.size();
	total.bfs_placements += bfs_set.size();
	auto decode_fp = [](std::uint64_t fp) {
		std::string text;
		for (int i = 0; i < 4; ++i) {
			const int v = static_cast<int>((fp >> (10 * i)) & 0x3FFULL);
			text += std::format("({},{})", v % 10, v / 10);
		}
		return text;
	};
	for (const auto& [fp, entry] : our_set) {
		auto it = bfs_set.find(fp);
		if (it == bfs_set.end()) {
			++total.only_our;
			const auto footprint_desc = decode_fp(fp);
			if (examples < 8) {
				++examples;
				utils::console("[only Search] {} roof={} land=({},{},rs{}) cells={} spin={}\n", to_string(piece), map.roof, entry.node.x, entry.node.y, entry.node.rs, footprint_desc, entry.spin).wait();
			}
			continue;
		}
		if (it->second.spin != entry.spin) {
			++total.spin_diff;
			const auto footprint_desc = decode_fp(fp);
			if (examples < 8) {
				++examples;
				utils::console("[spin diff] {} roof={} cells={} search_spin={} srs_spin={}\n", to_string(piece), map.roof, footprint_desc, entry.spin, it->second.spin).wait();
			}
		}
	}
	for (const auto& [fp, bfse] : bfs_set) {
		if (!our_set.contains(fp)) {
			++total.only_bfs;
			const auto footprint_desc = decode_fp(fp);
			if (examples < 8) {
				++examples;
				utils::console("[only SRS]    {} roof={} act=(r{},x{},y{}) cells={} spin={}\n", to_string(piece), map.roof, bfse.action.rot, bfse.action.x, bfse.action.y, footprint_desc, bfse.spin).wait();
			}
		}
	}
}

}  // namespace

// ---------------------------------------------------------------------------
//  碰撞检测微基准：TetrisNode::check vs 列位板直接位测试
// ---------------------------------------------------------------------------
void bench_check() {
	TetrisMap map(10, 40);
	std::mt19937 rng(7);
	for (int y = 0; y < 12; ++y) {
		for (int x = 0; x < 10; ++x) {
			if (rng() % 100 < 35) map.set(x, y);
		}
	}
	map.update();

	std::vector<TetrisNode> nodes;
	nodes.reserve(1024);
	for (int rs = 0; rs < 4; ++rs) {
		for (int y = 0; y < 32; ++y) {
			for (int x = 0; x < 8; ++x) {
				nodes.emplace_back(Piece::T, x, y, rs);
			}
		}
	}

	std::uint64_t sink = 0;
	constexpr int N = 2000000;
	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < N; ++i) {
		sink += nodes[static_cast<std::size_t>(i) % nodes.size()].check(map) ? 1 : 0;
	}
	const auto t1 = std::chrono::steady_clock::now();

	auto check_direct = [](const TetrisMap& m, const TetrisNode& n) {
		for (const auto& p : n.data().points) {
			const int x = n.x + p.x, y = n.y + p.y;
			if (x < 0 || x >= m.width || y < 0 || y >= m.height) return false;
			if ((m.data[x] >> y) & 1ULL) return false;
		}
		return true;
	};
	const auto t2 = std::chrono::steady_clock::now();
	for (int i = 0; i < N; ++i) {
		sink += check_direct(map, nodes[static_cast<std::size_t>(i) % nodes.size()]) ? 1 : 0;
	}
	const auto t3 = std::chrono::steady_clock::now();

	auto ns = [](auto a, auto b, int n) {
		return std::chrono::duration<double, std::nano>(b - a).count() / n;
	};
	utils::console("[check] TetrisNode::check {:.2f} ns/call | direct column bits {:.2f} ns/call | sink={}\n",
		ns(t0, t1, N), ns(t2, t3, N), sink).wait();
}

struct RefState {
	int rot = 0, x = 0, y = 0;
};

std::array<std::pair<int, int>, 4> normalized(std::array<Pos, 4> cells) {
	std::array<std::pair<int, int>, 4> p{};
	int mx = cells[0].x, my = cells[0].y;
	for (int i = 1; i < 4; ++i) {
		mx = (std::min)(mx, cells[i].x);
		my = (std::min)(my, cells[i].y);
	}
	for (int i = 0; i < 4; ++i) p[i] = { cells[i].x - mx, cells[i].y - my };
	std::sort(p.begin(), p.end());
	return p;
}

bool to_ref(const TetrisNode& node, RefState& out) {
	std::array<Pos, 4> ours{};
	const auto& pts = node.data(node.rs).points;
	for (int i = 0; i < 4; ++i) ours[i] = Pos{ node.x + pts[i].x, node.y + pts[i].y };
	const auto ours_n = normalized(ours);
	auto try_rot = [&](int r) -> bool {
		const auto ref_cells = srs::cells(node.type, srs::Action{ r, 0, 0, 0 });
		if (normalized(ref_cells) != ours_n) return false;
		int our_min_x = ours[0].x, our_min_y = ours[0].y;
		int ref_min_x = ref_cells[0].x, ref_min_y = ref_cells[0].y;
		for (int i = 1; i < 4; ++i) {
			our_min_x = (std::min)(our_min_x, ours[i].x);
			our_min_y = (std::min)(our_min_y, ours[i].y);
			ref_min_x = (std::min)(ref_min_x, ref_cells[i].x);
			ref_min_y = (std::min)(ref_min_y, ref_cells[i].y);
		}
		out = RefState{ r, our_min_x - ref_min_x, our_min_y - ref_min_y };
		return true;
	};
	// 优先同索引（两者都是 CW 递增），避免 I/S 这类对称旋转被映射到错误的 rot。
	if (try_rot(node.rs)) return true;
	for (int r = 0; r < 4; ++r) {
		if (r != node.rs && try_rot(r)) return true;
	}
	return false;
}

std::optional<srs::Action> ref_rotate(const TetrisMap& map, Piece piece, int rot, int x, int y, int dir) {
	const int p = srs::ref_id(piece);
	const int nr = (rot + dir) & 3;
	if (srs::fits(map, p, nr, x, y)) return srs::Action{ nr, x, y, 0 };
	const auto& kicks = (p == 0) ? srs::kShapes.i_cw : srs::kShapes.jlstz_cw;
	const int krow = (dir == 1) ? rot : nr;
	const int sgn = (dir == 1) ? 1 : -1;
	for (int k = 0; k < 5; ++k) {
		const int nx = x + sgn * kicks[krow][k].dx;
		const int ny = y + sgn * kicks[krow][k].dy;
		if (srs::fits(map, p, nr, nx, ny)) return srs::Action{ nr, nx, ny, 0 };
	}
	return std::nullopt;
}

std::array<std::pair<int, int>, 4> sorted_cells(std::array<Pos, 4> cells) {
	std::array<std::pair<int, int>, 4> p{};
	for (int i = 0; i < 4; ++i) p[i] = { cells[i].x, cells[i].y };
	std::sort(p.begin(), p.end());
	return p;
}

void compare_kick_tables() {
	int checked = 0, mismatched = 0;
	for (int kind = 0; kind < 2; ++kind) {
		const auto& ref = (kind == 1) ? srs::kShapes.i_cw : srs::kShapes.jlstz_cw;
		for (int r = 0; r < 4; ++r) {
			// CW：ours index=(r<<1)+1，参考 row=r，正向。
			{
				const auto& ours = TetrisNode::kickDatas[kind][(r << 1) + 1];
				for (int k = 1; k < 5; ++k) {
					++checked;
					if (ours[(k - 1) * 2] != ref[r][k].dx || ours[(k - 1) * 2 + 1] != ref[r][k].dy) {
						++mismatched;
					}
				}
			}
			// CCW：ours index=(r<<1)，参考 row=nr、取负。
			{
				const int nr = (r + 3) & 3;
				const auto& ours = TetrisNode::kickDatas[kind][(r << 1)];
				for (int k = 1; k < 5; ++k) {
					++checked;
					if (ours[(k - 1) * 2] != -ref[nr][k].dx || ours[(k - 1) * 2 + 1] != -ref[nr][k].dy) {
						++mismatched;
					}
				}
			}
		}
	}
	utils::console("[kicks] checked={} mismatched={}\n", checked, mismatched).wait();
}

void compare_rotation_mapping() {
	TetrisMap map(10, 40);
	int checked = 0, mismatched = 0;
	for (int pi = 0; pi < 7; ++pi) {
		const Piece piece = static_cast<Piece>(pi);
		if (piece == Piece::O) continue;
		for (int rs = 0; rs < 4; ++rs) {
			TetrisNode node(piece, 3, 8, rs);
			for (int dir : { 1, -1 }) {
				std::optional<TetrisNode> ours;
				if (dir == 1) ours = TetrisNode::rotate<false>(node, map);
				else ours = TetrisNode::rotate<true>(node, map);
				RefState ref{};
				if (!to_ref(node, ref)) continue;
				const auto ref_rot = ref_rotate(map, piece, ref.rot, ref.x, ref.y, dir);
				++checked;
				if (ours.has_value() != ref_rot.has_value()) {
					++mismatched;
					continue;
				}
				if (!ours) continue;
				std::array<Pos, 4> our_cells{};
				const auto& pts = ours->data(ours->rs).points;
				for (int i = 0; i < 4; ++i) our_cells[i] = Pos{ ours->x + pts[i].x, ours->y + pts[i].y };
				const auto ref_cells = srs::cells(piece, *ref_rot);
				if (sorted_cells(our_cells) != sorted_cells(ref_cells)) {
					++mismatched;
					if (mismatched <= 16) {
						auto fmt = [](const std::array<std::pair<int, int>, 4>& c) {
							std::string t;
							for (auto [x, y] : c) t += std::format("({},{})", x, y);
							return t;
						};
						utils::console("[rot-mismatch] {} rs{} dir{} ours={} ref={}\n",
							to_string(piece), rs, dir, fmt(sorted_cells(our_cells)), fmt(sorted_cells(ref_cells))).wait();
					}
				}
			}
		}
	}
	utils::console("[rot-map] checked={} mismatched={}\n", checked, mismatched).wait();
}

int main(int argc, char** argv) {
	utils::fatal::Install();
	bench_check();
	compare_kick_tables();
	compare_rotation_mapping();
	utils::log().prefix = "[place] ";
	utils::log().cout_color = "";

	std::size_t reps = 50;
	std::size_t map_count = 32;
	bool seed_above = true;
	bool spawn_seed = false;
	if (argc >= 2) {
		reps = static_cast<std::size_t>(std::max(1, std::stoi(argv[1])));
	}
	if (argc >= 3) {
		map_count = static_cast<std::size_t>(std::max(1, std::stoi(argv[2])));
	}
	if (argc >= 4) {
		const std::string_view mode(argv[3]);
		if (mode == "strict") {
			seed_above = false;
		}
		else if (mode == "spawn") {
			spawn_seed = true;
		}
	}

	std::vector<MapSample> samples;
	samples.push_back(make_empty());
	samples.push_back(make_flat(4));
	samples.push_back(make_flat(10));
	std::mt19937 rng(20261222u);
	for (std::size_t i = 0; i < map_count; ++i) {
		samples.push_back(make_random(rng, 0, 12, 3));
	}
	for (std::size_t i = 0; i < map_count / 2; ++i) {
		samples.push_back(make_random(rng, 8, 18, 8));
	}

	// 真实游戏盘面：用 TetrisGame 连续硬降若干块，每 10 块快照一次。
	struct GameProbe : TetrisGame {
		using TetrisGame::gd;
		using TetrisGame::map;
	};
	for (unsigned seed = 1; seed <= 6; ++seed) {
		GameProbe game;
		game.restart(seed);
		for (int piece = 0; piece < 80 && !game.gd.deaded; ++piece) {
			game.opers(Oper::HardDrop);
			if (piece % 10 == 9) {
				samples.push_back(MapSample{ std::format("game(seed{},p{})", seed, piece), game.map });
			}
		}
	}

	{
		const auto& empty = samples.front().map;
		for (int p = 0; p < 7; ++p) {
			const Piece piece = static_cast<Piece>(p);
			auto ours = Search::search(TetrisNode::spawn(piece, &empty, 0), empty);
			auto bfs = srs::enumerate(empty, piece);
			utils::console("[empty] {} search={} srs={}\n", to_string(piece), ours.size(), bfs.size()).wait();
		}
	}

	{
		std::size_t only_naive = 0, only_compact = 0;
		std::size_t states = 0;
		double compact_us = 0.0;
		std::size_t calls = 0;
		for (const auto& sample : samples) {
			for (int p = 0; p < 7; ++p) {
				const Piece piece = static_cast<Piece>(p);
				const auto t0 = std::chrono::steady_clock::now();
				auto compact = compact_reachable(sample.map, piece);
				const auto t1 = std::chrono::steady_clock::now();
				compact_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
				states += compact.states;
				++calls;
				const auto naive = naive_reachable(sample.map, piece);
				std::set<std::uint64_t> compact_set(compact.footprints.begin(), compact.footprints.end());
				for (auto fp : naive) if (!compact_set.contains(fp)) ++only_naive;
				for (auto fp : compact_set) if (!naive.contains(fp)) ++only_compact;
			}
		}
		utils::console("[compact] only_naive={} only_compact={} avg={:.2f}us states/call={:.1f}\n",
			only_naive, only_compact, compact_us / static_cast<double>(calls),
			static_cast<double>(states) / static_cast<double>(calls)).wait();
	}

	{
		std::size_t only_naive = 0, only_complete = 0;
		double complete_us = 0.0;
		std::size_t calls = 0;
		for (const auto& sample : samples) {
			for (int p = 0; p < 7; ++p) {
				const Piece piece = static_cast<Piece>(p);
				const auto t0 = std::chrono::steady_clock::now();
				auto complete = Search::search_complete(TetrisNode::spawn(piece, &sample.map, 0), sample.map);
				const auto t1 = std::chrono::steady_clock::now();
				complete_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
				++calls;
				std::set<std::uint64_t> complete_set;
				for (const auto& n : complete) complete_set.insert(footprint_of_node(n));
				const auto naive = naive_reachable(sample.map, piece);
				for (auto fp : naive) if (!complete_set.contains(fp)) ++only_naive;
				for (auto fp : complete_set) if (!naive.contains(fp)) ++only_complete;
			}
		}
		utils::console("[complete] only_naive={} only_complete={} avg={:.2f}us\n",
			only_naive, only_complete, complete_us / static_cast<double>(calls)).wait();
	}

	// 第三种实现：直接用 TetrisNode 的 shift/rotate 做朴素 BFS，验证 Search 的完整性。
	{
		std::size_t only_search = 0, only_naive = 0;
		std::array<std::size_t, 7> miss_by_piece{};
		for (const auto& sample : samples) {
			for (int p = 0; p < 7; ++p) {
				const Piece piece = static_cast<Piece>(p);
				std::set<std::uint64_t> search_set, naive_set;
				for (const auto& node : Search::search(TetrisNode::spawn(piece, &sample.map, 0), sample.map)) {
					search_set.insert(footprint_of_node(node));
				}
				naive_set = naive_reachable(sample.map, piece);
				for (auto fp : search_set) if (!naive_set.contains(fp)) ++only_search;
				for (auto fp : naive_set) if (!search_set.contains(fp)) { ++only_naive; ++miss_by_piece[p]; }
			}
		}
		utils::console("[search-vs-naive] only_search={} only_naive={}\n", only_search, only_naive).wait();
		utils::console("[search-vs-naive] O={} I={} T={} L={} J={} S={} Z={}\n",
			miss_by_piece[0], miss_by_piece[1], miss_by_piece[2], miss_by_piece[3],
			miss_by_piece[4], miss_by_piece[5], miss_by_piece[6]).wait();
	}

	Totals total;
	std::size_t examples = 0;
	for (const auto& sample : samples) {
		for (int p = 0; p < 7; ++p) {
			compare_one(sample.map, static_cast<Piece>(p), reps, total, examples, seed_above, spawn_seed);
		}
	}

	const double speedup = total.bfs_us > 0.0 ? total.our_us / total.bfs_us : 0.0;
	utils::console("\n=== Placement enumeration benchmark ===\n");
	utils::console("maps={} reps={} piece_calls={} seed_above={} | Search total {:.3f} ms, SRS total {:.3f} ms\n",
		samples.size(), reps, total.calls, seed_above ? 1 : 0, total.our_us / 1000.0, total.bfs_us / 1000.0);
	utils::console("avg per (map,piece): Search {:.3f} us, SRS {:.3f} us | SRS is {:.2f}x slower\n",
		total.our_us / static_cast<double>(total.calls),
		total.bfs_us / static_cast<double>(total.calls),
		(total.bfs_us > 0.0 ? total.bfs_us / total.our_us : 0.0));
	utils::console("placements: Search raw={} (dedup={}) SRS={} | only_Search={} only_SRS={} spin_diff={} Search_dup_footprints={}\n",
		total.our_calls, total.our_placements, total.bfs_placements,
		total.only_our, total.only_bfs, total.spin_diff, total.our_dup);
		for (int p = 0; p < 7; ++p) {
		const Piece piece = static_cast<Piece>(p);
		utils::console("  {}: Search={} SRS={}\n", to_string(piece),
			total.our_by_piece[p], total.bfs_by_piece[p]).wait();
	}
return 0;
}
