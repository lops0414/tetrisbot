// ============================================================================
//  placement_bench —— 位并行落点枚举速度与完整性验证（对标朴素全状态 BFS）
// ============================================================================
import std;
import Tetris;
import utils.console;
import utils.aver;
import utils.fatal_trap;

namespace {

std::uint64_t pack_fp(const TetrisNode& n) {
	std::array<int, 4> c{};
	const auto& pts = n.data(n.rs).points;
	for (int i = 0; i < 4; ++i) c[i] = (n.y + pts[i].y) * 10 + (n.x + pts[i].x);
	std::sort(c.begin(), c.end());
	auto f = [](int v) { return static_cast<std::uint64_t>(std::clamp(v, 0, 1023)) & 0x3FFULL; };
	return f(c[0]) | (f(c[1]) << 10) | (f(c[2]) << 20) | (f(c[3]) << 30);
}

std::set<std::uint64_t> naive_bfs(const TetrisMap& map, Piece piece) {
	struct St { int x, y, rs; bool lr; };
	std::set<std::tuple<int, int, int, bool>> vis;
	std::deque<St> q;
	std::set<std::uint64_t> lands;
	const TetrisNode st0 = TetrisNode::spawn(piece, &map, 0);
	if (!st0.check(map)) return lands;
	q.push_back({ st0.x, st0.y, st0.rs, false });
	vis.insert({ st0.x, st0.y, st0.rs, false });
	while (!q.empty()) {
		const St s = q.front(); q.pop_front();
		TetrisNode n(piece, s.x, s.y, s.rs);
		auto push = [&](const std::optional<TetrisNode>& nx, bool lr) {
			if (nx && vis.insert({ nx->x, nx->y, nx->rs, lr }).second) q.push_back({ nx->x, nx->y, nx->rs, lr });
		};
		if (auto dn = TetrisNode::shift(n, map, 0, -1)) push(dn, false);
		else lands.insert(pack_fp(n));
		push(TetrisNode::shift(n, map, -1, 0), false);
		push(TetrisNode::shift(n, map, 1, 0), false);
		push(TetrisNode::rotate<false>(n, map), true);
		push(TetrisNode::rotate<true>(n, map), true);
		push(TetrisNode::rotate180(n, map), true);
	}
	return lands;
}

}  // namespace

int main(int argc, char** argv) {
	utils::fatal::Install();
	utils::log().prefix = "[place] ";
	utils::log().cout_color = "";

	const int reps = (argc >= 2) ? (std::max)(1, std::stoi(argv[1])) : 50;
	const int map_count = (argc >= 3) ? (std::max)(1, std::stoi(argv[2])) : 24;

	std::vector<TetrisMap> maps;
	maps.emplace_back(10, 40);
	std::mt19937 rng(20261222u);
	for (int i = 0; i < map_count; ++i) {
		TetrisMap m(10, 40);
		const int maxh = (i < map_count / 2) ? 12 : 18;
		const int hole_pct = (i < map_count / 2) ? 18 : 32;
		for (int x = 0; x < 10; ++x) {
			const int h = static_cast<int>(rng() % static_cast<unsigned>(maxh + 1));
			for (int y = 0; y < h; ++y)
				if (static_cast<int>(rng() % 100) >= hole_pct) m.set(x, y);
		}
		m.update();
		maps.push_back(m);
	}

	std::size_t calls = 0, total_lands = 0, dup_fp = 0, only_ours = 0, only_naive = 0;
	double total_us = 0.0;
	TetrisNode buf[128];

	for (const auto& m : maps) {
		for (int p = 0; p < 7; ++p) {
			const Piece piece = static_cast<Piece>(p);
			const auto start = TetrisNode::spawn(piece, &m, 0);
			int n = 0;
			const auto t0 = std::chrono::steady_clock::now();
			for (int r = 0; r < reps; ++r) n = movegen::enumerate(m, start, buf, 128);
			const auto t1 = std::chrono::steady_clock::now();
			total_us += std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
			++calls;
			total_lands += static_cast<std::size_t>(n);

			std::set<std::uint64_t> ours;
			for (int i = 0; i < n; ++i) if (!ours.insert(pack_fp(buf[i])).second) ++dup_fp;
			const auto ref = naive_bfs(m, piece);
			for (auto fp : ours) if (!ref.contains(fp)) ++only_ours;
			for (auto fp : ref) if (!ours.contains(fp)) ++only_naive;
		}
	}
	utils::console("maps={} reps={} calls={} | avg={:.3f} us/piece | lands={} dup={} | only_ours={} only_naive={}\n",
		maps.size(), reps, calls, total_us / double(calls), total_lands, dup_fp, only_ours, only_naive).wait();
	return (only_ours == 0 && only_naive == 0 && dup_fp == 0) ? 0 : 1;
}
