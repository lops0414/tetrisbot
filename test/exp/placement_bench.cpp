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

int main(int argc, char** argv) {
	utils::fatal::Install();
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
