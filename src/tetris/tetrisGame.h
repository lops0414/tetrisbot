// ============================================================================
//  Tetris:Game —— 精简游戏状态机（7-Bag / Hold / 录制 / 对战 / 挖掘 / 冲刺）
// ============================================================================
export module Tetris:Game;

export import std;
import :Base;

template <class... Ts> struct overloaded : Ts... { using Ts::operator()...; };

export class Random {
public:
	unsigned seed;
	std::vector<Piece> bag, displayBag;
	std::default_random_engine randGen;

	Random(unsigned _seed = static_cast<unsigned>(std::chrono::system_clock::now().time_since_epoch().count()))
		: seed(_seed), randGen(_seed) {}

	void getBag();
	Piece getOne();
};

export class Hold {
public:
	bool able = true;
	Piece type = Piece::None;
	void reset() noexcept { able = true; }
	int exchange(TetrisNode&, Random&, const TetrisMap&, int);
};

export class Recorder {
public:
	int seed = -1, firstTime = 0, playIndex = 0, timeAll = 0, gameType = 1;
	std::vector<int> time;
	std::vector<Oper> oper;

	explicit Recorder(int _seed = -1) : seed(_seed) {}
	int timeRecord();
	void clear() noexcept { time.clear(); oper.clear(); playIndex = 0; }
	void add(Oper op, int t);
	std::tuple<int, Oper> play();
	void reset() noexcept { playIndex = 0; }
	bool isEnd() const noexcept { return static_cast<std::size_t>(playIndex) >= time.size(); }
	static Recorder readStruct(const std::string&);
	static std::string writeStruct(const Recorder&);
	friend std::ostream& operator<<(std::ostream&, const Recorder&);
	friend std::istream& operator>>(std::istream&, Recorder&);
};

export namespace Modes {
	struct dig {
		int digRowUpper = 18;
		int digRows = 18; // 修复原声明顺序导致的未初始化 UB
		int digRowsEnd = 10000;

		template <class T>
		void digModAdd(T* tg, int needDigRows, bool isInit) {
			auto& map = tg->map;
			auto& randSys = tg->rS;
			for (int i = 0; i < needDigRows; ++i) {
				int row = 0, num = 0;
				do {
					num = static_cast<int>(randSys.randGen() % 10);
					row = 0x3FF & ~(1 << num);
				} while (row == static_cast<int>(map.row(0)));
				map.push_row(static_cast<std::uint64_t>(row));
				if (!isInit) {
					map.colorDatas.pop_back();
					map.colorDatas.insert(map.colorDatas.begin(), std::vector<Piece>(map.width, Piece::Trash));
					map.colorDatas[0][num] = Piece::None;
				}
			}
			digRows = digRowUpper;
			map.update();
		}

		template <class T>
		void handle(T* tg, std::vector<int>& clear, std::vector<Pos>& pieceChanges) {
			auto& map = tg->map;
			if (digRowsEnd <= 0) return;
			for (int r : clear) if (r < (std::min)(digRows, digRowUpper)) --digRows;
			if (clear.empty()) {
				const int roof = *std::max_element(map.top + 3, map.top + 7);
				const int need = (std::max)(0, (std::min)(20 - roof - 2, digRowUpper - digRows));
				digRowsEnd -= need;
				digModAdd(tg, need, false);
				digRows = digRowUpper;
				for (auto& pos : pieceChanges) pos.y += need;
			}
		}
	};

	struct versus {
		int trashLinesCount = 0;
		std::list<int> trashLines;
		static constexpr std::array<int, 12> comboTable{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5 };

		template <class T>
		void handle(T* tg, bool noClear, int& attack, std::vector<Pos>& pieceChanges) {
			auto& map = tg->map;
			auto& rS = tg->rS;
			auto addLines = [&](int rows) {
				const int num = static_cast<int>(rS.randGen() % 10);
				const std::uint64_t row = 0x3FFULL & ~(1ULL << num);
				for (int i = 0; i < rows; ++i) {
					map.push_row(row);
					map.colorDatas.pop_back();
					map.colorDatas.insert(map.colorDatas.begin(), std::vector<Piece>(map.width, Piece::Trash));
					map.colorDatas[0][num] = Piece::None;
				}
			};
			int addCount = 0;
			{
				std::lock_guard guard(tg->mtx);
				while (trashLinesCount > 0 && !trashLines.empty()) {
					int& first = trashLines.front();
					if (!noClear) {
						if (attack <= 0) break;
						const int offset = (std::min)(attack, first);
						attack -= offset; first -= offset;
						trashLinesCount = (std::max)(trashLinesCount - offset, 0);
						if (first <= 0) trashLines.pop_front();
					}
					else {
						trashLinesCount = (std::max)(trashLinesCount - first, 0);
						addCount += first;
						addLines(first);
						trashLines.pop_front();
					}
				}
				if (noClear && addCount > 0) {
					trashLinesCount = 0;
					map.update(false);
					for (auto& pos : pieceChanges) pos.y += addCount;
				}
			}
			attack = (std::max)(0, attack);
			if (tg->opponent && attack > 0 && std::holds_alternative<versus>(tg->opponent->gm)) {
				std::lock_guard guard(tg->opponent->mtx);
				std::get<versus>(tg->opponent->gm).addTrash(attack);
			}
		}

		void addTrash(int attack) { trashLines.push_back(attack); trashLinesCount += attack; }
	};

	struct sprint {};
}  // namespace Modes

export class TetrisGame {
protected:
	struct gameData {
		std::size_t clear = 0, b2b = 0, combo = 0, pieces = 0, attack = 0;
		bool isReplay = false, deaded = false;
		std::string clearTextInfo{};
		std::vector<Pos> pieceChanges{};
	};

	std::mutex mtx;
	int dySpawn = -18;
	std::size_t mode = 0;
	TetrisGame* opponent = nullptr;
	Random rS{};
	Hold hS;
	gameData gd;
	std::variant<Modes::versus, Modes::dig, Modes::sprint> gm;
	TetrisMapEx map{ 10, 40 };
	TetrisNode tn{ TetrisNode::spawn(rS.getOne(), &map, dySpawn) };
	Recorder record{ static_cast<int>(rS.seed) };

public:
	TetrisGame() { restart(); }

	bool opers(Oper a);
	int field_roof() const noexcept { return map.roof; }
	int sendTrash(const std::tuple<TSpinType, int, bool, int>&);
	bool hold();
	bool left();
	bool right();
	bool softDrop();
	bool hardDrop();
	bool dropToBottom();
	bool ccw();
	bool cw();
	bool rot180();
	void restart() { restart(0u); }
	void restart(unsigned seed);
	void switchMode(std::size_t, bool = false);
	TetrisNode gen_piece(Piece p) const noexcept { return TetrisNode::spawn(p, &map, dySpawn); }

	friend struct Modes::versus;
	friend struct Modes::dig;
};
