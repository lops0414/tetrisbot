// ============================================================================
//  Tetris:Game 的实现单元
// ============================================================================
module Tetris;

import std;
import :Game;

void Random::getBag() {
	std::array<Piece, 7> set{ Piece::O, Piece::I, Piece::T, Piece::L, Piece::J, Piece::S, Piece::Z };
	for (int i = 6; i > 0; --i) std::swap(set[i], set[randGen() % static_cast<unsigned>(i + 1)]);
	bag.insert(bag.end(), set.begin(), set.end());
}

Piece Random::getOne() {
	if (bag.empty()) {
		getBag();
		if (displayBag.empty()) { displayBag = std::move(bag); bag.clear(); getBag(); }
	}
	if (displayBag.size() < 7) {
		displayBag.push_back(bag.front());
		bag.erase(bag.begin());
	}
	const Piece p = displayBag.front();
	displayBag.erase(displayBag.begin());
	return p;
}

int Hold::exchange(TetrisNode& cur, Random& rS, const TetrisMap& map, int dySpawn) {
	if (!able) return 0;
	const Piece curType = cur.type;
	able = false;
	if (type != Piece::None) {
		const Piece out = type;
		type = curType;
		cur = TetrisNode::spawn(out, &map, dySpawn);
		return 1;
	}
	type = curType;
	cur = TetrisNode::spawn(rS.getOne(), &map, dySpawn);
	return 2;
}

int Recorder::timeRecord() {
	using clock = std::chrono::steady_clock;
	static auto last = clock::now();
	const auto now = clock::now();
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count();
	last = now;
	return static_cast<int>(ms);
}

void Recorder::add(Oper op, int t) {
	if (time.empty()) firstTime = t;
	oper.push_back(op);
	time.push_back(t);
}

std::tuple<int, Oper> Recorder::play() {
	const int idx = playIndex++;
	return { static_cast<std::size_t>(playIndex) >= time.size() ? 0 : time[playIndex],
		static_cast<std::size_t>(idx) >= oper.size() ? Oper::None : oper[idx] };
}

std::ostream& operator<<(std::ostream& out, const Recorder& R) {
	out << R.seed << ' ' << R.playIndex << ' ' << R.timeAll << ' ' << R.gameType << ' ' << R.firstTime << ' '
		<< R.time.size() << ' ' << R.oper.size() << '\n';
	out.write(reinterpret_cast<const char*>(R.time.data()), static_cast<std::streamsize>(R.time.size() * sizeof(int)));
	out.write(reinterpret_cast<const char*>(R.oper.data()), static_cast<std::streamsize>(R.oper.size() * sizeof(Oper)));
	return out;
}

std::istream& operator>>(std::istream& in, Recorder& R) {
	std::size_t tlen = 0, olen = 0;
	in >> R.seed >> R.playIndex >> R.timeAll >> R.gameType >> R.firstTime >> tlen >> olen;
	in.ignore(1);
	R.time.resize(tlen); R.oper.resize(olen);
	in.read(reinterpret_cast<char*>(R.time.data()), static_cast<std::streamsize>(tlen * sizeof(int)));
	in.read(reinterpret_cast<char*>(R.oper.data()), static_cast<std::streamsize>(olen * sizeof(Oper)));
	return in;
}

Recorder Recorder::readStruct(const std::string& s) { Recorder r; std::istringstream in(s); in >> r; return r; }
std::string Recorder::writeStruct(const Recorder& r) { std::ostringstream out; out << r; return out.str(); }

int TetrisGame::sendTrash(const std::tuple<TSpinType, int, bool, int>& status) {
	static constexpr std::array<const char*, 5> kNames{ "", "", "double", "triple", "tetris" };
	static constexpr int kClears[5]{ 0, 0, 1, 2, 4 };
	const auto& [spin, clear, b2b, combo] = status;
	int atk = 0;
	gd.clearTextInfo.clear();
	if (spin != TSpinType::None) {
		gd.clearTextInfo += "TSpin";
		if (clear == 1) atk += (spin == TSpinType::TSpinMini ? 0 : 2) + (b2b ? 1 : 0);
		else if (clear == 2) atk += (spin == TSpinType::TSpinMini ? 1 : 4) + (b2b ? 1 : 0);
		else if (clear >= 3) atk += 6 + (b2b ? 1 : 0);
		gd.clearTextInfo += std::to_string(clear - (spin == TSpinType::TSpinMini)) + " ";
	}
	else if (clear > 0) {
		const int c = (std::min)(clear, 4);
		atk += kClears[c] + (c == 4 && b2b ? 1 : 0);
		if (kNames[c][0]) gd.clearTextInfo += std::string(kNames[c]) + " ";
	}
	if (clear > 0 && b2b) gd.clearTextInfo += "b2b ";
	if (map.count == 0) { atk += 10; gd.clearTextInfo += "Perfect Clear "; }
	if (combo > 0) {
		atk += Modes::versus::comboTable[std::clamp(combo, 0, static_cast<int>(Modes::versus::comboTable.size()) - 1)];
		gd.clearTextInfo += "combo" + std::to_string(combo);
	}
	if (atk > 0) gd.clearTextInfo = "+" + std::to_string(atk) + " " + gd.clearTextInfo;
	return atk;
}

bool TetrisGame::opers(Oper a) {
	switch (a) {
	case Oper::Left: return left();
	case Oper::Right: return right();
	case Oper::SoftDrop: return softDrop();
	case Oper::HardDrop: return hardDrop();
	case Oper::Cw: return cw();
	case Oper::Ccw: return ccw();
	case Oper::Rot180: return rot180();
	case Oper::Hold: return hold();
	case Oper::DropToBottom: return dropToBottom();
	default: return false;
	}
}

bool TetrisGame::hold() {
	if (hS.exchange(tn, rS, map, dySpawn) > 0) {
		if (!gd.isReplay) record.add(Oper::Hold, record.timeRecord());
		tn.lastRotate = false;
		return true;
	}
	return false;
}

bool TetrisGame::left() {
	if (auto v = TetrisNode::shift(tn, map, -1, 0)) {
		if (!gd.isReplay) record.add(Oper::Left, record.timeRecord());
		tn = *v; tn.lastRotate = false; return true;
	}
	return false;
}

bool TetrisGame::right() {
	if (auto v = TetrisNode::shift(tn, map, 1, 0)) {
		if (!gd.isReplay) record.add(Oper::Right, record.timeRecord());
		tn = *v; tn.lastRotate = false; return true;
	}
	return false;
}

bool TetrisGame::softDrop() {
	if (auto v = TetrisNode::shift(tn, map, 0, -1)) {
		if (!gd.isReplay) record.add(Oper::SoftDrop, record.timeRecord());
		tn = *v; tn.lastRotate = false; return true;
	}
	return false;
}

bool TetrisGame::ccw() {
	if (auto v = TetrisNode::rotate<false>(tn, map)) {
		if (!gd.isReplay) record.add(Oper::Ccw, record.timeRecord());
		tn = *v; return true;
	}
	return false;
}

bool TetrisGame::cw() {
	if (auto v = TetrisNode::rotate<true>(tn, map)) {
		if (!gd.isReplay) record.add(Oper::Cw, record.timeRecord());
		tn = *v; return true;
	}
	return false;
}

bool TetrisGame::rot180() {
	if (auto v = TetrisNode::rotate180(tn, map)) {
		if (!gd.isReplay) record.add(Oper::Rot180, record.timeRecord());
		tn = *v; return true;
	}
	return false;
}

bool TetrisGame::dropToBottom() {
	if (const int d = tn.getDrop(map); d > 0) {
		tn.y -= d;
		if (!gd.isReplay) record.add(Oper::DropToBottom, record.timeRecord());
		tn.lastRotate = false;
		return true;
	}
	return false;
}

bool TetrisGame::hardDrop() {
	if (!gd.isReplay) record.add(Oper::HardDrop, record.timeRecord());
	hS.reset();
	const int d = tn.getDrop(map);
	if (d > 0) tn.lastRotate = false;
	tn.y -= (std::max)(0, d);
	if (tn.type == Piece::T && tn.lastRotate) tn.corner3<true>(map);

	auto [pieceChanges, clear] = tn.attachs(map);
	std::sort(pieceChanges.begin(), pieceChanges.end(), [](const Pos& a, const Pos& b) {
		return a.y == b.y ? a.x < b.x : a.y > b.y;
	});
	if (!clear.empty()) {
		std::vector<Pos> kept;
		for (auto p : pieceChanges) {
			int dec = 0; bool del = false;
			for (int n : clear) { if (p.y == n) { del = true; break; } if (p.y > n) ++dec; }
			if (!del) { p.y -= dec; kept.push_back(p); }
		}
		pieceChanges = std::move(kept);
	}

	const int cl = static_cast<int>(clear.size());
	if (cl == 4 || (cl > 0 && tn.typeTSpin != TSpinType::None)) ++gd.b2b;
	else if (cl > 0) gd.b2b = 0;
	gd.combo = cl > 0 ? gd.combo + 1 : 0;
	int attack = sendTrash({ tn.typeTSpin, cl, gd.b2b > 1, static_cast<int>(gd.combo) });
	++gd.pieces;
	gd.clear += static_cast<std::size_t>(cl);
	tn = gen_piece(rS.getOne());

	std::visit(overloaded{
		[&](Modes::sprint&) {},
		[&](Modes::dig& arg) { arg.handle(this, clear, pieceChanges); },
		[&](Modes::versus& arg) { gd.attack += static_cast<std::size_t>(attack); arg.handle(this, clear.empty(), attack, pieceChanges); },
	}, gm);
	gd.pieceChanges = std::move(pieceChanges);
	if (!tn.check(map)) gd.deaded = true;
	return true;
}

void TetrisGame::restart(unsigned seed) {
	rS = seed ? Random{ seed } : Random{};
	hS = Hold{};
	gd = gameData{};
	map = TetrisMapEx{ 10, 40 };
	tn = TetrisNode::spawn(rS.getOne(), &map, dySpawn);
	switchMode(mode, true);
	map.update(true);
	if (mode == 2) std::get<Modes::dig>(gm).digModAdd(this, std::get<Modes::dig>(gm).digRowUpper, true);
}

void TetrisGame::switchMode(std::size_t type, bool apply) {
	if (!apply) mode = type;
	else if (type == 0) gm = Modes::versus{};
	else if (type == 1) gm = Modes::sprint{};
	else if (type == 2) gm = Modes::dig{};
}
