// ============================================================================
//  Tetris:Base 的实现单元
// ============================================================================
module Tetris;

import std;
import :Base;

std::string to_string(const Oper& a) {
	static constexpr const char* kNames[] = { "Left", "Right", "SoftDrop", "HardDrop", "Hold", "Cw", "Ccw", "DropToBottom", "Rot180" };
	const int i = static_cast<int>(a);
	return (i >= 0 && i < 9) ? kNames[i] : "None";
}

std::string to_string(const Piece& p) {
	static constexpr const char* kNames[] = { "O", "I", "T", "L", "J", "S", "Z" };
	const int i = static_cast<int>(p);
	return (i >= 0 && i < 7) ? kNames[i] : " ";
}

std::string to_string(const TSpinType& p) {
	switch (p) {
	case TSpinType::TSpinMini: return "TSpinMini";
	case TSpinType::TSpin: return "TSpin";
	default: return "None";
	}
}

std::string to_string(const std::vector<Oper>& a) {
	std::string str;
	for (const auto v : a) str += to_string(v) + ' ';
	return str;
}

std::ostream& operator<<(std::ostream& out, const Oper& a) { return out << to_string(a); }
std::ostream& operator<<(std::ostream& out, const std::vector<Oper>& a) { return out << to_string(a); }
std::ostream& operator<<(std::ostream& out, const Piece& p) { return out << to_string(p); }
std::ostream& operator<<(std::ostream& out, const TSpinType& t) { return out << to_string(t); }
