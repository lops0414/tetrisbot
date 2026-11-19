// ============================================================================
//  tool.bitwise —— 无分支位运算小工具（从旧 tool.h 拆出）
//
//  文件名保持 .h，本文件是模块接口单元。
// ============================================================================
export module tool.bitwise;

export import std;

export namespace bitwise {
	inline int abs(int v) {
		return v * ((v > 0) - (v < 0));
	}

	inline int min(int x, int y) {
		return y ^ ((x ^ y) & -(x < y));
	}

	inline int max(int x, int y) {
		return x ^ ((x ^ y) & -(x < y));
	}
}