// ============================================================================
//  ref_bench —— 直接编译 ref/pw-hbts-mcts.hpp 的参考基准 oracle
//  用法与参考 main 完全一致：--vs / --nnue / --gen-data / --marathon
// ============================================================================
#define main hb_reference_main
#include "../../ref/pw-hbts-mcts.hpp"
#undef main

int main(int argc, char** argv) {
	return hb_reference_main(argc, argv);
}
