// ============================================================================
//  ref_stage6_api —— 参考 Stage 6A/6B/6C 独立 TU
// ============================================================================
#define main hb_reference_main
#include "../../ref/pw-hbts-mcts.hpp"
#undef main

extern "C" void ref_stage6a() {
	hb_mcts::ThreadPool pool;
	bench_tetris_vs::run_duel(pool, nullptr);
}
extern "C" void ref_stage6b() { ref_stage6a(); }
extern "C" void ref_stage6c() { ref_stage6a(); }
