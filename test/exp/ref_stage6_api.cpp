// ============================================================================
//  ref_stage6_api —— 参考 Stage 6A/6B/6C 单阶段 TU
// ============================================================================
#define main hb_reference_main
#include "../../ref/pw-hbts-mcts.hpp"
#undef main

namespace {
using namespace bench_tetris_vs;
void rep(std::string_view nm, const TetrisVersusEnv& e) {
    std::cout << std::format("  [{:<16}] Pcs={} | Atk={} | Sent={} | Can={} | APP={:.4f} | B2B%={:.1f}% | T1/2/3/M={}/{}/{}/{} | 4L={} | B2B={}(Max={}) | Cmb={} | PC={}", nm, e.pieces(), e.atk(), e.sent(), e.canceled(), e.app(), e.b2b_pct(), e.t1(), e.t2(), e.t3(), e.tm(), e.t4(), e.b2bh(), e.mb2bs(), e.mcmb(), e.pcc()) << std::endl;
}
void ref_tt() {
    bench_tetris_vs::flush_tt();
    auto ttl = bench_tetris_vs::g_ttl.load(), tth = bench_tetris_vs::g_tth.load();
    std::cout << std::format("[Eval-TT Stats] HitRate={:.2f}% [{}/{}]", ttl ? 100.0 * double(tth) / ttl : 0.0, tth, ttl) << std::endl;
}
}
extern "C" void ref_stage6a() {
    using namespace hb_mcts; using namespace bench_tetris_vs; bool use_nn = false; const NNUEEngine* nn = nullptr;
    g_ttl.store(0); g_tth.store(0);
    hb_mcts::ThreadPool pool;
    std::size_t sp_pcs = 150;
    std::cout << std::format("\n=== Stage 6A: {}-Piece Sprint ({}, Budget=1600, {} threads) ===\n", sp_pcs, use_nn ? "NNUE" : "Pure-MCTS", pool.size());
    {
        TetrisVersusEnv e(20261001ULL, false, nn); MCTSEngine<TetrisVersusEnv>::Config c{.rollout_max_depth = 0, .seed = 77777ULL}; c.schedule.n0_max = 8.0; c.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> ag(c, &pool); auto t0 = std::chrono::steady_clock::now(); std::size_t sd = 0;
        while (!e.is_terminal() && e.pieces() < sp_pcs) {
            auto mv = ag.search(e, 1600); sd += ag.max_depth_reached(); int sent = e.step_and_get_sent(mv);
            if (sent >= 4 || mv.spin == 2 || e.pieces() == sp_pcs)
                std::cout << std::format("  [#{:3d}] {}{}(r{},x{},y{},sp={}) -> +{:2d} | Atk={:3d} | APP={:.4f} | T2={} T3={} 4L={} B2B={} PC={} | H={}\n",
                                         e.pieces(), mv.use_hold?"[H]":"", TetrisVersusEnv::pch(mv.piece), mv.rot, mv.x, mv.y, mv.spin, sent, e.atk(), e.app(), e.t2(), e.t3(), e.t4(), e.b2bh(), e.pcc(), e.mh());
        }
        double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::cout << std::format("=== 6A ({:.3f}s, {:.2f} PPS, AvgD={:.2f}) ===\n", el, double(e.pieces())/el, double(sd)/std::max<std::size_t>(1, e.pieces()));
        rep(use_nn ? "NNUE Sprint" : "PW-HBTS Sprint", e);
    }


    pool.parallel_run(pool.size(), [](std::size_t) { flush_tt(); });
    ref_tt();
}

extern "C" void ref_stage6b() {
    using namespace hb_mcts; using namespace bench_tetris_vs; bool use_nn = false; const NNUEEngine* nn = nullptr;
    g_ttl.store(0); g_tth.store(0);
    hb_mcts::ThreadPool pool;
    std::size_t max_t = 250;
    std::string_view n1 = use_nn ? "NNUE-1600" : "MCTS-1600", n2 = use_nn ? "Heur-1600" : "MCTS-800";
    std::cout << std::format("\n=== Stage 6B: Arena Duel ({} vs {}, {} threads) ===\n", n1, n2, pool.size());
    {
        TetrisVersusEnv p1(20260001ULL, false, nn), p2(20260001ULL, false, nullptr);
        MCTSEngine<TetrisVersusEnv>::Config c1{.rollout_max_depth = 0, .seed = 55555ULL}, c2{.rollout_max_depth = 0, .seed = 66666ULL};
        c1.schedule.n0_max = c2.schedule.n0_max = 8.0; c1.schedule.pw_coef = c2.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> a1(c1, &pool), a2(c2, &pool); auto t0 = std::chrono::steady_clock::now(); std::size_t t = 0;
        while (!p1.is_terminal() && !p2.is_terminal() && t < max_t) {
            ++t; int s1 = p1.step_and_get_sent(a1.search(p1, 1600)), s2 = p2.step_and_get_sent(a2.search(p2, use_nn ? 1600 : 800));
            if (s1 > 0) p2.receive_garbage(s1); if (s2 > 0) p1.receive_garbage(s2);
            if (s1 >= 6 || s2 >= 6 || t % 50 == 0 || p1.is_terminal() || p2.is_terminal()) print_duel(p1, p2, n1, n2, t, s1, s2);
        }
        double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string w = (p2.is_terminal()&&!p1.is_terminal()) ? std::format("{} (KO!)", n1) : (p1.is_terminal()&&!p2.is_terminal()) ? std::format("{} (KO!)", n2) : (p1.net()>=p2.net() ? std::format("{} (NetEff)", n1) : std::format("{} (NetEff)", n2));
        std::cout << std::format("\n=== 6B Summary ({} turns, {:.3f}s) | WINNER: {} ===\n", t, el, w);
        rep(n1, p1); rep(n2, p2);
    }


    pool.parallel_run(pool.size(), [](std::size_t) { flush_tt(); });
    ref_tt();
}

extern "C" void ref_stage6c() {
    using namespace hb_mcts; using namespace bench_tetris_vs; bool use_nn = false; const NNUEEngine* nn = nullptr;
    g_ttl.store(0); g_tth.store(0);
    hb_mcts::ThreadPool pool;
    std::cout << "\n=== Stage 6C: Self-Attack 100%-Messy-Cheese Crucible (Max 250 Pcs, Budget=1600) ===\n";
    {
        TetrisVersusEnv se(20269999ULL, true, nn); MCTSEngine<TetrisVersusEnv>::Config c{.rollout_max_depth = 0, .seed = 99991ULL}; c.schedule.n0_max = 8.0; c.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> ag(c, &pool); auto t0 = std::chrono::steady_clock::now();
        while (!se.is_terminal() && se.pieces() < 250) {
            auto mv = ag.search(se, 1600); int sent = se.step_and_get_sent(mv); if (sent > 0 && !se.is_terminal()) se.receive_garbage(sent);
            if (sent >= 5 || se.mh() >= 16 || se.pieces() % 50 == 0 || se.is_terminal())
                print_one(se, std::format("[Self-Atk #{}] {}{}(sp={}) -> +{} | P:{} | H:{}(Pk:{}) | APP:{:.4f} | B2B%:{:.1f}% | Can:{} | T1/2/3/4={}/{}/{}/{}",
                                          se.pieces(), mv.use_hold?"[H]":"", TetrisVersusEnv::pch(mv.piece), mv.spin, sent, se.pend(), se.mh(), se.pk(), se.app(), se.b2b_pct(), se.canceled(), se.t1(), se.t2(), se.t3(), se.t4()));
        }
        double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string_view v = !se.is_terminal() ? (se.b2b_pct()>=60.0 ? "[ELITE! SURVIVED 250 PCS WITH >60% B2B!]" : "[SURVIVED 250 PCS - MESSY DOWNSTACK + CHEESE T-SPIN!]") : (se.dg()&&se.app()>=0.75&&se.b2b_pct()>=60.0 ? "[VALID SELF-OVERKILL!]" : "[INVALID / DRY SUICIDE]");
        std::cout << std::format("\n=== 6C Summary ({} pcs, {:.3f}s, PkH={}) ===\n  Verdict: {}\n", se.pieces(), el, se.pk(), v);
        rep("Self-Attack AI", se);
    }


    pool.parallel_run(pool.size(), [](std::size_t) { flush_tt(); });
    ref_tt();
}

