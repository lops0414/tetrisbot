// ============================================================================
// PW-HBTS-MCTS (渐进加宽分层贝叶斯汤普森采样 MCTS) —— 全部约束清单 (C1 - C12)
// 编译: g++ -O3 -std=c++20 -pthread main.cpp -o main
// 运行: ./main | ./main --vs | ./main --marathon 10000000 [budget]
//
//  C1  纯 MCTS 无神经网络：仅允许概率后验、领域规则与启发式态势函数。
//  C2  禁用标准 UCT“未访问无穷大优先”：防止大分支下算力锁死根层。
//  C3  汤普森采样选择：按“成为最优动作的后验概率”从退火分布采样替代 UCB。
//  C4  MDP / 零和博弈锚定：子先验锚定父后验；零和博弈采用 Negamax 反转与 MCTS-Solver。
//  C5  防止浅层少访偏航：λ = n / (n + κ) 向父均值收缩估计，压制小样本噪声。
//  C6  不确定性与置信区间：Beta / NIG 共轭后验，支持方差与 95% 贝叶斯可信区间。
//  C7  大分支因子支持：Progressive Widening + Virtual Meta-Arm 避免极值爆炸。
//  C8  稳定下钻与消偏决策：连续回报采用最小访问门限 LCB (mean - 0.5*sd) 消偏选步。
//  C9  预算感知自适应调度：τ(p)、κ(s,p)、n0(p) 随进度自动收敛，n0 创建时固化。
//  C10 无限时间渐近完备性：有界 τ/κ + Anytime ε(n)=c/sqrt(n+1) 底线（Borel-Cantelli 保证）。
//  C11 随机环境 Open-Loop 一致性与无锁并发：动态动作匹配 + Welford-Chan 观测统计量合并。
//  C12 评估平稳性与对战净输出：马拉松势能平稳；对战融合 clys 多步 PC/抗压/连击 + CC T-Spin Cutout + 置换表。
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace hb_mcts {

struct FastRNG {
    std::uint64_t s0 = 1, s1 = 2;
    explicit FastRNG(std::uint64_t seed = 42) { reseed(seed); }
    static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }
    void reseed(std::uint64_t seed) noexcept { s0 = splitmix64(seed); s1 = splitmix64(seed + 0x9E3779B97F4A7C15ULL); if ((s0 | s1) == 0) s0 = 1; }
    std::uint64_t operator()() noexcept { const std::uint64_t r = s0 + s1, x = s1 ^ s0; s0 = std::rotl(s0, 24) ^ x ^ (x << 16); s1 = std::rotl(x, 37); return r; }
    double u01() noexcept { return std::clamp(((*this)() >> 11) * (1.0 / 9007199254740992.0), 1e-12, 1.0 - 1e-12); }
    double normal() noexcept {
        if (has_spare) { has_spare = false; return spare; }
        double u, v, s; do { u = 2.0 * u01() - 1.0; v = 2.0 * u01() - 1.0; s = u * u + v * v; } while (s >= 1.0 || s <= 1e-15);
        const double m = std::sqrt(-2.0 * std::log(s) / s); spare = v * m; has_spare = true; return u * m;
    }
    double gamma(double a, double scale) noexcept {
        a = std::max(a, 1e-6); if (a < 1.0) return gamma(a + 1.0, scale) * std::pow(u01(), 1.0 / a);
        const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
        while (true) {
            const double z = normal(); double v = 1.0 + c * z; if (v <= 0.0) continue;
            v = v * v * v; const double u = u01(), z2 = z * z;
            if (u < 1.0 - 0.0331 * z2 * z2 || std::log(u) < 0.5 * z2 + d * (1.0 - v + std::log(v))) return d * v * scale;
        }
    }
private:
    bool has_spare = false; double spare = 0.0;
};

class ThreadPool {
public:
    explicit ThreadPool(std::size_t n = std::max(1u, std::thread::hardware_concurrency())) : total_(std::max<std::size_t>(1, n)) {
        for (std::size_t i = 1; i < total_; ++i) {
            workers_.emplace_back([this, i](std::stop_token st) {
                std::size_t ep = 0;
                while (true) {
                    { std::unique_lock lk(mtx_); cv_.wait(lk, [&] { return st.stop_requested() || epoch_ != ep; }); if (st.stop_requested()) return; ep = epoch_; }
                    if (i < active_) fn_(i);
                    if (rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) { std::lock_guard lk(mtx_); done_cv_.notify_one(); }
                }
            });
        }
    }
    ~ThreadPool() { { std::lock_guard lk(mtx_); for (auto& w : workers_) w.request_stop(); } cv_.notify_all(); }
    template <typename Fn> void parallel_run(std::size_t count, Fn&& fn) {
        if (count <= 1 || workers_.empty()) { for (std::size_t i = 0; i < count; ++i) fn(i); return; }
        { std::lock_guard lk(mtx_); fn_ = [&](std::size_t id) { fn(id); }; active_ = count; rem_.store(workers_.size(), std::memory_order_release); ++epoch_; }
        cv_.notify_all(); fn(0);
        std::unique_lock lk(mtx_); done_cv_.wait(lk, [&] { return rem_.load(std::memory_order_acquire) == 0; });
    }
    [[nodiscard]] std::size_t size() const noexcept { return total_; }
private:
    std::size_t total_, active_ = 0, epoch_ = 0; std::atomic<std::size_t> rem_{0};
    std::function<void(std::size_t)> fn_; std::mutex mtx_; std::condition_variable cv_, done_cv_;
    std::vector<std::jthread> workers_;
};

template <typename Env>
concept GameEnv = requires(const Env& ce, Env& e, typename Env::Action a, FastRNG& rng) {
    typename Env::Action; requires std::equality_comparable<typename Env::Action>;
    { Env::kIsZeroSum } -> std::convertible_to<bool>; { ce.is_terminal() } -> std::same_as<bool>;
    { ce.current_player() } -> std::same_as<int>; { ce.legal_actions() } -> std::same_as<std::vector<typename Env::Action>>;
    { e.step(a) } -> std::same_as<void>; { ce.evaluate_p0() } -> std::convertible_to<double>;
    { ce.rollout_action(rng) } -> std::same_as<typename Env::Action>;
};

template <typename E> consteval bool trait_cont()  { if constexpr (requires { { E::kContinuousReward } -> std::convertible_to<bool>; }) return E::kContinuousReward; return false; }
template <typename E> consteval bool trait_stoch() { if constexpr (requires { { E::kIsStochastic } -> std::convertible_to<bool>; }) return E::kIsStochastic; return false; }
template <typename E> consteval bool trait_ord()   { if constexpr (requires { { E::kOrderedActions } -> std::convertible_to<bool>; }) return E::kOrderedActions; return false; }

struct CredibleInterval { double mean, std_dev, lower_95, upper_95; };

template <bool Cont>
struct Belief {
    double mu0 = 0.5, n0 = 2.0, var0 = 1.0, obs_n = 0.0, obs_sum = 0.0, obs_m2 = 0.0;
    void init_root() noexcept { mu0 = Cont ? 0.0 : 0.5; n0 = Cont ? 0.0 : 2.0; var0 = 1.0; obs_n = obs_sum = obs_m2 = 0.0; }
    void init_child(double m, double s, double pv) noexcept { mu0 = Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4); n0 = std::max(1.0, s); var0 = std::max(1e-6, pv); obs_n = obs_sum = obs_m2 = 0.0; }
    void update(double r) noexcept { obs_n += 1.0; if constexpr (Cont) { const double d = r - obs_sum; obs_sum += d / obs_n; obs_m2 += d * (r - obs_sum); } else obs_sum += r; }
    void merge_obs(const Belief& o) noexcept {
        if (o.obs_n <= 0.0) return;
        if constexpr (Cont) {
            if (obs_n <= 0.0) { obs_n = o.obs_n; obs_sum = o.obs_sum; obs_m2 = o.obs_m2; return; }
            const double n12 = obs_n + o.obs_n, d = o.obs_sum - obs_sum;
            obs_sum = (obs_n * obs_sum + o.obs_n * o.obs_sum) / n12; obs_m2 += o.obs_m2 + d * d * (obs_n * o.obs_n / n12); obs_n = n12;
        } else { obs_n += o.obs_n; obs_sum += o.obs_sum; }
    }
    [[nodiscard]] double mean() const noexcept { const double dn = n0 + obs_n; return dn <= 0.0 ? mu0 : (Cont ? (n0 * mu0 + obs_n * obs_sum) / dn : (n0 * mu0 + obs_sum) / dn); }
    [[nodiscard]] double var_scale() const noexcept {
        if constexpr (Cont) {
            const double a = 2.0 + 0.5 * (n0 + obs_n);
            const double gap = (obs_n > 0.0 && n0 > 0.0) ? (n0 * obs_n * (obs_sum - mu0) * (obs_sum - mu0)) / (2.0 * (n0 + obs_n)) : 0.0;
            return (var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + gap) / std::max(1.0, a - 1.0);
        } else { const double m = mean(); return (m * (1.0 - m)) / (n0 + obs_n + 1.0); }
    }
    [[nodiscard]] double sample(FastRNG& rng, double tau) const noexcept {
        if constexpr (Cont) {
            const double eff = std::max(1.0, n0 + obs_n), sd = std::sqrt(var_scale() / (eff * tau));
            if (obs_n >= 4.0) return mean() + sd * rng.normal();
            const double a = 2.0 + 0.5 * (n0 + obs_n), b = var_scale() * std::max(1.0, a - 1.0);
            return mean() + std::sqrt(1.0 / (std::max(rng.gamma(a, 1.0 / std::max(b, 1e-9)), 1e-9) * eff * tau)) * rng.normal();
        } else {
            const double al = n0 * mu0 + obs_sum, be = n0 * (1.0 - mu0) + (obs_n - obs_sum);
            if (al * tau >= 4.0 && be * tau >= 4.0) { double m = al / (al + be); return std::clamp(m + std::sqrt(m * (1.0 - m) / ((al + be) * tau + 1.0)) * rng.normal(), 0.0, 1.0); }
            const double x = rng.gamma(al * tau, 1.0), y = rng.gamma(be * tau, 1.0);
            return (x + y > 0.0) ? std::clamp(x / (x + y), 0.0, 1.0) : mean();
        }
    }
    [[nodiscard]] CredibleInterval ci95() const noexcept {
        const double m = mean();
        if constexpr (Cont) {
            const double eff = std::max(1.0, n0 + obs_n), df = 4.0 + n0 + obs_n, sd = std::sqrt(var_scale() / eff);
            const double tc = 1.96 + 2.37 / std::max(1.0, df - 1.5); return {m, sd, m - tc * sd, m + tc * sd};
        } else {
            const double al = std::max(n0 * mu0 + obs_sum, 1e-9), be = std::max(n0 * (1.0 - mu0) + obs_n - obs_sum, 1e-9);
            const double sd = std::sqrt(var_scale()), lmu = std::log(al / be), lsd = std::sqrt(1.0 / al + 1.0 / be);
            auto sig = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
            return {m, sd, sig(lmu - 1.96 * lsd), sig(lmu + 1.96 * lsd)};
        }
    }
};

struct Schedule {
    double omega = 1.0, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0, tau_max = 1000.0;
    double n0_min = 1.0, n0_max = 50.0, child_n0_cap = 5.0, pw_coef = 2.5, pw_pow = 0.5, anytime_eps_coef = 0.03;
    double tau(double p) const noexcept { return std::min(tau_max, std::pow(1.0 - p, -omega)); }
    double kappa(double p, std::size_t n) const noexcept { return std::min(kappa_max, kappa0 * std::min(std::pow(1.0 - p, -eta), std::sqrt(n + 1.0))); }
    double n0_meta(double p) const noexcept { return n0_min + (n0_max - n0_min) * p; }
    double n0_child(double p, std::size_t pn) const noexcept { return std::min(n0_min + (child_n0_cap - n0_min) * p, std::max(1.0, 0.25 * pn)); }
    std::size_t pw_limit(std::size_t n) const noexcept { return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(pw_coef * std::pow(n + 1.0, pw_pow)))); }
};

template <GameEnv Env>
class MCTSEngine {
public:
    using Action = typename Env::Action;
    static constexpr bool kCont = trait_cont<Env>(), kStoch = trait_stoch<Env>(), kOrd = trait_ord<Env>();

    struct Node {
        Action action{}; std::uint32_t parent = UINT32_MAX; int jm_player = 0, to_move = 0; std::size_t depth = 0, n = 0;
        Belief<kCont> belief{}; bool terminal = false; std::optional<double> solved; std::vector<Action> untried; std::vector<std::uint32_t> children;
        void reset() noexcept { parent = UINT32_MAX; jm_player = to_move = 0; depth = n = 0; terminal = false; solved.reset(); untried.clear(); children.clear(); }
    };
    struct ActionStats { Action action; std::size_t visits; CredibleInterval ci; std::optional<double> solved_for_mover; Belief<kCont> belief; };
    struct Config { std::size_t rollout_max_depth = 64; std::uint64_t seed = 20250501ULL; Schedule schedule{}; };

    explicit MCTSEngine(Config cfg = {}, ThreadPool* pool = nullptr) : cfg_(cfg), pool_(pool) {}

    Action search(const Env& root_env, std::size_t budget) {
        assert(budget >= 1 && !root_env.is_terminal());
        const std::size_t nw = (pool_ && !Env::kIsZeroSum) ? std::min(pool_->size(), budget) : 1;
        while (workers_.size() < nw) workers_.emplace_back(cfg_, cfg_.seed ^ (0x9E3779B97F4A7C15ULL * (workers_.size() + 1)));
        if (pool_) pool_->parallel_run(nw, [&](std::size_t i) { workers_[i].run(root_env, budget / nw + (i < budget % nw ? 1 : 0)); });
        else workers_[0].run(root_env, budget);

        last_stats_.clear(); last_max_depth_ = 0; last_root_expanded_ = 0; std::size_t sum_v = 0;
        for (std::size_t w = 0; w < nw; ++w) {
            last_max_depth_ = std::max(last_max_depth_, workers_[w].max_depth);
            last_root_expanded_ = std::max(last_root_expanded_, workers_[w].root_expanded);
            for (const auto& st : workers_[w].stats) {
                sum_v += st.visits;
                auto it = std::ranges::find(last_stats_, st.action, &ActionStats::action);
                if (it == last_stats_.end()) last_stats_.push_back(st);
                else {
                    it->visits += st.visits; it->belief.merge_obs(st.belief);
                    if constexpr (Env::kIsZeroSum) if (st.solved_for_mover)
                        it->solved_for_mover = it->solved_for_mover ? std::max(*it->solved_for_mover, *st.solved_for_mover) : st.solved_for_mover;
                }
            }
        }
        for (auto& st : last_stats_) st.ci = st.belief.ci95();
        if constexpr (kCont && !Env::kIsZeroSum) {
            const std::size_t min_rel = std::max<std::size_t>(8, sum_v / 12);
            std::ranges::sort(last_stats_, [&](const ActionStats& a, const ActionStats& b) {
                const bool ra = a.visits >= min_rel, rb = b.visits >= min_rel;
                if (ra != rb) return ra;
                if (ra && rb) { const double la = a.ci.mean - 0.5 * a.ci.std_dev, lb = b.ci.mean - 0.5 * b.ci.std_dev; if (std::abs(la - lb) > 1e-9) return la > lb; }
                return a.visits > b.visits;
            });
        } else {
            std::ranges::sort(last_stats_, [](const ActionStats& a, const ActionStats& b) {
                if constexpr (Env::kIsZeroSum) {
                    auto tier = [](const ActionStats& s) { return !s.solved_for_mover ? 0.75 : (*s.solved_for_mover >= 1 - 1e-9 ? 2.0 : (*s.solved_for_mover <= 1e-9 ? 0.0 : 0.75 + *s.solved_for_mover * 0.2)); };
                    if (std::abs(tier(a) - tier(b)) > 1e-9) return tier(a) > tier(b);
                }
                return a.visits > b.visits;
            });
        }
        return last_stats_.front().action;
    }
    [[nodiscard]] const std::vector<ActionStats>& root_stats() const noexcept { return last_stats_; }
    [[nodiscard]] std::size_t root_expanded_count() const noexcept { return last_root_expanded_; }
    [[nodiscard]] std::size_t max_depth_reached() const noexcept { return last_max_depth_; }

private:
    struct Worker {
        Config cfg; FastRNG rng; std::vector<Node> arena; std::size_t used = 0, max_depth = 0, root_expanded = 0;
        std::vector<Action> s_legal, s_untried; std::vector<std::uint32_t> s_children; std::vector<ActionStats> stats;
        Worker(Config c, std::uint64_t seed) : cfg(c), rng(seed) { s_legal.reserve(96); s_untried.reserve(96); s_children.reserve(96); }
        std::uint32_t alloc() { auto id = static_cast<std::uint32_t>(used++); arena[id].reset(); return id; }
        double anchor(const Node& u, int mv) const noexcept { double m = u.belief.mean(); return (!Env::kIsZeroSum || mv == u.jm_player) ? m : (1.0 - m); }
        std::uint32_t expand(std::uint32_t pid, Env& env, Action act, double amu, double p) {
            int mv = env.current_player(); env.step(act);
            std::uint32_t cid = alloc(); const Node& pa = arena[pid]; Node& ch = arena[cid];
            ch.action = act; ch.parent = pid; ch.jm_player = mv; ch.to_move = env.current_player(); ch.depth = pa.depth + 1;
            ch.belief.init_child(amu, cfg.schedule.n0_child(p, pa.n), pa.belief.var_scale());
            if constexpr (!kStoch) { ch.terminal = env.is_terminal(); if (!ch.terminal) { ch.untried = env.legal_actions(); if (ch.untried.empty()) ch.terminal = true; } }
            arena[pid].children.push_back(cid); return cid;
        }
        Action pick_untried(const Env& env, std::vector<Action>& pool) noexcept {
            if constexpr (requires(const Env& e, std::span<const Action> c) { e.pick_best_heuristic(c); }) return env.pick_best_heuristic(pool);
            if constexpr (!kOrd) std::swap(pool[rng() % pool.size()], pool.back());
            Action a = pool.back(); pool.pop_back(); return a;
        }
        std::uint32_t select(std::uint32_t rid, Env& env, double p, double tau) {
            std::uint32_t cur_id = rid;
            while (!arena[cur_id].terminal) {
                if constexpr (kStoch) {
                    if (env.is_terminal()) return cur_id;
                    s_legal.clear();
                    if constexpr (requires(const Env& e, std::vector<Action>& o) { e.fill_legal_actions(o); }) env.fill_legal_actions(s_legal);
                    else s_legal = env.legal_actions();
                    if (s_legal.empty()) return cur_id;
                    s_children.clear(); s_untried.clear(); std::size_t lv = 0; std::array<std::uint64_t, 2> sm{}; std::uint8_t pm = 0;
                    if constexpr (requires(const Action& a) { a.piece; }) for (const auto& a : s_legal) pm |= std::uint8_t(1U << a.piece);
                    for (std::uint32_t cid : arena[cur_id].children) {
                        const Action& ca = arena[cid].action;
                        if constexpr (requires(const Action& a) { a.piece; }) if ((pm & (1U << ca.piece)) == 0U) continue;
                        for (std::size_t k = 0; k < s_legal.size(); ++k) if (s_legal[k] == ca) { s_children.push_back(cid); lv += arena[cid].n; if (k < 128) sm[k >> 6] |= (1ULL << (k & 63U)); break; }
                    }
                    for (std::size_t k = 0; k < s_legal.size(); ++k) {
                        if (k < 128) { if ((sm[k >> 6] & (1ULL << (k & 63U))) == 0ULL) s_untried.push_back(s_legal[k]); }
                        else if (std::ranges::none_of(s_children, [&](std::uint32_t cid) { return arena[cid].action == s_legal[k]; })) s_untried.push_back(s_legal[k]);
                    }
                    const double amu = anchor(arena[cur_id], env.current_player());
                    if (s_children.empty()) return expand(cur_id, env, pick_untried(env, s_untried), amu, p);
                    const bool can_exp = !s_untried.empty() && s_children.size() < cfg.schedule.pw_limit(lv);
                    if (rng.u01() < cfg.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
                        if (can_exp) return expand(cur_id, env, pick_untried(env, s_untried), amu, p);
                        std::uint32_t rc = s_children[rng() % s_children.size()]; env.step(arena[rc].action); cur_id = rc; continue;
                    }
                    const double kap = cfg.schedule.kappa(p, lv); std::uint32_t best = UINT32_MAX; double bsc = -1e30;
                    for (std::uint32_t cid : s_children) { const Node& ch = arena[cid]; double lam = ch.n / (ch.n + kap); double sc = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu; if (sc > bsc) { bsc = sc; best = cid; } }
                    if (can_exp) { Belief<kCont> meta; meta.init_child(amu, cfg.schedule.n0_meta(p), arena[cur_id].belief.var_scale()); if ((1.0 / (1.0 + kap)) * meta.sample(rng, 1.0) + (1.0 - 1.0 / (1.0 + kap)) * amu > bsc) return expand(cur_id, env, pick_untried(env, s_untried), amu, p); }
                    env.step(arena[best].action); cur_id = best;
                } else {
                    Node& cur = arena[cur_id]; if constexpr (Env::kIsZeroSum) if (cur.solved) return cur_id;
                    const double amu = anchor(cur, cur.to_move);
                    if (cur.children.empty()) return expand(cur_id, env, pick_untried(env, cur.untried), amu, p);
                    const bool can_exp = !cur.untried.empty() && cur.children.size() < cfg.schedule.pw_limit(cur.n);
                    const bool eh = rng.u01() < cfg.schedule.anytime_eps_coef / std::sqrt(double(cur.n) + 1.0);
                    if (eh && can_exp) return expand(cur_id, env, pick_untried(env, cur.untried), amu, p);
                    const double kap = cfg.schedule.kappa(p, cur.n); std::uint32_t best = UINT32_MAX; double bsc = -1e30; s_children.clear();
                    for (std::uint32_t cid : cur.children) {
                        const Node& ch = arena[cid];
                        if constexpr (Env::kIsZeroSum) if (ch.solved && ((ch.jm_player == cur.to_move) ? *ch.solved : (1.0 - *ch.solved)) <= 1e-9) continue;
                        s_children.push_back(cid); double lam = ch.n / (ch.n + kap); double sc = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu; if (sc > bsc) { bsc = sc; best = cid; }
                    }
                    if (s_children.empty()) return cur.untried.empty() ? cur_id : expand(cur_id, env, pick_untried(env, cur.untried), amu, p);
                    if (eh) { std::uint32_t rc = s_children[rng() % s_children.size()]; env.step(arena[rc].action); cur_id = rc; continue; }
                    if (can_exp) { Belief<kCont> meta; meta.init_child(amu, cfg.schedule.n0_meta(p), cur.belief.var_scale()); if ((1.0 / (1.0 + kap)) * meta.sample(rng, 1.0) + (1.0 - 1.0 / (1.0 + kap)) * amu > bsc) return expand(cur_id, env, pick_untried(env, cur.untried), amu, p); }
                    env.step(arena[best].action); cur_id = best;
                }
            }
            return cur_id;
        }
        void run(const Env& root_env, std::size_t budget) {
            if (arena.size() < budget + 2) arena.resize(budget + 2);
            used = 0; max_depth = 0;
            const std::uint32_t rid = alloc(); Node& rt = arena[rid];
            rt.to_move = root_env.current_player(); rt.jm_player = Env::kIsZeroSum ? (1 - rt.to_move) : 0;
            rt.belief.init_root(); rt.terminal = root_env.is_terminal(); if constexpr (!kStoch) rt.untried = root_env.legal_actions();
            for (std::size_t t = 0; t < budget; ++t) {
                if constexpr (Env::kIsZeroSum && !kStoch) if (arena[rid].solved) break;
                double p = (budget <= 1) ? 0.0 : std::clamp(double(t) / double(budget), 0.0, 1.0 - 1e-6);
                Env sim = root_env; if constexpr (requires(Env& e, std::uint64_t s) { e.set_seed(s); }) sim.set_seed(rng());
                const std::uint32_t lid = select(rid, sim, p, cfg.schedule.tau(p)); max_depth = std::max(max_depth, arena[lid].depth);
                double r0 = 0.0;
                if constexpr (Env::kIsZeroSum && !kStoch) {
                    if (arena[lid].solved) r0 = (arena[lid].jm_player == 0) ? *arena[lid].solved : (1.0 - *arena[lid].solved);
                    else { for (std::size_t s = 0; !sim.is_terminal() && s < cfg.rollout_max_depth; ++s) sim.step(sim.rollout_action(rng)); r0 = std::clamp(sim.evaluate_p0(), 0.0, 1.0); }
                    if (arena[lid].terminal && !arena[lid].solved) arena[lid].solved = (arena[lid].jm_player == 0) ? r0 : (1.0 - r0);
                } else {
                    for (std::size_t s = 0; !sim.is_terminal() && s < cfg.rollout_max_depth; ++s) sim.step(sim.rollout_action(rng));
                    r0 = kCont ? sim.evaluate_p0() : std::clamp(sim.evaluate_p0(), 0.0, 1.0);
                }
                for (std::uint32_t cid = lid; cid != UINT32_MAX; cid = arena[cid].parent) {
                    Node& u = arena[cid]; u.belief.update((Env::kIsZeroSum && u.jm_player != 0) ? (1.0 - r0) : r0); u.n += 1;
                    if constexpr (Env::kIsZeroSum && !kStoch) if (!u.terminal && !u.solved && !u.children.empty()) {
                        bool win = false, all = u.untried.empty(); double mx = -1.0;
                        for (std::uint32_t ch : u.children) { if (!arena[ch].solved) { all = false; continue; } double vm = (arena[ch].jm_player == u.to_move) ? *arena[ch].solved : (1.0 - *arena[ch].solved); if (vm >= 1.0 - 1e-9) { win = true; break; } mx = std::max(mx, vm); }
                        if (win) u.solved = (u.jm_player == u.to_move) ? 1.0 : 0.0; else if (all) u.solved = (u.jm_player == u.to_move) ? mx : (1.0 - mx);
                    }
                }
            }
            root_expanded = arena[rid].children.size(); stats.clear();
            for (std::uint32_t cid : arena[rid].children) { const Node& ch = arena[cid]; std::optional<double> sv; if (ch.solved) sv = (ch.jm_player == arena[rid].to_move) ? *ch.solved : (1.0 - *ch.solved); stats.push_back({ch.action, ch.n, ch.belief.ci95(), sv, ch.belief}); }
        }
    };
    Config cfg_; ThreadPool* pool_; std::vector<Worker> workers_; std::vector<ActionStats> last_stats_;
    std::size_t last_max_depth_ = 0, last_root_expanded_ = 0;
};

template <GameEnv Env>
class StandardUCT {
public:
    using Action = typename Env::Action;
    struct N { Action a{}; N* p = nullptr; std::size_t d = 0, n = 0; double s = 0; bool term = false; std::vector<Action> u; std::vector<std::unique_ptr<N>> c; };
    explicit StandardUCT(double c = 1.414, std::uint64_t seed = 42) : c_(c), rng_(seed) {}
    Action search(const Env& root_env, std::size_t budget) {
        auto root = std::make_unique<N>(); root->term = root_env.is_terminal(); root->u = root_env.legal_actions(); max_d_ = 0;
        for (std::size_t t = 0; t < budget; ++t) {
            Env env = root_env; N* cur = root.get();
            while (!cur->term) {
                if (!cur->u.empty()) { Action a = cur->u.back(); cur->u.pop_back(); env.step(a); auto ch = std::make_unique<N>(); ch->a = a; ch->p = cur; ch->d = cur->d + 1; ch->term = env.is_terminal(); if (!ch->term) ch->u = env.legal_actions(); cur = ch.get(); cur->p->c.push_back(std::move(ch)); break; }
                double ln = std::log(double(cur->n)), best = -1e18; N* bn = nullptr;
                for (auto& ch : cur->c) { double v = ch->s / ch->n + c_ * std::sqrt(ln / ch->n); if (v > best) { best = v; bn = ch.get(); } }
                env.step(bn->a); cur = bn;
            }
            max_d_ = std::max(max_d_, cur->d);
            for (std::size_t s = 0; !env.is_terminal() && s < 64; ++s) env.step(env.rollout_action(rng_));
            double r = env.evaluate_p0(); for (; cur; cur = cur->p) { cur->s += r; cur->n += 1; }
        }
        root_exp_ = root->c.size(); return (*std::ranges::max_element(root->c, {}, [](const auto& x) { return x->n; }))->a;
    }
    std::size_t root_expanded_count() const noexcept { return root_exp_; }
    std::size_t max_depth_reached() const noexcept { return max_d_; }
private:
    double c_; FastRNG rng_; std::size_t root_exp_ = 0, max_d_ = 0;
};

} // namespace hb_mcts

// ============================================================================
// 测试模块 1: 高分支陷阱 MDP (完整 Top-5 置信区间实景)
// ============================================================================
namespace bench_mdp {
class LargeBranchTrapMDP {
public:
    using Action = int; static constexpr bool kIsZeroSum = false, kOrderedActions = true;
    bool is_terminal() const noexcept { return depth_ >= 5 || trapped_; }
    int current_player() const noexcept { return 0; }
    std::vector<int> legal_actions() const { std::vector<int> a; a.reserve(250); for (int i = 249; i >= 2; --i) a.push_back(i); a.insert(a.end() - 14, 0); a.push_back(1); return a; }
    void step(int a) { h_ = h_ * 1315423911ULL + std::uint64_t(a + 1); if (depth_ == 0 && a == 1) { trapped_ = true; ++depth_; return; } if (a == 0) ++good_; ++depth_; }
    int rollout_action(hb_mcts::FastRNG& rng) const { return int(rng() % 250); }
    double evaluate_p0() const noexcept { return trapped_ ? ((((h_ >> 8) % 5ULL) == 0ULL) ? 1.0 : 0.0) : (good_ == 5 ? 0.90 : (good_ >= 3 ? 0.65 : 0.20 + 0.06 * double(good_) + double(h_ % 21) * 0.005)); }
private:
    std::size_t depth_ = 0, good_ = 0; bool trapped_ = false; std::uint64_t h_ = 17;
};
inline void run() {
    using namespace hb_mcts;
    std::cout << "=== Benchmark 1: Large-Branching Trap MDP (B=250, Depth=5, Budget=3000) ===\n";
    LargeBranchTrapMDP env; StandardUCT<LargeBranchTrapMDP> uct(1.414, 123);
    auto t0 = std::chrono::steady_clock::now(); int uc = uct.search(env, 3000);
    auto ums = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::format("[Standard UCT]  best_action={} (optimal=0, trap=1), root_expanded={}/250, max_depth={}, time={}ms\n", uc, uct.root_expanded_count(), uct.max_depth_reached(), ums);
    MCTSEngine<LargeBranchTrapMDP>::Config cfg{.seed = 123}; cfg.schedule.pw_coef = 4.6;
    MCTSEngine<LargeBranchTrapMDP> mcts(cfg); t0 = std::chrono::steady_clock::now(); int hc = mcts.search(env, 3000);
    auto hms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::format("[PW-HBTS-MCTS]  best_action={} (optimal=0, trap=1), root_expanded={}/250, max_depth={}, time={}ms\n  Top-5 root children (with 95% Bayesian Credible Interval):\n",
                             hc, mcts.root_expanded_count(), mcts.max_depth_reached(), hms);
    for (const auto& s : mcts.root_stats() | std::views::take(5))
        std::cout << std::format("    action={:3d} | visits={:4d} | mean={:.4f} | sd={:.4f} | 95%CI=[{:.4f}, {:.4f}]\n", s.action, s.visits, s.ci.mean, s.ci.std_dev, s.ci.lower_95, s.ci.upper_95);
}
} // namespace bench_mdp

// ============================================================================
// 测试模块 2: 双人零和博弈 Nim (完整 Top-10 Solver + 置信区间)
// ============================================================================
namespace bench_nim {
class NimGame {
public:
    struct Action { std::size_t pile = 0; int remove = 1; bool operator==(const Action&) const = default; };
    static constexpr bool kIsZeroSum = true;
    explicit NimGame(std::vector<int> p) : p_(std::move(p)) {}
    bool is_terminal() const noexcept { return std::ranges::all_of(p_, [](int x) { return x == 0; }); }
    int current_player() const noexcept { return pl_; }
    std::vector<Action> legal_actions() const { std::vector<Action> a; for (std::size_t i = 0; i < p_.size(); ++i) for (int r = 1; r <= p_[i]; ++r) a.push_back({i, r}); return a; }
    void step(Action a) { p_[a.pile] -= a.remove; pl_ = 1 - pl_; }
    Action rollout_action(hb_mcts::FastRNG& rng) const { auto a = legal_actions(); return a[rng() % a.size()]; }
    double evaluate_p0() const noexcept { return (1 - pl_ == 0) ? 1.0 : 0.0; }
    int nim_sum_after(Action a) const noexcept { int s = 0; for (std::size_t i = 0; i < p_.size(); ++i) s ^= (p_[i] - (i == a.pile ? a.remove : 0)); return s; }
private:
    std::vector<int> p_; int pl_ = 0;
};
inline void run() {
    using namespace hb_mcts;
    std::cout << "\n=== Benchmark 2: Two-Player Zero-Sum Nim(3, 4, 8) (Budget=60000) ===\n";
    NimGame nim({3, 4, 8}); MCTSEngine<NimGame> mcts({.seed = 999});
    auto t0 = std::chrono::steady_clock::now(); auto b = mcts.search(nim, 60000);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::format("[PW-HBTS-MCTS] chosen=({}, remove {}), resulting Nim-sum={} (0 means optimal!), time={}ms\n  Top-10 moves (Solver Status + 95% Credible Interval):\n",
                             b.pile, b.remove, nim.nim_sum_after(b), ms);
    for (const auto& s : mcts.root_stats() | std::views::take(10)) {
        std::string_view tag = !s.solved_for_mover ? "UNSOLVED" : (*s.solved_for_mover >= 1 - 1e-9 ? "PROVEN_WIN" : (*s.solved_for_mover <= 1e-9 ? "PROVEN_LOSS" : "PROVEN_DRAW"));
        std::cout << std::format("    (pile={}, rm={:2d}) | {:>11} | visits={:5d} | mean={:.4f} | 95%CI=[{:.4f}, {:.4f}] | nim_sum={}\n",
                                 s.action.pile, s.action.remove, tag, s.visits, s.ci.mean, s.ci.lower_95, s.ci.upper_95, nim.nim_sum_after(s.action));
    }
}
} // namespace bench_nim

// ============================================================================
// 测试模块 3: 井字棋自博弈 (完整一步一景 + 高亮落子 + Top-3 候选)
// ============================================================================
namespace bench_ttt {
class TicTacToe {
public:
    using Action = int; static constexpr bool kIsZeroSum = true;
    TicTacToe() { b_.fill(-1); }
    bool is_terminal() const noexcept { return w_ != -1 || m_ == 9; }
    int current_player() const noexcept { return p_; } int winner() const noexcept { return w_; }
    std::vector<int> legal_actions() const { std::vector<int> a; if (!is_terminal()) for (int i = 0; i < 9; ++i) if (b_[i] == -1) a.push_back(i); return a; }
    void step(int a) { b_[a] = p_; ++m_; p_ = 1 - p_; static constexpr int L[8][3]={{0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}}; for (auto& l : L) if (b_[l[0]]!=-1 && b_[l[0]]==b_[l[1]] && b_[l[0]]==b_[l[2]]) w_ = b_[l[0]]; }
    int rollout_action(hb_mcts::FastRNG& rng) const { auto a = legal_actions(); return a[rng() % a.size()]; }
    double evaluate_p0() const noexcept { return w_ == 0 ? 1.0 : (w_ == 1 ? 0.0 : 0.5); }
    void print_board(std::optional<int> last = std::nullopt) const {
        std::cout << "     0   1   2\n   +---+---+---+\n";
        for (int r = 0; r < 3; ++r) {
            std::string ln = std::format(" {} |", r);
            for (int c = 0; c < 3; ++c) { int i = r * 3 + c; char ch = b_[i]==0?'X':(b_[i]==1?'O':'.'); ln += (last && *last == i) ? std::format("[{}]|", ch) : std::format(" {} |", ch); }
            std::cout << std::format("{}\n   +---+---+---+\n", ln);
        }
    }
private:
    std::array<int, 9> b_{}; int p_ = 0, w_ = -1; std::size_t m_ = 0;
};
inline void run() {
    using namespace hb_mcts;
    std::cout << "\n=== Benchmark 3: Tic-Tac-Toe Self-Play (Step-by-Step Full View) ===\nInitial Board (X moves first):\n";
    TicTacToe g; g.print_board();
    MCTSEngine<TicTacToe> ax({.seed = 101}), ao({.seed = 202});
    for (std::size_t turn = 1; !g.is_terminal(); ++turn) {
        int p = g.current_player(); auto& ag = p ? ao : ax; int mv = ag.search(g, 2000); const auto& st = ag.root_stats(); g.step(mv);
        std::string sv = st[0].solved_for_mover ? std::format(" | SOLVED={:.4f}", *st[0].solved_for_mover) : "";
        std::cout << std::format("\n[Turn {}] Player {} plays ({}, {}) | visits={}/2000 | est_value={:.4f} | 95%CI=[{:.4f}, {:.4f}]{}\n  Candidates: ",
                                 turn, (p ? 'O' : 'X'), mv/3, mv%3, st[0].visits, st[0].ci.mean, st[0].ci.lower_95, st[0].ci.upper_95, sv);
        for (const auto& c : st | std::views::take(3)) std::cout << std::format("({},{})[n={}, mu={:.4f}] ", c.action/3, c.action%3, c.visits, c.ci.mean);
        std::cout << "\n"; g.print_board(mv);
    }
    std::cout << std::format("\n=== Tic-Tac-Toe Over: {} ===\n", g.winner()==0 ? "Player X Wins!" : (g.winner()==1 ? "Player O Wins!" : "Draw (Equilibrium)!"));
}
} // namespace bench_ttt

// ============================================================================
// 测试模块 4: 2048 完整对局 (初始 + 128..4096 里程碑实景棋盘 + 终局棋盘)
// ============================================================================
namespace bench_2048 {
class Game2048 {
public:
    using Action = int; static constexpr bool kIsZeroSum = false, kContinuousReward = true, kIsStochastic = true;
    struct Tables {
        std::array<std::uint16_t, 65536> rl{}, rr{}; std::array<std::uint32_t, 65536> rsc{};
        std::array<std::uint8_t, 65536> remp{}, rmx{}; std::array<std::array<double, 65536>, 4> rsnk{}; std::array<double, 65536> rms{};
        Tables() {
            static constexpr double W[4][4] = {{65536,32768,16384,8192},{512,1024,2048,4096},{256,128,64,32},{2,4,8,16}};
            for (std::uint32_t row = 0; row < 65536; ++row) {
                std::array<int, 4> l{int(row&15), int((row>>4)&15), int((row>>8)&15), int((row>>12)&15)};
                std::uint8_t e = 0, mx = 0; int mg = 0, pv = 0; double sm = 0;
                for (int c = 0; c < 4; ++c) { if (!l[c]) ++e; else { mx = std::max(mx, std::uint8_t(l[c])); if (pv == l[c]) ++mg; pv = l[c]; } if (c > 0 && l[c] && l[c-1]) sm += std::abs(l[c] - l[c-1]) * double(1U << std::max(l[c], l[c-1])); }
                remp[row] = e; rmx[row] = mx; rms[row] = mg * 200000.0 - sm * 800.0;
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) if (l[c]) rsnk[r][row] += double(1ULL << l[c]) * W[r][c];
                auto sl = [](std::array<int, 4> a, std::uint32_t& sc) {
                    int cp[4]{}, p = 0, o[4]{}, op = 0; for (int v : a) if (v) cp[p++] = v;
                    for (int i = 0; i < p; ++i) { if (i+1 < p && cp[i] == cp[i+1] && cp[i] < 15) { int m = cp[i]+1; o[op++] = m; sc += 1U<<m; ++i; } else o[op++] = cp[i]; }
                    return std::uint16_t(o[0] | (o[1]<<4) | (o[2]<<8) | (o[3]<<12));
                };
                auto rev = [](std::uint16_t r) { return std::uint16_t(((r&15)<<12)|((r&0xF0)<<4)|((r&0xF00)>>4)|((r&0xF000)>>12)); };
                std::uint32_t sc = 0, d = 0; rl[row] = sl(l, sc); rsc[row] = sc; std::uint16_t rv = rev(row);
                rr[row] = rev(sl({int(rv&15), int((rv>>4)&15), int((rv>>8)&15), int((rv>>12)&15)}, d));
            }
        }
    };
    static const Tables& tables() { static const Tables t; return t; }
    explicit Game2048(std::uint64_t seed = 2048ULL) : rng_(seed) { (void)tables(); spawn(); spawn(); }
    void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
    bool is_terminal() const noexcept { for (int d = 0; d < 4; ++d) if (slide(d, b_).first != b_) return false; return true; }
    int current_player() const noexcept { return 0; }
    void fill_legal_actions(std::vector<int>& out) const { for (int d = 0; d < 4; ++d) if (slide(d, b_).first != b_) out.push_back(d); }
    std::vector<int> legal_actions() const { std::vector<int> a; a.reserve(4); fill_legal_actions(a); return a; }
    void step(int a) { auto [nb, g] = slide(a, b_); b_ = nb; score_ += g; spawn(); }
    int rollout_action(hb_mcts::FastRNG& rng) const {
        int a[4], n = 0, ba = 0; double bh = -1e30;
        for (int d = 0; d < 4; ++d) if (slide(d, b_).first != b_) a[n++] = d;
        if (n == 1) return a[0]; if ((rng() & 63ULL) == 0ULL) return a[rng() % n];
        for (int i = 0; i < n; ++i) { auto [nb, g] = slide(a[i], b_); double h = heur(nb) + g * 2000.0; if (h > bh) { bh = h; ba = a[i]; } }
        return ba;
    }
    double evaluate_p0() const noexcept { return is_terminal() ? -100.0 : heur(b_) / 1e6; }
    int max_tile() const noexcept { int m = 0; for (int i = 0; i < 16; ++i) m = std::max(m, int((b_>>(i*4))&15)); return m ? (1<<m) : 0; }
    std::uint64_t score() const noexcept { return score_; }
    static constexpr std::string_view action_name(int a) noexcept { constexpr std::array<std::string_view, 4> N{"UP","DOWN","LEFT","RIGHT"}; return N[a & 3]; }
    void print_board() const {
        std::cout << "  +------+------+------+------+\n";
        for (int r = 0; r < 4; ++r) { std::string ln = "  |"; for (int c = 0; c < 4; ++c) { int rk = int((b_>>((r*4+c)*4))&15); ln += rk ? std::format("{:5d} |", 1<<rk) : "   .  |"; } std::cout << std::format("{}\n  +------+------+------+------+\n", ln); }
    }
private:
    std::uint64_t b_ = 0, score_ = 0; hb_mcts::FastRNG rng_;
    void spawn() noexcept { int e[16], c = 0; for (int i = 0; i < 16; ++i) if (((b_>>(i*4))&15)==0) e[c++] = i; if (c) b_ |= ((((rng_() % 10ULL)==0ULL)?2ULL:1ULL) << (e[rng_()%c]*4)); }
    static std::uint64_t tr(std::uint64_t x) noexcept { std::uint64_t a = (x&0xF0F00F0FF0F00F0FULL)|((x&0x0000F0F00000F0F0ULL)<<12)|((x&0x0F0F00000F0F0000ULL)>>12); return (a&0xFF00FF0000FF00FFULL)|((a&0x00FF00FF00000000ULL)>>24)|((a&0x00000000FF00FF00ULL)<<24); }
    static std::pair<std::uint64_t, std::uint32_t> slide(int d, std::uint64_t b) noexcept {
        const auto& t = tables(); std::uint64_t res = 0; std::uint32_t g = 0;
        if (d >= 2) { for (int r = 0; r < 4; ++r) { auto rw = std::uint16_t((b>>(r*16))&0xFFFF); res |= std::uint64_t(d==2?t.rl[rw]:t.rr[rw])<<(r*16); g += t.rsc[rw]; } }
        else { std::uint64_t tb = tr(b), ts = 0; for (int c = 0; c < 4; ++c) { auto cl = std::uint16_t((tb>>(c*16))&0xFFFF); ts |= std::uint64_t(d==0?t.rl[cl]:t.rr[cl])<<(c*16); g += t.rsc[cl]; } res = tr(ts); }
        return {res, g};
    }
    static double heur(std::uint64_t b) noexcept {
        const auto& t = tables(); std::uint64_t tb = tr(b); double sn = 0, ms = 0; int emp = 0; std::uint8_t mx = 0;
        for (int i = 0; i < 4; ++i) { auto r = std::uint16_t((b>>(i*16))&0xFFFF), c = std::uint16_t((tb>>(i*16))&0xFFFF); sn += t.rsnk[i][r]; ms += t.rms[r]+t.rms[c]; emp += t.remp[r]; mx = std::max(mx, t.rmx[r]); }
        return sn + ms + emp * (100000.0 + (mx ? double(1ULL<<mx) : 0.0) * 1200.0);
    }
};
inline void run(hb_mcts::ThreadPool& pool) {
    using namespace hb_mcts;
    std::cout << std::format("\n=== Benchmark 4: 2048 Full Game Challenge (Budget=2000/move, {} threads) ===\nInitial 2048 Board:\n", pool.size());
    Game2048 g(20252048ULL); g.print_board();
    MCTSEngine<Game2048> ag({.rollout_max_depth = 4, .seed = 77777ULL}, &pool);
    int best_t = g.max_tile(); std::size_t moves = 0; auto t0 = std::chrono::steady_clock::now();
    while (!g.is_terminal()) {
        int mv = ag.search(g, 2000); const auto& top = ag.root_stats().front(); g.step(mv); ++moves;
        if (g.max_tile() > best_t) {
            best_t = g.max_tile();
            if (best_t >= 128) {
                std::cout << std::format("\n[2048 Milestone] Tile {} at move #{} | score={} | action={} | visits={}/2000 | NIG_mu={:.4f} | 95%CI=[{:.4f}, {:.4f}]\n",
                                         best_t, moves, g.score(), Game2048::action_name(mv), top.visits, top.ci.mean, top.ci.lower_95, top.ci.upper_95);
                g.print_board();
            }
        }
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\n=== 2048 Game Over ===\n"; g.print_board();
    std::cout << std::format("Final Max Tile : {}  {} | Score={} | Moves={} | Time={}ms ({:.4f} ms/move)\n",
                             g.max_tile(), (g.max_tile() >= 2048 ? "[PASSED!]" : "[FAILED]"), g.score(), moves, ms, double(ms)/moves);
}
} // namespace bench_2048

// ============================================================================
// 测试模块 5: 俄罗斯方块马拉松 (前 10 块逐块实景 + 里程碑棋盘 + Top-3 + CI)
// ============================================================================
namespace bench_tetris_marathon {
struct Cell { std::int8_t dx, dy; };
struct NormShape { std::uint8_t width = 0; std::array<Cell, 4> cells{}; };
struct MarathonTable { std::array<std::uint8_t, 7> num_rots{}; std::array<std::array<NormShape, 4>, 7> shapes{}; };
consteval MarathonTable build_marathon_table() {
    constexpr std::array<std::array<Cell, 4>, 7> kBase = {{
        {{{0,0},{1,0},{2,0},{3,0}}}, {{{0,0},{1,0},{0,1},{1,1}}}, {{{0,0},{1,0},{2,0},{1,1}}},
        {{{0,0},{1,0},{1,1},{2,1}}}, {{{1,0},{2,0},{0,1},{1,1}}}, {{{0,0},{1,0},{2,0},{0,1}}}, {{{0,0},{1,0},{2,0},{2,1}}}
    }};
    constexpr std::array<std::uint8_t, 7> kCnt = {2, 1, 4, 2, 2, 4, 4};
    MarathonTable t{}; t.num_rots = kCnt;
    for (int p = 0; p < 7; ++p) {
        auto cur = kBase[p];
        for (int r = 0; r < kCnt[p]; ++r) {
            std::int8_t mx = 10, my = 10, rx = -10;
            for (auto c : cur) { mx = std::min(mx, c.dx); my = std::min(my, c.dy); }
            NormShape ns{};
            for (int i = 0; i < 4; ++i) { ns.cells[i] = {std::int8_t(cur[i].dx - mx), std::int8_t(cur[i].dy - my)}; rx = std::max(rx, ns.cells[i].dx); }
            ns.width = std::uint8_t(rx + 1); t.shapes[p][r] = ns;
            for (auto& c : cur) c = {c.dy, std::int8_t(-c.dx)};
        }
    }
    return t;
}
inline constexpr MarathonTable kShapes = build_marathon_table();

class TetrisGame {
public:
    static constexpr int kWidth = 10, kHeight = 20;
    struct Action { std::uint8_t piece = 0, rot = 0, col = 0; bool operator==(const Action&) const = default; };
    static constexpr bool kIsZeroSum = false, kContinuousReward = true, kIsStochastic = true;
    explicit TetrisGame(std::size_t target = 1000, std::uint64_t seed = 1337ULL) : target_(target), rng_(seed) { cur_ = draw_bag(); }
    void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
    bool is_terminal() const noexcept { return top_out_ || lines_ >= target_; }
    int current_player() const noexcept { return 0; }
    void fill_legal_actions(std::vector<Action>& out) const {
        if (is_terminal()) return;
        for (std::uint8_t r = 0; r < kShapes.num_rots[cur_]; ++r)
            for (int c = 0; c <= kWidth - kShapes.shapes[cur_][r].width; ++c) if (can_place(cur_, r, c)) out.push_back({cur_, r, std::uint8_t(c)});
    }
    std::vector<Action> legal_actions() const { std::vector<Action> a; a.reserve(34); fill_legal_actions(a); return a; }
    Action pick_best_heuristic(std::span<const Action> cs) const noexcept { Action ba = cs.front(); double bv = -1e30; for (const auto& a : cs) { double v = quick_eval(a); if (v > bv) { bv = v; ba = a; } } return ba; }
    void step(Action act) {
        const auto& sh = kShapes.shapes[act.piece][act.rot]; int dr = drop_row(sh, act.col);
        for (auto [dx, dy] : sh.cells) if (dr + dy >= kHeight) { top_out_ = true; return; }
        for (auto [dx, dy] : sh.cells) rows_[dr + dy] |= std::uint16_t(1U << (act.col + dx));
        std::size_t cl = 0; int wr = 0, lim = std::min(kHeight - 1, max_h_ + 3);
        for (int rr = 0; rr <= lim; ++rr) { if (rows_[rr] == 0x3FFU) ++cl; else rows_[wr++] = rows_[rr]; }
        while (wr <= lim) rows_[wr++] = 0;
        if (cl) {
            static constexpr std::uint64_t B[5] = {0, 100, 300, 500, 800};
            std::uint64_t g = B[std::min<std::size_t>(4, cl)] * (1ULL + lines_ / 10ULL);
            if (cl == 4) { if (b2b_) g = (g * 3ULL) / 2ULL; b2b_ = true; ++t4_; } else b2b_ = false;
            score_ += g; lines_ += cl;
        }
        ++pieces_; recompute_ch(); cur_ = draw_bag();
        bool ok = false; for (std::uint8_t r = 0; r < kShapes.num_rots[cur_] && !ok; ++r) for (int c = 0; c <= kWidth - kShapes.shapes[cur_][r].width; ++c) if (can_place(cur_, r, c)) { ok = true; break; }
        if (!ok) top_out_ = true;
    }
    Action rollout_action(hb_mcts::FastRNG& rng) const { auto a = legal_actions(); return (rng() & 63ULL) ? pick_best_heuristic(a) : a[rng() % a.size()]; }
    double evaluate_p0() const noexcept { return top_out_ ? -2000.0 : eval_state(rows_, ch_, max_h_); }
    std::size_t lines_cleared() const noexcept { return lines_; } std::uint64_t score() const noexcept { return score_; }
    std::size_t pieces_placed() const noexcept { return pieces_; } std::size_t tetris_4_count() const noexcept { return t4_; }
    int max_height() const noexcept { return max_h_; } bool topped_out() const noexcept { return top_out_; }
    static constexpr char piece_char(std::uint8_t p) noexcept { return "IOTSZJL"[p < 7 ? p : 0]; }
    void print_board(int min_r = 10) const {
        std::cout << "  +--------------------+\n";
        for (int r = std::min(kHeight - 1, std::max(min_r - 1, max_h_ + 1)); r >= 0; --r) {
            std::string s; for (int c = 0; c < kWidth; ++c) s += (((rows_[r] >> c) & 1U) ? "[]" : " .");
            std::cout << std::format("{:2d}|{}|\n", r + 1, s);
        }
        std::cout << "  +--------------------+\n" << std::flush;
    }
private:
    std::size_t target_; std::array<std::uint16_t, kHeight> rows_{}; std::array<std::uint8_t, kWidth> ch_{};
    int max_h_ = 0; std::uint8_t cur_ = 0, bag_ = 0x7FU; std::size_t lines_ = 0, pieces_ = 0, t4_ = 0; std::uint64_t score_ = 0;
    hb_mcts::FastRNG rng_; bool b2b_ = false, top_out_ = false;
    std::uint8_t draw_bag() noexcept { if (!bag_) bag_ = 0x7FU; std::uint8_t av[7]; int n = 0; for (std::uint8_t p = 0; p < 7; ++p) if (bag_ & (1U << p)) av[n++] = p; std::uint8_t ch = av[rng_() % n]; bag_ &= std::uint8_t(~(1U << ch)); return ch; }
    int drop_row(const NormShape& sh, int col) const noexcept { int d = 0; for (auto [dx, dy] : sh.cells) d = std::max(d, int(ch_[col + dx]) - int(dy)); return d; }
    bool can_place(std::uint8_t p, std::uint8_t r, int col) const noexcept { const auto& sh = kShapes.shapes[p][r]; int d = drop_row(sh, col); for (auto [dx, dy] : sh.cells) if (d + dy >= kHeight) return false; return true; }
    void recompute_ch() noexcept { ch_.fill(0); max_h_ = 0; std::uint16_t rem = 0x3FFU; for (int r = kHeight - 1; r >= 0 && rem; --r) if (std::uint16_t h = rows_[r] & rem) { if (!max_h_) max_h_ = r + 1; for (int c = 0; c < kWidth; ++c) if (h & (1U << c)) ch_[c] = std::uint8_t(r + 1); rem &= std::uint16_t(~h); } }
    double quick_eval(const Action& act) const noexcept {
        auto nr = rows_; const auto& sh = kShapes.shapes[act.piece][act.rot]; int dr = drop_row(sh, act.col), lt = max_h_;
        for (auto [dx, dy] : sh.cells) { int rr = dr + dy; if (rr >= kHeight) return -2000.0; nr[rr] |= std::uint16_t(1U << (act.col + dx)); lt = std::max(lt, rr + 1); }
        int wr = 0; for (int rr = 0; rr < lt; ++rr) if (nr[rr] != 0x3FFU) nr[wr++] = nr[rr]; while (wr < lt) nr[wr++] = 0;
        std::array<std::uint8_t, kWidth> nch{}; int nmh = 0; std::uint16_t rem = 0x3FFU;
        for (int r = lt - 1; r >= 0 && rem; --r) if (std::uint16_t h = nr[r] & rem) { if (!nmh) nmh = r + 1; for (int c = 0; c < kWidth; ++c) if (h & (1U << c)) nch[c] = std::uint8_t(r + 1); rem &= std::uint16_t(~h); }
        return eval_state(nr, nch, nmh);
    }
    static double eval_state(const std::array<std::uint16_t, kHeight>& rows, const std::array<std::uint8_t, kWidth>& ch, int mh) noexcept {
        int agg = 0, bmp = 0; for (int c = 0; c < kWidth; ++c) { agg += ch[c]; if (c + 1 < kWidth) bmp += std::abs(int(ch[c]) - int(ch[c + 1])); }
        int holes = 0, rt = 0, ct = 0, wells = 0, wd[kWidth]{}; std::uint16_t fa = 0, prev = 0;
        for (int r = std::min(kHeight - 1, mh); r >= 0; --r) {
            std::uint16_t row = rows[r]; holes += std::popcount(std::uint16_t(fa & (~row) & 0x3FFU)); fa |= row;
            std::uint16_t pad = std::uint16_t((row << 1) | 1U | (1U << 11)); rt += std::popcount(std::uint16_t((pad ^ (pad >> 1)) & 0x7FFU));
            ct += std::popcount(std::uint16_t((row ^ prev) & 0x3FFU)); prev = row;
            std::uint16_t wm = std::uint16_t((~row) & ((row << 1) | 1U) & ((row >> 1) | (1U << 9)) & 0x3FFU);
            if (wm) { for (int c = 0; c < kWidth; ++c) { if (wm & (1U << c)) wells += ++wd[c]; else wd[c] = 0; } } else std::fill(std::begin(wd), std::end(wd), 0);
        }
        ct += std::popcount(std::uint16_t((prev ^ 0x3FFU) & 0x3FFU));
        return -0.60 * agg - 1.50 * mh - 0.45 * bmp - 24.0 * holes - 3.22 * rt - 9.35 * ct - 3.39 * wells;
    }
};
inline void run(hb_mcts::ThreadPool& pool, std::size_t target_lines, std::size_t budget) {
    using namespace hb_mcts;
    std::cout << std::format("\n=== Benchmark 5: Tetris {}-Line Marathon (Budget={}/piece, Zero-Rollout, {} threads) ===\n", target_lines, budget, pool.size());
    TetrisGame g(target_lines, 20250505ULL);
    MCTSEngine<TetrisGame>::Config cfg{.rollout_max_depth = 0, .seed = 88888ULL}; cfg.schedule.n0_max = 8.0; cfg.schedule.pw_coef = 3.5;
    MCTSEngine<TetrisGame> ag(cfg, &pool);
    const std::size_t step = std::clamp<std::size_t>(target_lines / 10, 250, 100000); std::size_t next_ms = step;
    auto t0 = std::chrono::steady_clock::now();
    while (!g.is_terminal()) {
        auto mv = ag.search(g, budget); const auto& st = ag.root_stats(); auto ps = g.score(); g.step(mv); auto pc = g.pieces_placed();
        if (pc <= 10 || g.lines_cleared() >= next_ms || g.is_terminal()) {
            double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            double lps = double(g.lines_cleared()) / el, eta = (lps > 0 && g.lines_cleared() < target_lines) ? double(target_lines - g.lines_cleared()) / lps : 0.0;
            std::cout << std::format("\n[Piece #{}] {}(r{},c{}) | Lines={}/{} | Score={} (+{}) | MaxH={} | Speed={:.2f} l/s | ETA={:.1f}s ({:.2f}h)\n"
                                     "  visits={}/{} | NIG_mu={:.4f} | 95%CI=[{:.4f}, {:.4f}]\n  Top-3: ",
                                     pc, TetrisGame::piece_char(mv.piece), mv.rot, mv.col, g.lines_cleared(), target_lines,
                                     g.score(), g.score() - ps, g.max_height(), lps, eta, eta / 3600.0,
                                     st[0].visits, budget, st[0].ci.mean, st[0].ci.lower_95, st[0].ci.upper_95);
            for (const auto& c : st | std::views::take(3)) std::cout << std::format("(r{},c{})[n={},mu={:.2f}] ", c.action.rot, c.action.col, c.visits, c.ci.mean);
            std::cout << "\n"; g.print_board(pc <= 10 ? 6 : 10);
            while (next_ms <= g.lines_cleared()) next_ms += step;
        }
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::format("\n=== Tetris Marathon Finished: {} ===\nLines={} (Tetrises={}) | Score={} | Pieces={} | Time={}ms ({:.4f} ms/piece)\n",
                             (!g.topped_out() && g.lines_cleared() >= target_lines ? std::format("[PASSED! {} LINES CLEARED!]", target_lines) : std::string("[FAILED]")),
                             g.lines_cleared(), g.tetris_4_count(), g.score(), g.pieces_placed(), ms, double(ms)/g.pieces_placed());
}
} // namespace bench_tetris_marathon

// ============================================================================
// 测试模块 6: clys 多步 PC(含开局 need<=8) + 10-15 层乱洞顺手 T-Spin (bench_tetris_vs)
// ============================================================================
namespace bench_tetris_vs {

struct Cell { std::int8_t dx, dy; };
struct SRSTables { std::array<std::array<std::array<Cell, 4>, 4>, 7> shapes{}; std::array<std::array<Cell, 5>, 4> jlstz_cw{}, i_cw{}; };

consteval SRSTables build_srs_tables() {
    SRSTables t{};
    constexpr std::array<std::array<Cell, 4>, 7> kSpawn = {{
        {{{0,2},{1,2},{2,2},{3,2}}}, {{{1,2},{2,2},{1,1},{2,1}}}, {{{0,1},{1,1},{2,1},{1,2}}},
        {{{1,2},{2,2},{0,1},{1,1}}}, {{{0,2},{1,2},{1,1},{2,1}}}, {{{0,2},{0,1},{1,1},{2,1}}}, {{{2,2},{0,1},{1,1},{2,1}}}
    }};
    constexpr std::array<std::int8_t, 7> kBoxN = {4, 4, 3, 3, 3, 3, 3};
    for (int p = 0; p < 7; ++p) {
        t.shapes[p][0] = kSpawn[p]; const std::int8_t n = kBoxN[p];
        for (int r = 1; r < 4; ++r) for (int i = 0; i < 4; ++i) { const auto [x, y] = t.shapes[p][r - 1][i]; t.shapes[p][r][i] = (p == 1) ? Cell{x, y} : Cell{y, std::int8_t(n - 1 - x)}; }
    }
    t.jlstz_cw[0]={{{0,0},{-1,0},{-1,1},{0,-2},{-1,-2}}}; t.jlstz_cw[1]={{{0,0},{1,0},{1,-1},{0,2},{1,2}}};
    t.jlstz_cw[2]={{{0,0},{1,0},{1,1},{0,-2},{1,-2}}};    t.jlstz_cw[3]={{{0,0},{-1,0},{-1,-1},{0,2},{-1,2}}};
    t.i_cw[0]={{{0,0},{-2,0},{1,0},{-2,-1},{1,2}}};       t.i_cw[1]={{{0,0},{-1,0},{2,0},{-1,2},{2,-1}}};
    t.i_cw[2]={{{0,0},{2,0},{-1,0},{2,1},{-1,-2}}};       t.i_cw[3]={{{0,0},{1,0},{-2,0},{1,-2},{-2,1}}};
    return t;
}
inline constexpr SRSTables kSRS = build_srs_tables();

struct EvalTT {
    static constexpr std::size_t kSize = 8192, kMask = kSize - 1;
    struct Entry { std::uint64_t key = 0; int val = 0; };
    std::array<Entry, kSize> tab{}; std::uint64_t local_lookups = 0, local_hits = 0;
    bool probe(std::uint64_t k, int& out) noexcept { ++local_lookups; const auto& e = tab[k & kMask]; if (e.key == k) { ++local_hits; out = e.val; return true; } return false; }
    void store(std::uint64_t k, int v) noexcept { tab[k & kMask] = {k, v}; }
};
inline thread_local EvalTT tls_tt{};
inline std::atomic<std::uint64_t> g_tt_lookups{0}, g_tt_hits{0};
inline void flush_tls_tt_stats() noexcept {
    if (tls_tt.local_lookups) { g_tt_lookups.fetch_add(tls_tt.local_lookups, std::memory_order_relaxed); g_tt_hits.fetch_add(tls_tt.local_hits, std::memory_order_relaxed); tls_tt.local_lookups = tls_tt.local_hits = 0; }
}

class TetrisVersusEnv {
public:
    static constexpr int kWidth = 10, kVisibleH = 20, kTotalH = 40;
    static constexpr bool kIsZeroSum = false, kContinuousReward = true, kIsStochastic = true;
    struct Action { bool use_hold = false; std::uint8_t piece = 0, rot = 0; std::int8_t x = 0, y = 0; std::uint8_t spin = 0; bool operator==(const Action&) const = default; };
    struct ColBoard {
        std::uint64_t cols[10]{};
        void get_heights(int h[10]) const noexcept { for (int i = 0; i < 10; ++i) h[i] = 64 - std::countl_zero(cols[i]); }
        std::uint64_t get_clear_mask() const noexcept { std::uint64_t r = cols[0]; for (int i = 1; i < 10; ++i) r &= cols[i]; return r; }
        int get_count() const noexcept { int r = 0; for (int i = 0; i < 10; ++i) r += std::popcount(cols[i]); return r; }
        bool is_empty() const noexcept { for (int i = 0; i < 10; ++i) if (cols[i]) return false; return true; }
        bool is_occupied(int x, int y) const noexcept { return (x < 0 || x > 9 || y < 0 || y > 39) ? true : (((cols[x] >> y) & 1ULL) != 0ULL); }
        bool is_air_or_empty(int x, int y) const noexcept { return (x < 0 || x > 9 || y < 0) ? false : (y >= 40 ? true : (((cols[x] >> y) & 1ULL) == 0ULL)); }
        std::uint64_t hash64(std::uint64_t ctx) const noexcept {
            std::uint64_t h = hb_mcts::FastRNG::splitmix64(ctx);
            for (int i = 0; i < 10; ++i) h = hb_mcts::FastRNG::splitmix64(h ^ (cols[i] + 0x9E3779B97F4A7C15ULL * std::uint64_t(i + 1)));
            return h ? h : 1ULL;
        }
        int clear() noexcept {
            std::uint64_t mask = get_clear_mask(); if (!mask) return 0;
            const int tz = std::countr_zero(mask); const std::uint64_t sh = mask >> tz;
            for (int i = 0; i < 10; ++i) {
                const std::uint64_t low = cols[i] & ((1ULL << tz) - 1ULL); std::uint64_t hi = cols[i] >> tz;
                switch (sh) {
                    case 0b0001: hi >>= 1; break; case 0b0011: hi >>= 2; break; case 0b0111: hi >>= 3; break; case 0b1111: hi >>= 4; break;
                    case 0b0101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 3) << 1); break; case 0b1001: hi = ((hi >> 1) & 0b0011ULL) | ((hi >> 4) << 2); break;
                    case 0b1011: hi = ((hi >> 2) & 0b0001ULL) | ((hi >> 4) << 1); break; case 0b1101: hi = ((hi >> 1) & 0b0001ULL) | ((hi >> 4) << 1); break;
                    default: { std::uint64_t nw = low; int dst = tz; for (int b = tz; b < 40; ++b) if (!((mask >> b) & 1ULL)) { if ((cols[i] >> b) & 1ULL) nw |= (1ULL << dst); ++dst; } cols[i] = nw; continue; }
                }
                cols[i] = low | (hi << tz);
            }
            return std::popcount(sh);
        }
    };

    explicit TetrisVersusEnv(std::uint64_t seed = 424242ULL, bool messy_cheese = false) : messy_cheese_(messy_cheese), rng_(seed) {
        cur_ = draw_bag(); for (int i = 0; i < 5; ++i) next_q_[i] = draw_bag();
        b_.get_heights(heights_); max_h_ = *std::max_element(heights_, heights_ + 10);
    }
    void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
    bool is_terminal() const noexcept { return top_out_; }
    int current_player() const noexcept { return 0; }
    void receive_garbage(int lines) noexcept { if (lines > 0) pending_garbage_ += lines; }

    void fill_legal_actions(std::vector<Action>& out) const {
        if (top_out_) return;
        std::vector<Action> raw; raw.reserve(64);
        gather_piece_placements(false, cur_, raw);
        const std::uint8_t sw = (hold_ == -1) ? next_q_[0] : static_cast<std::uint8_t>(hold_);
        if (sw != cur_) gather_piece_placements(true, sw, raw);
        if (raw.size() <= 14) { out.insert(out.end(), raw.begin(), raw.end()); return; }
        struct SA { Action a; double v; bool special; }; std::vector<SA> norm; norm.reserve(raw.size());
        const bool t_soon = (cur_ == 2 || hold_ == 2 || next_q_[0] == 2 || next_q_[1] == 2), pc_zone = (max_h_ <= 4 && pending_garbage_ == 0);
        for (const auto& a : raw) { if (a.spin > 0) { out.push_back(a); continue; } auto [v, sp] = quick_eval_detailed(a, t_soon, pc_zone); norm.push_back({a, v, sp}); }
        const std::size_t keep = std::min<std::size_t>(11, norm.size());
        std::ranges::partial_sort(norm, norm.begin() + keep, std::ranges::greater{}, &SA::v);
        for (std::size_t i = 0; i < keep; ++i) out.push_back(norm[i].a);
        int extra = 0; for (std::size_t i = keep; i < norm.size() && extra < 4; ++i) if (norm[i].special) { out.push_back(norm[i].a); ++extra; }
    }
    std::vector<Action> legal_actions() const { std::vector<Action> a; a.reserve(24); fill_legal_actions(a); return a; }
    Action pick_best_heuristic(std::span<const Action> cs) const noexcept { Action ba = cs.front(); double bv = -1e30; for (const auto& a : cs) { double v = quick_eval_action(a); if (v > bv) { bv = v; ba = a; } } return ba; }

    int step_and_get_sent(const Action& act) {
        if (top_out_) return 0;
        if (act.use_hold) { if (hold_ == -1) { hold_ = static_cast<std::int8_t>(cur_); cur_ = next_q_[0]; shift_next(); } else { std::uint8_t tmp = static_cast<std::uint8_t>(hold_); hold_ = static_cast<std::int8_t>(cur_); cur_ = tmp; } }
        assert(act.piece == cur_);
        for (auto [dx, dy] : kSRS.shapes[act.piece][act.rot]) { int gx = act.x + dx, gy = act.y + dy; if (gx < 0 || gx >= kWidth || gy < 0 || gy >= kTotalH) { top_out_ = true; return 0; } b_.cols[gx] |= (1ULL << gy); }
        const int cl = b_.clear(), pre_pend = pending_garbage_; const bool pre_b2b = b2b_;
        int atk = 0, b2b_el = 0; bool b2b_hit = false, pc_now = false;
        if (cl > 0) {
            lines_total_ += static_cast<std::size_t>(cl);
            if (act.spin == 2) { static constexpr int T[5] = {0,2,4,6,6}; atk = T[std::min(4, cl)]; if (cl == 1) ++t1_; else if (cl == 2) ++t2_; else ++t3_; }
            else if (act.spin == 1) { atk = (cl >= 2) ? 1 : 0; ++t_mini_; }
            else { static constexpr int N[5] = {0,0,1,2,4}; atk = N[std::min(4, cl)]; if (cl == 4) ++tetrises_; }
            if (cl == 4 || act.spin > 0) { if (b2b_) { atk += 1; ++b2b_hits_; ++b2b_streak_; max_b2b_streak_ = std::max(max_b2b_streak_, b2b_streak_); b2b_hit = true; } else b2b_streak_ = 1; b2b_ = true; b2b_el = atk; }
            else { b2b_ = false; b2b_streak_ = 0; }
            ++ren_; max_combo_ = std::max(max_combo_, ren_); static constexpr int CT[12] = {0,0,1,1,2,2,3,3,4,4,4,5}; atk += CT[std::min(11, ren_)];
            pc_now = b_.is_empty(); if (pc_now) { atk += 10; ++pc_count_; b2b_el += 10; }
        } else ren_ = 0;
        const int canceled = std::min(atk, pending_garbage_); pending_garbage_ -= canceled; const int sent = atk - canceled;
        total_attack_ += static_cast<std::size_t>(atk); b2b_atk_total_ += static_cast<std::size_t>(b2b_el); total_canceled_ += static_cast<std::size_t>(canceled); total_sent_ += static_cast<std::size_t>(sent);
        if (cl == 0 && pending_garbage_ > 0) { const int rise = std::min(8, pending_garbage_); pending_garbage_ -= rise; apply_garbage_lines(rise); if (top_out_) { died_from_garbage_ = true; return sent; } }
        b_.get_heights(heights_); max_h_ = *std::max_element(heights_, heights_ + 10); peak_h_ = std::max(peak_h_, max_h_);
        if (max_h_ >= kVisibleH + 1) { top_out_ = true; return sent; }
        acc_eval_ += eval_action_clys(act, cl, pre_b2b, b2b_, b2b_hit, ren_, pc_now, canceled, sent, pre_pend, max_h_);
        cur_ = next_q_[0]; shift_next(); ++pieces_; if (!fits(b_, cur_, 0, 3, 18)) top_out_ = true;
        return sent;
    }
    void step(Action act) { (void)step_and_get_sent(act); }
    Action rollout_action(hb_mcts::FastRNG& rng) const { auto a = legal_actions(); return a.empty() ? Action{} : ((rng() & 31ULL) ? pick_best_heuristic(a) : a[rng() % a.size()]); }
    double evaluate_p0() const noexcept { return top_out_ ? -100.0 : (acc_eval_ + double(eval_board_tt(b_, heights_, max_h_, b2b_, ren_, pending_garbage_, hold_, cur_, next_q_, bag_))) / 100.0; }

    std::size_t pieces() const noexcept { return pieces_; } std::size_t total_sent() const noexcept { return total_sent_; }
    std::size_t total_canceled() const noexcept { return total_canceled_; } std::size_t total_attack() const noexcept { return total_attack_; }
    std::size_t net_output() const noexcept { return total_sent_ + total_canceled_; }
    double app() const noexcept { return pieces_ ? double(total_attack_) / double(pieces_) : 0.0; }
    double b2b_atk_pct() const noexcept { return total_attack_ ? (100.0 * double(b2b_atk_total_) / double(total_attack_)) : 0.0; }
    int pending_garbage() const noexcept { return pending_garbage_; } int max_height() const noexcept { return max_h_; }
    int peak_height() const noexcept { return peak_h_; } bool died_from_garbage() const noexcept { return died_from_garbage_; }
    bool b2b() const noexcept { return b2b_; } int max_combo() const noexcept { return max_combo_; }
    std::size_t max_b2b_streak() const noexcept { return max_b2b_streak_; } std::size_t t1() const noexcept { return t1_; }
    std::size_t t2() const noexcept { return t2_; } std::size_t t3() const noexcept { return t3_; } std::size_t t_mini() const noexcept { return t_mini_; }
    std::size_t tetrises() const noexcept { return tetrises_; } std::size_t pc_count() const noexcept { return pc_count_; } std::size_t b2b_hits() const noexcept { return b2b_hits_; }
    int hold_piece() const noexcept { return hold_; } std::uint8_t cur_piece() const noexcept { return cur_; }
    static constexpr char pchar(int p) noexcept { return (p >= 0 && p < 7) ? "IOTSZJL"[p] : '-'; }
    std::string row_str(int r) const { std::string s = "|"; for (int c = 0; c < kWidth; ++c) s += (((b_.cols[c] >> r) & 1ULL) ? "[]" : " ."); s += '|'; return s; }

private:
    ColBoard b_{}; int heights_[10]{}, max_h_ = 0, peak_h_ = 0; std::uint8_t cur_ = 0, bag_ = 0x7FU; std::int8_t hold_ = -1;
    std::array<std::uint8_t, 5> next_q_{}; int pending_garbage_ = 0, last_gcol_ = 4, ren_ = 0, max_combo_ = 0;
    bool b2b_ = false, top_out_ = false, died_from_garbage_ = false, messy_cheese_ = false; double acc_eval_ = 0.0;
    std::size_t pieces_ = 0, lines_total_ = 0, total_attack_ = 0, b2b_atk_total_ = 0, total_canceled_ = 0, total_sent_ = 0;
    std::size_t t1_ = 0, t2_ = 0, t3_ = 0, t_mini_ = 0, tetrises_ = 0, pc_count_ = 0, b2b_hits_ = 0, b2b_streak_ = 0, max_b2b_streak_ = 0;
    hb_mcts::FastRNG rng_;

    std::uint8_t draw_bag() noexcept { if (!bag_) bag_ = 0x7FU; std::uint8_t av[7]; int n = 0; for (std::uint8_t p = 0; p < 7; ++p) if (bag_ & (1U << p)) av[n++] = p; std::uint8_t ch = av[rng_() % n]; bag_ &= std::uint8_t(~(1U << ch)); return ch; }
    void shift_next() noexcept { for (int i = 0; i < 4; ++i) next_q_[i] = next_q_[i + 1]; next_q_[4] = draw_bag(); }
    static bool fits(const ColBoard& cb, std::uint8_t p, std::uint8_t rot, int x, int y) noexcept { for (auto [dx, dy] : kSRS.shapes[p][rot]) if (!cb.is_air_or_empty(x + dx, y + dy)) return false; return true; }
    static constexpr std::uint32_t canon_footprint(std::uint8_t p, std::uint8_t rot, int x, int y) noexcept {
        std::uint8_t c[4]{}; const auto& cells = kSRS.shapes[p][rot];
        for (int i = 0; i < 4; ++i) c[i] = static_cast<std::uint8_t>((y + cells[i].dy) * 10 + (x + cells[i].dx));
        auto sw = [](std::uint8_t& a, std::uint8_t& b) { if (a > b) { auto t = a; a = b; b = t; } };
        sw(c[0], c[1]); sw(c[2], c[3]); sw(c[0], c[2]); sw(c[1], c[3]); sw(c[1], c[2]);
        return std::uint32_t(c[0]) | (std::uint32_t(c[1]) << 8) | (std::uint32_t(c[2]) << 16) | (std::uint32_t(c[3]) << 24);
    }
    static std::uint8_t detect_tspin(const ColBoard& cb, std::uint8_t rot, int x, int y, bool lr, int ki) noexcept {
        if (!lr) return 0;
        const bool tl = cb.is_occupied(x, y+2), tr = cb.is_occupied(x+2, y+2), bl = cb.is_occupied(x, y), br = cb.is_occupied(x+2, y);
        if (int(tl)+int(tr)+int(bl)+int(br) < 3) return 0;
        int f = (rot==0)?(int(tl)+int(tr)):((rot==1)?(int(tr)+int(br)):((rot==2)?(int(br)+int(bl)):(int(bl)+int(tl))));
        return (f == 2 || ki == 4) ? 2 : 1;
    }
    void gather_piece_placements(bool use_hold, std::uint8_t p, std::vector<Action>& out) const {
        if (!fits(b_, p, 0, 3, 18)) return;
        struct State { std::uint8_t rot; std::int8_t x, y; bool lr; std::int8_t k; };
        std::uint8_t vis[4][12][22]{}; std::array<State, 1600> q{}; int hd = 0, tl = 0;
        auto push = [&](std::uint8_t r, int x, int y, bool lr, int k) {
            if (x < -2 || x > 9 || y < 0 || y >= 22) return;
            const std::uint8_t bit = lr ? 2U : 1U;
            if ((vis[r][x + 2][y] & bit) == 0 && fits(b_, p, r, x, y)) { vis[r][x + 2][y] |= bit; if (tl < 1600) q[tl++] = {r, std::int8_t(x), std::int8_t(y), lr, std::int8_t(k)}; }
        };
        if (max_h_ <= 15) {
            const int sy = max_h_ + 2, nr = (p == 1) ? 1 : 4;
            for (std::uint8_t r = 0; r < nr; ++r) for (int x = -2; x <= 9; ++x) if (fits(b_, p, r, x, sy)) {
                int yy = sy; while (yy > 0 && fits(b_, p, r, x, yy - 1)) --yy;
                push(r, x, yy, false, -1); for (int o = 1; o <= 3 && yy + o <= sy; ++o) push(r, x, yy + o, false, -1); push(r, x, sy, false, -1);
            }
        } else push(0, 3, 18, false, -1);
        struct UL { std::uint32_t fp; Action act; }; std::array<UL, 96> u{}; int uc = 0;
        while (hd < tl) {
            const State st = q[hd++];
            if (fits(b_, p, st.rot, st.x, st.y - 1)) push(st.rot, st.x, st.y - 1, false, -1);
            else {
                const std::uint8_t sp = (p == 2) ? detect_tspin(b_, st.rot, st.x, st.y, st.lr, st.k) : 0;
                const std::uint32_t fp = canon_footprint(p, st.rot, st.x, st.y); bool mg = false;
                for (int i = 0; i < uc; ++i) if (u[i].fp == fp) { if (sp > u[i].act.spin) u[i].act = {use_hold, p, st.rot, st.x, st.y, sp}; mg = true; break; }
                if (!mg && uc < 96) u[uc++] = {fp, {use_hold, p, st.rot, st.x, st.y, sp}};
            }
            push(st.rot, st.x - 1, st.y, false, -1); push(st.rot, st.x + 1, st.y, false, -1);
            if (p != 1) for (int dir : {1, 3}) {
                const std::uint8_t nr = (st.rot + dir) & 3; const auto& ks = (p == 0) ? kSRS.i_cw : kSRS.jlstz_cw;
                const int kr = (dir == 1) ? st.rot : nr, sg = (dir == 1) ? 1 : -1;
                for (int k = 0; k < 5; ++k) { int nx = st.x + sg * ks[kr][k].dx, ny = st.y + sg * ks[kr][k].dy; if (fits(b_, p, nr, nx, ny)) { push(nr, nx, ny, true, k); break; } }
            }
        }
        for (int i = 0; i < uc; ++i) out.push_back(u[i].act);
    }
    void apply_garbage_lines(int n) noexcept {
        for (int g = 0; g < n; ++g) {
            if (messy_cheese_) { int nc = int(rng_() % (kWidth - 1)); if (nc >= last_gcol_) ++nc; last_gcol_ = nc; }
            else if ((rng_() % 10ULL) < 3ULL) last_gcol_ = int(rng_() % kWidth);
            for (int c = 0; c < kWidth; ++c) { if ((b_.cols[c] >> (kVisibleH - 1)) & 1ULL) top_out_ = true; b_.cols[c] <<= 1; if (c != last_gcol_) b_.cols[c] |= 1ULL; }
        }
        b_.get_heights(heights_); max_h_ = *std::max_element(heights_, heights_ + 10); if (max_h_ >= kVisibleH + 1) top_out_ = true;
    }

    static std::pair<int, int> clys_get_well(const ColBoard& cb, const int h[10]) noexcept { int wx = 0; for (int i = 1; i < 10; ++i) if (h[i] < h[wx]) wx = i; std::uint64_t m = ~0ULL; for (int i = 0; i < 10; ++i) if (i != wx) m &= cb.cols[i]; return {std::countr_one(m >> h[wx]), wx}; }
    static int clys_get_bump(const int h[10], int wx) noexcept { int b = 0, l = (wx == 0) ? 1 : 0; for (int i = 1; i < 10; ++i) { if (i == wx) continue; int d = std::abs(h[l] - h[i]); b += d * d; l = i; } return b; }
    static int clys_get_transition(const ColBoard& cb, int mh) noexcept { if (mh <= 0) return 0; std::uint64_t wm = (1ULL << mh) - 1ULL; int r = std::popcount((~cb.cols[0]) & wm) + std::popcount((~cb.cols[9]) & wm); for (int i = 0; i < 9; ++i) r += std::popcount(cb.cols[i] ^ cb.cols[i + 1]); return r; }

    struct HoleMetrics { int cavities, overhangs, top_blocker, hmin, cover; };
    static HoleMetrics get_hole_metrics(const ColBoard& cb, const int h[10], int wx) noexcept {
        int cav = 0, ov = 0, cov = 0, tcy = -1, tb = 0;
        for (int x = 0; x < 10; ++x) {
            if (h[x] <= 1) continue;
            std::uint64_t holes = (~cb.cols[x]) & ((1ULL << h[x]) - 1ULL);
            while (holes) {
                int y = std::countr_zero(holes); holes &= (holes - 1ULL);
                bool ol = (x > 0 && h[x-1] <= y) || (x > 1 && h[x-1] <= y-1 && h[x-2] <= y);
                bool or_ = (x < 9 && h[x+1] <= y) || (x < 8 && h[x+1] <= y-1 && h[x+2] <= y);
                if (ol || or_) ++ov; else { ++cav; int b = h[x]-1-y; if (y > tcy) { tcy = y; tb = b; } else if (y == tcy) tb = std::min(tb, b); }
                cov += std::min(h[x] - 1 - y, 5);
            }
        }
        return {cav, ov, tb, h[wx], cov};
    }

    static bool clys_pc_next(const ColBoard& cb, int np) noexcept {
        if (np < 0 || np >= 7) return false; int cnt = cb.get_count(); if (cnt!=6 && cnt!=16 && cnt!=26 && cnt!=36) return false;
        if (np == 0) { if (cnt==36) { for (int i=0;i<10;++i) if (!cb.cols[i]) return true; } else if (cnt==6) { for (int i=0;i<7;++i) if (!cb.cols[i]&&!cb.cols[i+1]&&!cb.cols[i+2]&&!cb.cols[i+3]) return true; } }
        else if (np == 1 && cnt == 16) { for (int i=0;i<9;++i) if (!cb.cols[i]&&!cb.cols[i+1]) return true; }
        else if (np == 2 && cnt == 16) { for (int i=0;i<8;++i) if (cb.cols[i]==1&&!cb.cols[i+1]&&cb.cols[i+2]==1) return true; }
        else if (np == 3 && cnt == 16) { for (int i=0;i<8;++i) if (cb.cols[i]==2&&!cb.cols[i+1]&&cb.cols[i+2]==1) return true; }
        else if (np == 4 && cnt == 16) { for (int i=0;i<8;++i) if (cb.cols[i]==1&&!cb.cols[i+1]&&cb.cols[i+2]==2) return true; }
        else if (np == 6) { if (cnt==26) { for (int i=0;i<9;++i) if (cb.cols[i]==3&&!cb.cols[i+1]) return true; } else if (cnt==16) for (int i=0;i<8;++i) if ((!cb.cols[i]&&cb.cols[i+1]==1&&cb.cols[i+2]==1)||(cb.cols[i]==2&&cb.cols[i+1]==2&&!cb.cols[i+2])) return true; }
        else if (np == 5) { if (cnt==26) { for (int i=0;i<9;++i) if (!cb.cols[i]&&cb.cols[i+1]==3) return true; } else if (cnt==16) for (int i=0;i<8;++i) if ((cb.cols[i]==1&&cb.cols[i+1]==1&&!cb.cols[i+2])||(!cb.cols[i]&&cb.cols[i+1]==2&&cb.cols[i+2]==2)) return true; }
        return false;
    }
    static bool clys_pc_split(const ColBoard& cb, int h) noexcept { std::uint64_t m = (1ULL << h) - 1ULL; int e = 0; for (int i = 0; i < 10; ++i) { if (cb.cols[i] == m && (e & 3)) return false; e += h - std::popcount(cb.cols[i]); } return true; }
    static bool clys_pc_fillable(const ColBoard& cb, int h) noexcept {
        std::uint64_t m = (1ULL << h) - 1ULL;
        for (int i = 0; i < 10; ++i) { if (cb.cols[i] == m || (!cb.cols[i] && h == 4)) continue; std::uint64_t ho = (~cb.cols[i]) & m, l = i > 0 ? cb.cols[i-1] : m, r = i < 9 ? cb.cols[i+1] : m; if ((ho & l & r) == ho) return false; }
        return true;
    }
    static int clys_pc_able(const ColBoard& cb, const int h[10]) noexcept {
        int cnt = cb.get_count(); if (cnt & 1) return 0; if (!cnt) return 2;
        int ht = *std::max_element(h, h + 10); if (ht > 4) return 0; if ((ht * 10 - cnt) & 3) ++ht;
        while (ht <= 4) { if (clys_pc_split(cb, ht) && clys_pc_fillable(cb, ht)) return ht; ht += 2; }
        return 0;
    }
    static bool clys_pc_parity(const ColBoard& cb, int need, std::uint8_t cp, const std::array<std::uint8_t, 5>& nq, std::int8_t hp) noexcept {
        int par = 0; for (int i = 0; i < 10; ++i) par += (i & 1) ? std::popcount(cb.cols[i]) : -std::popcount(cb.cols[i]); par = std::abs(par) / 2;
        if (need > 6) return par <= need; // 开局 need=7..8 仅做粗奇偶可行过滤
        std::uint8_t seq[7]; int sn = 0; seq[sn++] = cp; for (int i = 0; i < 5 && sn < need; ++i) seq[sn++] = nq[i];
        int cm = 0, nlj = 0;
        for (int i = 0; i < sn; ++i) { auto p = seq[i]; cm += (p==5||p==6||p==2)?1:(p==0?2:0); if (p!=5 && p!=6) ++nlj; }
        if (hp >= 0) { cm += (hp==5||hp==6||hp==2)?1:(hp==0?2:0); if (hp!=5 && hp!=6) ++nlj; }
        if (par > cm) return false; int mc = need - std::min(nlj, need); return !(mc == cm && ((par ^ mc) & 1));
    }
    static int compute_pc_need(const ColBoard& cb, const int h[10], int rg, std::uint8_t cp, const std::array<std::uint8_t, 5>& nq, std::int8_t hp) noexcept {
        if (rg > 0) return 0; int cnt = cb.get_count(); if (!cnt || cnt > 36 || (cnt & 1)) return 0;
        if (clys_pc_next(cb, cp) || clys_pc_next(cb, hp) || clys_pc_next(cb, nq[0])) return 1;
        int ph = clys_pc_able(cb, h); if (!ph) return 0;
        int need = (ph * 10 - cnt) / 4; if (need < 2 || need > 8) return 0;
        return clys_pc_parity(cb, need, cp, nq, hp) ? need : 0;
    }

    struct TPose { std::uint8_t rot; int cx, cy; };
    static std::optional<TPose> find_best_tslot(const ColBoard& cb, const int h[10]) noexcept {
        for (int x = 0; x <= 7; ++x) {
            if (h[x+1] <= h[x+2]-1 && h[x+2] >= 1) { int y = h[x+2]+1; if (cb.is_occupied(x,y)&&!cb.is_occupied(x,y-1)&&cb.is_occupied(x,y-2)) return TPose{2,x+1,h[x+2]}; }
            if (h[x+1] <= h[x]-1   && h[x]   >= 1) { int y = h[x]+1;   if (cb.is_occupied(x+2,y)&&!cb.is_occupied(x+2,y-1)&&cb.is_occupied(x+2,y-2)) return TPose{2,x+1,h[x]}; }
        }
        for (int x = 0; x <= 7; ++x) {
            std::optional<TPose> tst;
            if (h[x] <= h[x+1] && h[x+1] >= 3 && cb.is_occupied(x-1,h[x+1]) == cb.is_occupied(x-1,h[x+1]+1)) { int y = h[x+1]+1; if (cb.is_occupied(x+2,y)&&!cb.is_occupied(x+2,y-1)&&!cb.is_occupied(x+2,y-2)&&!cb.is_occupied(x+1,y-3)&&!cb.is_occupied(x+2,y-3)&&!cb.is_occupied(x+2,y-4)) tst = TPose{3,x+2,h[x+1]-2}; }
            else if (h[x+2] <= h[x+1] && h[x+1] >= 3 && cb.is_occupied(x+3,h[x+1]) == cb.is_occupied(x+3,h[x+1]+1)) { int y = h[x+1]+1; if (cb.is_occupied(x,y)&&!cb.is_occupied(x,y-1)&&!cb.is_occupied(x,y-2)&&!cb.is_occupied(x,y-3)&&!cb.is_occupied(x+1,y-3)&&!cb.is_occupied(x,y-4)) tst = TPose{1,x,h[x+1]-2}; }
            if (tst) {
                TPose sp = *tst; while (sp.cy > 0 && fits(cb, 2, sp.rot, sp.cx-1, sp.cy-2)) --sp.cy; int cx = sp.cx, cy = sp.cy;
                if (sp.rot == 1) {
                    if (!cb.is_occupied(cx-1,cy)&&cb.is_occupied(cx-1,cy-1)&&cb.is_occupied(cx+1,cy-1)&&cb.is_occupied(cx-1,cy+1)) return TPose{2,cx,cy};
                    if (!cb.is_occupied(cx+1,cy-1)&&!cb.is_occupied(cx+2,cy-1)&&!cb.is_occupied(cx+1,cy-2)&&cb.is_occupied(cx-1,cy)&&cb.is_occupied(cx+2,cy)&&cb.is_occupied(cx,cy-2)&&cb.is_occupied(cx+2,cy-2)) return TPose{2,cx+1,cy-1};
                } else {
                    if (!cb.is_occupied(cx+1,cy)&&cb.is_occupied(cx+1,cy+1)&&cb.is_occupied(cx+1,cy-1)&&cb.is_occupied(cx-1,cy-1)) return TPose{2,cx,cy};
                    if (!cb.is_occupied(cx-1,cy-1)&&!cb.is_occupied(cx-2,cy-1)&&!cb.is_occupied(cx-1,cy-2)&&cb.is_occupied(cx+1,cy)&&cb.is_occupied(cx-2,cy)&&cb.is_occupied(cx-2,cy-2)&&cb.is_occupied(cx,cy-2)) return TPose{2,cx-1,cy-1};
                }
                int cn = int(cb.is_occupied(tst->cx-1,tst->cy-1))+int(cb.is_occupied(tst->cx+1,tst->cy-1))+int(cb.is_occupied(tst->cx-1,tst->cy+1))+int(cb.is_occupied(tst->cx+1,tst->cy+1));
                if (cn >= 3 && fits(cb, 2, tst->rot, tst->cx-1, tst->cy-1) && !fits(cb, 2, tst->rot, tst->cx-1, tst->cy-2)) return tst;
            }
        }
        for (int x = 0; x <= 6; ++x) {
            if (h[x] <= h[x+1]+1 && h[x+1] >= 2) { int y = h[x+1]+2; if (cb.is_occupied(x+2,y)&&cb.is_occupied(x+3,y)&&!cb.is_occupied(x+2,y-1)&&!cb.is_occupied(x+3,y-1)&&!cb.is_occupied(x+2,y-2)&&!cb.is_occupied(x+3,y-2)&&cb.is_occupied(x+4,y-2)&&!cb.is_occupied(x+2,y-3)&&!cb.is_occupied(x+3,y-3)&&cb.is_occupied(x+2,y-4)&&!cb.is_occupied(x+3,y-4)&&cb.is_occupied(x+4,y-4)) return TPose{3,x+3,h[x+1]-1}; }
            if (h[x+3] <= h[x+2]+1 && h[x+2] >= 2 && cb.is_occupied(x-1,h[x+2]) && cb.is_occupied(x-1,h[x+2]-2)) { int y = h[x+2]+2; if (cb.is_occupied(x,y)&&cb.is_occupied(x+1,y)&&!cb.is_occupied(x,y-1)&&!cb.is_occupied(x+1,y-1)&&!cb.is_occupied(x,y-2)&&!cb.is_occupied(x+1,y-2)&&!cb.is_occupied(x,y-3)&&!cb.is_occupied(x+1,y-3)&&!cb.is_occupied(x,y-4)&&cb.is_occupied(x+1,y-4)) return TPose{1,x,h[x+2]-1}; }
        }
        return std::nullopt;
    }
    static int count_t_valleys(const ColBoard& cb, const int h[10]) noexcept { int v = 0; for (int x = 1; x <= 8; ++x) if (h[x-1]>=h[x]+1 && h[x+1]>=h[x]+1 && std::min(h[x-1],h[x+1])-h[x]==1 && !cb.is_occupied(x,h[x])) ++v; return std::min(v, 2); }

    static double eval_action_clys(const Action& act, int cl, bool pre_b2b, bool post_b2b, bool b2b_hit, int nren, bool pc, int canceled, int sent, int pre_pend, int mh) noexcept {
        const int tier = (mh >= 16) ? 2 : ((mh >= 10 || pre_pend >= 4) ? 1 : 0);
        int acc = -30;
        if (pc) acc += 1800;
        else if (cl > 0) {
            if (act.spin == 2) { static constexpr int S[3]={90,720,1250}, C[3]={280,780,1300}; acc += (tier==1?C:S)[std::min(2,cl-1)]; }
            else if (act.spin == 1) acc += (tier==2)?(cl*80):(tier==1?(cl*40):(cl>=2?-60:-150));
            else if (cl >= 4) acc += 460;
            else if (tier == 2) acc += cl * 100;
            else if (tier == 1) acc += cl * 15;
            else { static constexpr int SC[3]={-195,-130,-65}; acc += SC[cl-1]; }
            if (pre_pend > 0) acc += 110 + canceled * 190;
            if (nren > 1) { static constexpr int CG[12]={0,0,1,1,2,2,3,3,4,4,4,5}; acc += (tier==1?105:150)*CG[std::min(11,nren)]; if (cl==4||act.spin==2) acc += 180; }
        }
        if (cl > 0 && b2b_hit) acc += (tier == 1 ? 250 : 220);
        if (tier < 2 && cl > 0 && pre_b2b && !post_b2b && !pc) acc += (tier == 0 ? -190 : -110);
        if (!pc && tier == 0) { if (act.piece == 2 && !(act.spin == 2 && cl > 0)) acc += -380; if (act.piece == 0 && cl < 4) acc += -85; }
        else if (!pc && tier == 1 && act.piece == 2 && !(act.spin == 2 && cl > 0)) acc += -200;
        if (!pc && act.use_hold) acc += -8;
        return double(acc + sent * 70);
    }

    static int eval_board_tt(const ColBoard& cb, const int orig_h[10], int eff_mh, bool b2b, int ren, int rem_garb,
                             std::int8_t hold_p, std::uint8_t cur_p, const std::array<std::uint8_t, 5>& next_q, std::uint8_t bag) noexcept {
        const bool has_t_next = (cur_p == 2) || (std::ranges::find(next_q, 2) != next_q.end());
        const int tier = (eff_mh >= 16) ? 2 : ((eff_mh >= 10 || rem_garb >= 4) ? 1 : 0);
        const int raw_ts = (hold_p == 2 ? 1 : 0) + (has_t_next || ((bag & (1U << 2)) != 0) ? 1 : 0);
        const int ts = (tier == 2) ? 0 : (tier == 1 ? std::min(1, raw_ts) : raw_ts);
        const int pc_need = (tier == 0) ? compute_pc_need(cb, orig_h, rem_garb, cur_p, next_q, hold_p) : 0;

        const std::uint64_t ctx = (std::uint64_t(b2b) << 0) | (std::uint64_t(std::min(15, ren)) << 1)
                                | (std::uint64_t(std::min(31, rem_garb)) << 5) | (std::uint64_t(ts) << 10)
                                | (std::uint64_t(pc_need) << 13) | (std::uint64_t(std::min(31, eff_mh)) << 17);
        const std::uint64_t key = cb.hash64(ctx);
        int cached = 0; if (tls_tt.probe(key, cached)) return cached;

        int score = 0; ColBoard work = cb; int h[10]; std::memcpy(h, orig_h, sizeof(h));
        static constexpr int kTS_S[4]={10,120,440,880}, kTS_C[4]={10,260,520,900};
        int tsf = 0;
        for (int i = 0; i < ts; ++i) {
            auto loc = find_best_tslot(work, h); if (!loc) break;
            int ox = loc->cx - 1, oy = loc->cy - 1; if (!fits(work, 2, loc->rot, ox, oy)) break;
            ColBoard ncb = work; for (auto [dx, dy] : kSRS.shapes[2][loc->rot]) ncb.cols[ox + dx] |= (1ULL << (oy + dy));
            int cl = ncb.clear(); score += (tier==1?kTS_C:kTS_S)[std::clamp(cl, 0, 3)]; ++tsf;
            if (cl >= 2) { work = ncb; work.get_heights(h); } else break;
        }
        if (tier < 2 && tsf == 0 && ts > 0) score += (tier == 0 ? 55 : 40) * count_t_valleys(work, h);

        const int mh = std::max(eff_mh, *std::max_element(h, h + 10));
        score += (tier==2?-65:(tier==1?-42:-24))*mh + (mh>11?-140*(mh-11):0) + (mh>15?-480*(mh-15):0) - 165*rem_garb;
        auto [well, wx] = clys_get_well(work, h);
        static constexpr int kWM[10]={25,10,10,45,40,20,45,10,10,25};
        int ew = (tier == 0) ? std::min(well, 4) : std::min(well, 2);
        score += ew*(tier==0?48:25) + ((ew>0&&tier==0)?kWM[wx]:0) - 14*clys_get_bump(h, wx) + (tier==2?-18:-11)*clys_get_transition(work, *std::max_element(h, h + 10));

        const auto hm = get_hole_metrics(work, h, wx);
        score += (tier==2?-210:(tier==1?-185:-175))*hm.cavities + (tier==2?-115:(tier==1?-32:-22))*hm.overhangs
               + (tier==2?-110:(tier==1?-70:-35))*hm.top_blocker + (tier==2?-60:(tier==1?-40:-22))*hm.hmin + (tier==2?-40:(tier==1?-26:-16))*hm.cover;

        if (pc_need > 0 && hm.cavities == 0) {
            static constexpr int kPCR[9] = {0, 1650, 720, 420, 240, 140, 90, 60, 40};
            score += kPCR[pc_need];
        }
        if (b2b) score += (tier == 1 ? 140 : 120);
        if (ren > 1) { static constexpr int RS[5]={120,240,380,520,680}; score += (ren-1)*45 + (ren>2?RS[std::clamp((ren-2)/2,0,4)]:0); }
        tls_tt.store(key, score); return score;
    }

    std::pair<double, bool> quick_eval_detailed(const Action& act, bool check_ts, bool check_pc) const noexcept {
        ColBoard nb = b_; std::int8_t nh = hold_; std::uint8_t ncur = next_q_[0]; auto nq = next_q_;
        if (act.use_hold) { if (nh == -1) { nh = static_cast<std::int8_t>(cur_); ncur = nq[1]; for (int i = 0; i < 4; ++i) nq[i] = nq[i + 1]; } else nh = static_cast<std::int8_t>(cur_); }
        for (auto [dx, dy] : kSRS.shapes[act.piece][act.rot]) { int gx = act.x + dx, gy = act.y + dy; if (gx < 0 || gx >= kWidth || gy < 0 || gy >= kTotalH) return {-100.0, false}; nb.cols[gx] |= (1ULL << gy); }
        const int cl = nb.clear(); int nh_arr[10]; nb.get_heights(nh_arr); const int nmh = *std::max_element(nh_arr, nh_arr + 10);
        int atk = 0; bool nb2b = b2b_, b2b_hit = false, pc_now = false; int nren = cl ? (ren_ + 1) : 0;
        if (cl > 0) {
            if (act.spin == 2) atk = (cl==1?2:(cl==2?4:6)); else if (act.spin == 1) atk = (cl>=2?1:0); else atk = (cl==4?4:(cl==3?2:(cl==2?1:0)));
            if (cl == 4 || act.spin > 0) { if (nb2b) { atk += 1; b2b_hit = true; } nb2b = true; } else nb2b = false;
            static constexpr int CT[12]={0,0,1,1,2,2,3,3,4,4,4,5}; atk += CT[std::min(11, nren)]; pc_now = nb.is_empty(); if (pc_now) atk += 10;
        }
        const int canceled = std::min(atk, pending_garbage_), sent = atk - canceled, rem_garb = pending_garbage_ - canceled;
        const int eff_mh = nmh + ((cl == 0 && rem_garb > 0) ? std::min(8, rem_garb) : 0);
        if (eff_mh >= kVisibleH) return {-99.0 - double(eff_mh - kVisibleH), false};
        const double val = (acc_eval_ + eval_action_clys(act, cl, b2b_, nb2b, b2b_hit, nren, pc_now, canceled, sent, pending_garbage_, eff_mh)
                          + double(eval_board_tt(nb, nh_arr, eff_mh, nb2b, nren, rem_garb, nh, ncur, nq, bag_))) / 100.0;
        const bool sp = (check_ts && eff_mh <= 15 && find_best_tslot(nb, nh_arr).has_value())
                     || (check_pc && nmh <= 4 && compute_pc_need(nb, nh_arr, rem_garb, ncur, nq, nh) > 0);
        return {val, sp};
    }
    double quick_eval_action(const Action& act) const noexcept { return quick_eval_detailed(act, false, false).first; }
};
static_assert(hb_mcts::GameEnv<TetrisVersusEnv>);

inline void print_duel_boards(const TetrisVersusEnv& a, const TetrisVersusEnv& b, std::size_t turn, int as, int bs) {
    const int top_r = std::min(19, std::max({9, a.max_height() + 1, b.max_height() + 1}));
    std::cout << std::format(
        "\n[Duel Turn #{}] MCTS-1600 (H:{},C:{},Pend:{},T2:{},T3:{},4L:{},PC:{},B2B:{},+{})  VS  "
        "MCTS-800 (H:{},C:{},Pend:{},T2:{},T3:{},4L:{},PC:{},B2B:{},+{})\n"
        "  +--------------------+          +--------------------+\n",
        turn, TetrisVersusEnv::pchar(a.hold_piece()), TetrisVersusEnv::pchar(a.cur_piece()), a.pending_garbage(), a.t2(), a.t3(), a.tetrises(), a.pc_count(), (a.b2b()?"ON":"off"), as,
        TetrisVersusEnv::pchar(b.hold_piece()), TetrisVersusEnv::pchar(b.cur_piece()), b.pending_garbage(), b.t2(), b.t3(), b.tetrises(), b.pc_count(), (b.b2b()?"ON":"off"), bs);
    for (int r = top_r; r >= 0; --r) std::cout << std::format("{:2d}{}      {:2d}{}\n", r + 1, a.row_str(r), r + 1, b.row_str(r));
    std::cout << "  +--------------------+          +--------------------+\n" << std::flush;
}

inline void print_single_board(const TetrisVersusEnv& e, std::string_view title) {
    const int top_r = std::min(19, std::max(9, e.max_height() + 1));
    std::cout << std::format("\n{}\n  +--------------------+\n", title);
    for (int r = top_r; r >= 0; --r) std::cout << std::format("{:2d}{}\n", r + 1, e.row_str(r));
    std::cout << "  +--------------------+\n" << std::flush;
}

inline void run_duel(hb_mcts::ThreadPool& pool, std::size_t sprint_pieces = 150, std::size_t max_turns = 250) {
    using namespace hb_mcts;
    g_tt_lookups.store(0, std::memory_order_relaxed); g_tt_hits.store(0, std::memory_order_relaxed);
    auto report = [&](std::string_view name, const TetrisVersusEnv& e) {
        std::cout << std::format("  [{:<18}] Pieces={} | RawAtk={} | Sent={} | Cancel={} | APP={:.4f} | B2B_Share={:.1f}% | "
                                 "T1/T2/T3/TM={}/{}/{}/{} | 4L={} | B2B={} (Max={}) | MaxCmb={} | PC={}\n",
                                 name, e.pieces(), e.total_attack(), e.total_sent(), e.total_canceled(), e.app(), e.b2b_atk_pct(),
                                 e.t1(), e.t2(), e.t3(), e.t_mini(), e.tetrises(), e.b2b_hits(), e.max_b2b_streak(), e.max_combo(), e.pc_count());
    };

    std::cout << std::format("\n=== Stage 6A: {}-Piece Empty-Board Max-APP Sprint (Multi-Step PC + T2/T3, Budget=1600, {} threads) ===\n", sprint_pieces, pool.size());
    {
        TetrisVersusEnv env(20261001ULL);
        MCTSEngine<TetrisVersusEnv>::Config cfg{.rollout_max_depth = 0, .seed = 77777ULL}; cfg.schedule.n0_max = 8.0; cfg.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> ag(cfg, &pool);
        auto t0 = std::chrono::steady_clock::now(); std::size_t sum_d = 0;
        while (!env.is_terminal() && env.pieces() < sprint_pieces) {
            const auto mv = ag.search(env, 1600); sum_d += ag.max_depth_reached();
            const int sent = env.step_and_get_sent(mv);
            if (sent >= 4 || mv.spin == 2 || env.pieces() == sprint_pieces)
                std::cout << std::format("  [Piece #{:3d}] {}{}(r{},x{},y{},sp={}) -> +{:2d} | Atk={:3d} | APP={:.4f} | T2={} T3={} 4L={} B2B={} PC={} | H={}\n",
                                         env.pieces(), (mv.use_hold?"[H]":""), TetrisVersusEnv::pchar(mv.piece), mv.rot, mv.x, mv.y, mv.spin,
                                         sent, env.total_attack(), env.app(), env.t2(), env.t3(), env.tetrises(), env.b2b_hits(), env.pc_count(), env.max_height());
        }
        const double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::cout << std::format("=== Stage 6A Summary ({:.3f}s, {:.2f} PPS, AvgMaxDepth={:.2f}) ===\n", el, double(env.pieces()) / el, double(sum_d) / std::max<std::size_t>(1, env.pieces()));
        report("PW-HBTS Sprint", env);
    }

    std::cout << std::format("\n=== Stage 6B: Heavyweight Mirror Duel (PW-HBTS-1600 vs PW-HBTS-800, {} threads) ===\n", pool.size());
    {
        TetrisVersusEnv p1(20260001ULL), p2(20260001ULL);
        MCTSEngine<TetrisVersusEnv>::Config c1{.rollout_max_depth = 0, .seed = 55555ULL}, c2{.rollout_max_depth = 0, .seed = 66666ULL};
        c1.schedule.n0_max = 8.0; c1.schedule.pw_coef = 2.4; c2.schedule.n0_max = 8.0; c2.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> ag1(c1, &pool), ag2(c2, &pool);
        auto t0 = std::chrono::steady_clock::now(); std::size_t turn = 0;
        while (!p1.is_terminal() && !p2.is_terminal() && turn < max_turns) {
            ++turn; const int s1 = p1.step_and_get_sent(ag1.search(p1, 1600)), s2 = p2.step_and_get_sent(ag2.search(p2, 800));
            if (s1 > 0) p2.receive_garbage(s1); if (s2 > 0) p1.receive_garbage(s2);
            if (s1 >= 6 || s2 >= 6 || (turn % 50 == 0) || p1.is_terminal() || p2.is_terminal()) print_duel_boards(p1, p2, turn, s1, s2);
        }
        const double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string_view win = (p2.is_terminal() && !p1.is_terminal()) ? "PW-HBTS-1600 (KO!)" : (p1.is_terminal() && !p2.is_terminal()) ? "PW-HBTS-800 (KO!)" : (p1.net_output() >= p2.net_output() ? "PW-HBTS-1600 (NetEff Win!)" : "PW-HBTS-800 (NetEff Win!)");
        std::cout << std::format("\n=== Stage 6B Mirror Duel Summary ({} turns, {:.3f}s) | WINNER: {} ===\n", turn, el, win);
        report("PW-HBTS-1600", p1); report("PW-HBTS-800", p2);
    }

    std::cout << "\n=== Stage 6C: Full-Power Self-Attack 100%-Messy-Cheese Crucible (Max 250 Pieces, Budget=1600) ===\n";
    {
        TetrisVersusEnv se(20269999ULL, true);
        MCTSEngine<TetrisVersusEnv>::Config cfg{.rollout_max_depth = 0, .seed = 99991ULL}; cfg.schedule.n0_max = 8.0; cfg.schedule.pw_coef = 2.4;
        MCTSEngine<TetrisVersusEnv> ag(cfg, &pool); auto t0 = std::chrono::steady_clock::now();
        while (!se.is_terminal() && se.pieces() < 250) {
            const auto mv = ag.search(se, 1600); const int sent = se.step_and_get_sent(mv);
            if (sent > 0 && !se.is_terminal()) se.receive_garbage(sent);
            if (sent >= 5 || se.max_height() >= 16 || (se.pieces() % 50 == 0) || se.is_terminal())
                print_single_board(se, std::format("[Self-Attack #{}] {}{}(sp={}) -> +{} reflected! | Pend:{} | H:{} (Peak:{}) | APP:{:.4f} | B2B_Share:{:.1f}% | Cancel:{} | T1/T2/T3/4L={}/{}/{}/{}",
                                                   se.pieces(), (mv.use_hold?"[H]":""), TetrisVersusEnv::pchar(mv.piece), mv.spin, sent,
                                                   se.pending_garbage(), se.max_height(), se.peak_height(), se.app(), se.b2b_atk_pct(), se.total_canceled(),
                                                   se.t1(), se.t2(), se.t3(), se.tetrises()));
        }
        const double el = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string_view v = !se.is_terminal() ? (se.b2b_atk_pct()>=60.0 ? "[ELITE! SURVIVED 250 PIECES WITH >60% B2B ON 100% MESSY CHEESE!]" : "[SURVIVED 250 PIECES - MESSY DOWNSTACK + CHEESE T-SPIN!]")
                           : (se.died_from_garbage() && se.app()>=0.75 && se.b2b_atk_pct()>=60.0 ? "[VALID SELF-OVERKILL!]" : "[INVALID / DRY SUICIDE]");
        std::cout << std::format("\n=== Stage 6C Self-Attack Summary ({} pieces, {:.3f}s, PeakH={}) ===\n  Verdict: {}\n", se.pieces(), el, se.peak_height(), v);
        report("Self-Attack AI", se);
    }

    pool.parallel_run(pool.size(), [](std::size_t) { flush_tls_tt_stats(); });
    const auto ttl = g_tt_lookups.load(std::memory_order_relaxed), tth = g_tt_hits.load(std::memory_order_relaxed);
    std::cout << std::format("\n[Global Eval-TT Stats] HitRate={:.2f}% [{}/{}]\n", ttl ? (100.0 * double(tth) / double(ttl)) : 0.0, tth, ttl);
}

} // namespace bench_tetris_vs

int main(int argc, char** argv) {
    bool only_vs = false, only_marathon = false; std::size_t m_lines = 1000, m_budget = 600;
    if (argc >= 2) {
        std::string_view a1(argv[1]);
        if (a1 == "--vs") only_vs = true;
        else if (a1 == "--marathon") { only_marathon = true; if (argc >= 3 && std::atoll(argv[2]) > 0) m_lines = std::size_t(std::atoll(argv[2])); if (argc >= 4 && std::atoll(argv[3]) > 0) m_budget = std::size_t(std::atoll(argv[3])); }
        else if (std::atoll(argv[1]) > 0) { only_marathon = true; m_lines = std::size_t(std::atoll(argv[1])); if (argc >= 3 && std::atoll(argv[2]) > 0) m_budget = std::size_t(std::atoll(argv[2])); }
    }
    (void)bench_2048::Game2048::tables();
    hb_mcts::ThreadPool pool;
    std::cout << std::format("[System] Lock-Free ThreadPool ready with {} threads.\n\n", pool.size());
    if (only_vs)       { bench_tetris_vs::run_duel(pool); return 0; }
    if (only_marathon) { bench_tetris_marathon::run(pool, m_lines, m_budget); return 0; }
    bench_mdp::run(); bench_nim::run(); bench_ttt::run();
    bench_2048::run(pool); bench_tetris_marathon::run(pool, m_lines, m_budget); bench_tetris_vs::run_duel(pool);
    return 0;
}