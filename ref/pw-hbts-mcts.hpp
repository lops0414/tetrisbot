// ============================================================================
// PW-HBTS-MCTS (渐进加宽分层贝叶斯汤普森采样 MCTS) —— 全部设计约束清单 (C1 -
// C12) 编译: g++ -O3 -march=native -std=c++20 -pthread main.cpp -o main 运行:
// ./main                                  (全套 6 基准 + 全部一步一景)
//       ./main --vs [--nnue model.nnue]         (Guideline 对战 / NNUE
//       擂台验证)
//       ./main --gen-data out.bin [games] [bgt] (导出 64B 二进制样本供 RTX 4060
//       炼丹)
//       ./main --marathon 10000000 [budget]     (冲击千万行马拉松)
//
// 【架构师 / 接手人 / Coding Agent 必读：严禁违反以下 12 条硬约束】
//  C1  纯 MCTS 无神经网络：默认模式仅允许概率后验、领域规则与启发式态势函数；
//      NNUE 仅允许通过 Pimpl 可选加载（--nnue），默认 nullptr
//      零开销、严禁污染核心 MCTS。
//  C2  禁用标准 UCT“未访问无穷大优先”：防止大分支下算力锁死根层。
//  C3  汤普森采样选择：按“成为最优动作的后验概率”从退火分布采样替代 UCB。
//  C4  MDP / 零和博弈锚定：子先验锚定父后验；零和博弈采用 Negamax 反转与
//  MCTS-Solver。 C5  防止浅层少访偏航：λ = n / (n + κ)
//  向父均值收缩估计，压制小样本噪声。 C6  不确定性与置信区间：Beta / NIG
//  共轭后验，支持方差与 95% 贝叶斯可信区间。 C7  大分支因子支持：Progressive
//  Widening + Virtual Meta-Arm 避免极值爆炸。 C8
//  稳定下钻与消偏决策：连续回报采用最小访问门限 LCB (mean - 0.5*sd) 消偏选步。
//  C9  预算感知自适应调度：τ(p)、κ(s,p)、n0(p) 随进度自动收敛，n0 创建时固化。
//  C10 无限时间渐近完备性：有界 τ/κ + Anytime ε(n)=c/sqrt(n+1)
//  底线（Borel-Cantelli 保证）。 C11 随机环境 Open-Loop
//  一致性与无锁并发：动态动作匹配 + Welford-Chan 观测统计量合并。 C12
//  评估平稳性与对战净输出：马拉松势能平稳；对战融合 clys 多步 PC/抗压/连击 + CC
//  T-Spin Cutout + 置换表。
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
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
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
  void reseed(std::uint64_t s) noexcept {
    s0 = splitmix64(s);
    s1 = splitmix64(s + 0x9E3779B97F4A7C15ULL);
    if (!(s0 | s1))
      s0 = 1;
  }
  std::uint64_t operator()() noexcept {
    std::uint64_t r = s0 + s1, x = s1 ^ s0;
    s0 = std::rotl(s0, 24) ^ x ^ (x << 16);
    s1 = std::rotl(x, 37);
    return r;
  }
  double u01() noexcept {
    return std::clamp(((*this)() >> 11) * (1.0 / 9007199254740992.0), 1e-12,
                      1.0 - 1e-12);
  }
  double normal() noexcept {
    if (hs_) {
      hs_ = false;
      return sp_;
    }
    double u, v, s;
    do {
      u = 2 * u01() - 1;
      v = 2 * u01() - 1;
      s = u * u + v * v;
    } while (s >= 1.0 || s <= 1e-15);
    double m = std::sqrt(-2.0 * std::log(s) / s);
    sp_ = v * m;
    hs_ = true;
    return u * m;
  }
  double gamma(double a, double sc) noexcept {
    a = std::max(a, 1e-6);
    if (a < 1.0)
      return gamma(a + 1.0, sc) * std::pow(u01(), 1.0 / a);
    double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      double z = normal(), v = 1.0 + c * z;
      if (v <= 0.0)
        continue;
      v = v * v * v;
      double u = u01(), z2 = z * z;
      if (u < 1.0 - 0.0331 * z2 * z2 ||
          std::log(u) < 0.5 * z2 + d * (1.0 - v + std::log(v)))
        return d * v * sc;
    }
  }

private:
  bool hs_ = false;
  double sp_ = 0.0;
};

class ThreadPool {
public:
  explicit ThreadPool(
      std::size_t n = std::max(1u, std::thread::hardware_concurrency()))
      : tot_(std::max<std::size_t>(1, n)) {
    for (std::size_t i = 1; i < tot_; ++i)
      ws_.emplace_back([this, i](std::stop_token st) {
        for (std::size_t ep = 0;;) {
          {
            std::unique_lock lk(m_);
            cv_.wait(lk, [&] { return st.stop_requested() || ep_ != ep; });
            if (st.stop_requested())
              return;
            ep = ep_;
          }
          if (i < act_)
            fn_(i);
          if (rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard lk(m_);
            dcv_.notify_one();
          }
        }
      });
  }
  ~ThreadPool() {
    {
      std::lock_guard lk(m_);
      for (auto &w : ws_)
        w.request_stop();
    }
    cv_.notify_all();
  }
  template <typename Fn> void parallel_run(std::size_t cnt, Fn &&fn) {
    if (cnt <= 1 || ws_.empty()) {
      for (std::size_t i = 0; i < cnt; ++i)
        fn(i);
      return;
    }
    {
      std::lock_guard lk(m_);
      fn_ = [&](std::size_t id) { fn(id); };
      act_ = cnt;
      rem_.store(ws_.size(), std::memory_order_release);
      ++ep_;
    }
    cv_.notify_all();
    fn(0);
    std::unique_lock lk(m_);
    dcv_.wait(lk, [&] { return rem_.load(std::memory_order_acquire) == 0; });
  }
  std::size_t size() const noexcept { return tot_; }

private:
  std::size_t tot_, act_ = 0, ep_ = 0;
  std::atomic<std::size_t> rem_{0};
  std::function<void(std::size_t)> fn_;
  std::mutex m_;
  std::condition_variable cv_, dcv_;
  std::vector<std::jthread> ws_;
};

template <typename E>
concept GameEnv =
    requires(const E &ce, E &e, typename E::Action a, FastRNG &r) {
      typename E::Action;
      requires std::equality_comparable<typename E::Action>;
      { E::kIsZeroSum } -> std::convertible_to<bool>;
      { ce.is_terminal() } -> std::same_as<bool>;
      { ce.current_player() } -> std::same_as<int>;
      { ce.legal_actions() } -> std::same_as<std::vector<typename E::Action>>;
      { e.step(a) } -> std::same_as<void>;
      { ce.evaluate_p0() } -> std::convertible_to<double>;
      { ce.rollout_action(r) } -> std::same_as<typename E::Action>;
    };

template <typename E> consteval bool t_cont() {
  if constexpr (requires {
                  { E::kContinuousReward } -> std::convertible_to<bool>;
                })
    return E::kContinuousReward;
  return false;
}
template <typename E> consteval bool t_stoch() {
  if constexpr (requires {
                  { E::kIsStochastic } -> std::convertible_to<bool>;
                })
    return E::kIsStochastic;
  return false;
}
template <typename E> consteval bool t_ord() {
  if constexpr (requires {
                  { E::kOrderedActions } -> std::convertible_to<bool>;
                })
    return E::kOrderedActions;
  return false;
}

struct CredibleInterval {
  double mean, std_dev, lower_95, upper_95;
};

template <bool Cont> struct Belief {
  double mu0 = 0.5, n0 = 2.0, var0 = 1.0, obs_n = 0.0, obs_sum = 0.0,
         obs_m2 = 0.0;
  void init_root() noexcept {
    mu0 = Cont ? 0.0 : 0.5;
    n0 = Cont ? 0.0 : 2.0;
    var0 = 1.0;
    obs_n = obs_sum = obs_m2 = 0.0;
  }
  void init_child(double m, double s, double pv) noexcept {
    mu0 = Cont ? m : std::clamp(m, 1e-4, 1.0 - 1e-4);
    n0 = std::max(1.0, s);
    var0 = std::max(1e-6, pv);
    obs_n = obs_sum = obs_m2 = 0.0;
  }
  void update(double r) noexcept {
    obs_n += 1.0;
    if constexpr (Cont) {
      double d = r - obs_sum;
      obs_sum += d / obs_n;
      obs_m2 += d * (r - obs_sum);
    } else
      obs_sum += r;
  }
  void merge_obs(const Belief &o) noexcept {
    if (o.obs_n <= 0.0)
      return;
    if constexpr (Cont) {
      if (obs_n <= 0.0) {
        obs_n = o.obs_n;
        obs_sum = o.obs_sum;
        obs_m2 = o.obs_m2;
        return;
      }
      double n12 = obs_n + o.obs_n, d = o.obs_sum - obs_sum;
      obs_sum = (obs_n * obs_sum + o.obs_n * o.obs_sum) / n12;
      obs_m2 += o.obs_m2 + d * d * (obs_n * o.obs_n / n12);
      obs_n = n12;
    } else {
      obs_n += o.obs_n;
      obs_sum += o.obs_sum;
    }
  }
  double mean() const noexcept {
    double dn = n0 + obs_n;
    return dn <= 0.0 ? mu0
                     : (Cont ? (n0 * mu0 + obs_n * obs_sum) / dn
                             : (n0 * mu0 + obs_sum) / dn);
  }
  double var_scale() const noexcept {
    if constexpr (Cont) {
      double a = 2.0 + 0.5 * (n0 + obs_n),
             g = (obs_n > 0 && n0 > 0)
                     ? (n0 * obs_n * (obs_sum - mu0) * (obs_sum - mu0)) /
                           (2.0 * (n0 + obs_n))
                     : 0.0;
      return (var0 * (1.0 + 0.5 * n0) + 0.5 * obs_m2 + g) /
             std::max(1.0, a - 1.0);
    } else {
      double m = mean();
      return (m * (1.0 - m)) / (n0 + obs_n + 1.0);
    }
  }
  double sample(FastRNG &rng, double tau) const noexcept {
    if constexpr (Cont) {
      double eff = std::max(1.0, n0 + obs_n);
      if (obs_n >= 4.0)
        return mean() + std::sqrt(var_scale() / (eff * tau)) * rng.normal();
      double a = 2.0 + 0.5 * (n0 + obs_n),
             b = var_scale() * std::max(1.0, a - 1.0);
      return mean() +
             std::sqrt(1.0 /
                       (std::max(rng.gamma(a, 1.0 / std::max(b, 1e-9)), 1e-9) *
                        eff * tau)) *
                 rng.normal();
    } else {
      double al = n0 * mu0 + obs_sum, be = n0 * (1.0 - mu0) + (obs_n - obs_sum);
      if (al * tau >= 4.0 && be * tau >= 4.0) {
        double m = al / (al + be);
        return std::clamp(
            m + std::sqrt(m * (1.0 - m) / ((al + be) * tau + 1.0)) *
                    rng.normal(),
            0.0, 1.0);
      }
      double x = rng.gamma(al * tau, 1.0), y = rng.gamma(be * tau, 1.0);
      return (x + y > 0.0) ? std::clamp(x / (x + y), 0.0, 1.0) : mean();
    }
  }
  CredibleInterval ci95() const noexcept {
    double m = mean();
    if constexpr (Cont) {
      double eff = std::max(1.0, n0 + obs_n), sd = std::sqrt(var_scale() / eff),
             tc = 1.96 + 2.37 / std::max(1.0, 2.5 + n0 + obs_n);
      return {m, sd, m - tc * sd, m + tc * sd};
    } else {
      double al = std::max(n0 * mu0 + obs_sum, 1e-9),
             be = std::max(n0 * (1.0 - mu0) + obs_n - obs_sum, 1e-9),
             lmu = std::log(al / be), lsd = std::sqrt(1.0 / al + 1.0 / be);
      auto sg = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
      return {m, std::sqrt(var_scale()), sg(lmu - 1.96 * lsd),
              sg(lmu + 1.96 * lsd)};
    }
  }
};

struct Schedule {
  double omega = 1.0, eta = 0.5, kappa0 = 1.0, kappa_max = 16.0,
         tau_max = 1000.0, n0_min = 1.0, n0_max = 50.0, child_n0_cap = 5.0,
         pw_coef = 2.5, pw_pow = 0.5, anytime_eps_coef = 0.03;
  double tau(double p) const noexcept {
    return std::min(tau_max, std::pow(1.0 - p, -omega));
  }
  double kappa(double p, std::size_t n) const noexcept {
    return std::min(kappa_max, kappa0 * std::min(std::pow(1.0 - p, -eta),
                                                 std::sqrt(n + 1.0)));
  }
  double n0_meta(double p) const noexcept {
    return n0_min + (n0_max - n0_min) * p;
  }
  double n0_child(double p, std::size_t pn) const noexcept {
    return std::min(n0_min + (child_n0_cap - n0_min) * p,
                    std::max(1.0, 0.25 * pn));
  }
  std::size_t pw_limit(std::size_t n) const noexcept {
    return std::max<std::size_t>(
        1, std::size_t(std::ceil(pw_coef * std::pow(n + 1.0, pw_pow))));
  }
};

template <GameEnv Env> class MCTSEngine {
public:
  using Action = typename Env::Action;
  static constexpr bool kCont = t_cont<Env>(), kStoch = t_stoch<Env>(),
                        kOrd = t_ord<Env>();
  struct Node {
    Action action{};
    std::uint32_t parent = UINT32_MAX;
    int jm_player = 0, to_move = 0;
    std::size_t depth = 0, n = 0;
    Belief<kCont> belief{};
    bool terminal = false;
    std::optional<double> solved;
    std::vector<Action> untried;
    std::vector<std::uint32_t> children;
    void reset() noexcept {
      parent = UINT32_MAX;
      jm_player = to_move = 0;
      depth = n = 0;
      terminal = false;
      solved.reset();
      untried.clear();
      children.clear();
    }
  };
  struct ActionStats {
    Action action;
    std::size_t visits;
    CredibleInterval ci;
    std::optional<double> solved_for_mover;
    Belief<kCont> belief;
  };
  struct Config {
    std::size_t rollout_max_depth = 64;
    std::uint64_t seed = 20250501ULL;
    Schedule schedule{};
  };

  explicit MCTSEngine(Config cfg = {}, ThreadPool *pool = nullptr)
      : cfg_(cfg), pool_(pool) {}
  Action search(const Env &root_env, std::size_t budget) {
    assert(budget >= 1 && !root_env.is_terminal());
    const std::size_t nw =
        (pool_ && !Env::kIsZeroSum) ? std::min(pool_->size(), budget) : 1;
    while (ws_.size() < nw)
      ws_.emplace_back(cfg_,
                       cfg_.seed ^ (0x9E3779B97F4A7C15ULL * (ws_.size() + 1)));
    if (pool_)
      pool_->parallel_run(nw, [&](std::size_t i) {
        ws_[i].run(root_env, budget / nw + (i < budget % nw ? 1 : 0));
      });
    else
      ws_[0].run(root_env, budget);

    st_.clear();
    max_d_ = root_exp_ = 0;
    std::size_t sv = 0;
    for (std::size_t w = 0; w < nw; ++w) {
      max_d_ = std::max(max_d_, ws_[w].max_d);
      root_exp_ = std::max(root_exp_, ws_[w].root_exp);
      for (const auto &s : ws_[w].stats) {
        sv += s.visits;
        auto it = std::ranges::find(st_, s.action, &ActionStats::action);
        if (it == st_.end())
          st_.push_back(s);
        else {
          it->visits += s.visits;
          it->belief.merge_obs(s.belief);
          if constexpr (Env::kIsZeroSum)
            if (s.solved_for_mover)
              it->solved_for_mover =
                  it->solved_for_mover
                      ? std::max(*it->solved_for_mover, *s.solved_for_mover)
                      : s.solved_for_mover;
        }
      }
    }
    for (auto &s : st_)
      s.ci = s.belief.ci95();
    if constexpr (kCont && !Env::kIsZeroSum) {
      std::size_t mr = std::max<std::size_t>(8, sv / 12);
      std::ranges::sort(st_, [&](const ActionStats &a, const ActionStats &b) {
        bool ra = a.visits >= mr, rb = b.visits >= mr;
        if (ra != rb)
          return ra;
        if (ra && rb) {
          double la = a.ci.mean - 0.5 * a.ci.std_dev,
                 lb = b.ci.mean - 0.5 * b.ci.std_dev;
          if (std::abs(la - lb) > 1e-9)
            return la > lb;
        }
        return a.visits > b.visits;
      });
    } else {
      std::ranges::sort(st_, [](const ActionStats &a, const ActionStats &b) {
        if constexpr (Env::kIsZeroSum) {
          auto tr = [](const ActionStats &s) {
            return !s.solved_for_mover
                       ? 0.75
                       : (*s.solved_for_mover >= 1 - 1e-9
                              ? 2.0
                              : (*s.solved_for_mover <= 1e-9
                                     ? 0.0
                                     : 0.75 + *s.solved_for_mover * 0.2));
          };
          if (std::abs(tr(a) - tr(b)) > 1e-9)
            return tr(a) > tr(b);
        }
        return a.visits > b.visits;
      });
    }
    return st_.front().action;
  }
  const std::vector<ActionStats> &root_stats() const noexcept { return st_; }
  std::size_t root_expanded_count() const noexcept { return root_exp_; }
  std::size_t max_depth_reached() const noexcept { return max_d_; }

private:
  struct Worker {
    Config cfg;
    FastRNG rng;
    std::vector<Node> arena;
    std::size_t used = 0, max_d = 0, root_exp = 0;
    std::vector<Action> sl, su;
    std::vector<std::uint32_t> sc;
    std::vector<ActionStats> stats;
    Worker(Config c, std::uint64_t seed) : cfg(c), rng(seed) {
      sl.reserve(96);
      su.reserve(96);
      sc.reserve(96);
    }
    std::uint32_t alloc() {
      auto id = std::uint32_t(used++);
      arena[id].reset();
      return id;
    }
    double anchor(const Node &u, int mv) const noexcept {
      double m = u.belief.mean();
      return (!Env::kIsZeroSum || mv == u.jm_player) ? m : (1.0 - m);
    }
    std::uint32_t expand(std::uint32_t pid, Env &env, Action act, double amu,
                         double p) {
      int mv = env.current_player();
      env.step(act);
      std::uint32_t cid = alloc();
      const Node &pa = arena[pid];
      Node &ch = arena[cid];
      ch.action = act;
      ch.parent = pid;
      ch.jm_player = mv;
      ch.to_move = env.current_player();
      ch.depth = pa.depth + 1;
      ch.belief.init_child(amu, cfg.schedule.n0_child(p, pa.n),
                           pa.belief.var_scale());
      if constexpr (!kStoch) {
        ch.terminal = env.is_terminal();
        if (!ch.terminal) {
          ch.untried = env.legal_actions();
          if (ch.untried.empty())
            ch.terminal = true;
        }
      }
      arena[pid].children.push_back(cid);
      return cid;
    }
    Action pick(const Env &env, std::vector<Action> &pool) noexcept {
      if constexpr (requires(const Env &e, std::span<const Action> c) {
                      e.pick_best_heuristic(c);
                    })
        return env.pick_best_heuristic(pool);
      if constexpr (!kOrd)
        std::swap(pool[rng() % pool.size()], pool.back());
      Action a = pool.back();
      pool.pop_back();
      return a;
    }
    std::uint32_t select(std::uint32_t rid, Env &env, double p, double tau) {
      std::uint32_t id = rid;
      while (!arena[id].terminal) {
        if constexpr (kStoch) {
          if (env.is_terminal())
            return id;
          sl.clear();
          if constexpr (requires(const Env &e, std::vector<Action> &o) {
                          e.fill_legal_actions(o);
                        })
            env.fill_legal_actions(sl);
          else
            sl = env.legal_actions();
          if (sl.empty())
            return id;
          sc.clear();
          su.clear();
          std::size_t lv = 0;
          std::array<std::uint64_t, 2> sm{};
          std::uint8_t pm = 0;
          if constexpr (requires(const Action &a) { a.piece; })
            for (const auto &a : sl)
              pm |= std::uint8_t(1U << a.piece);
          for (std::uint32_t cid : arena[id].children) {
            const Action &ca = arena[cid].action;
            if constexpr (requires(const Action &a) { a.piece; })
              if (!(pm & (1U << ca.piece)))
                continue;
            for (std::size_t k = 0; k < sl.size(); ++k)
              if (sl[k] == ca) {
                sc.push_back(cid);
                lv += arena[cid].n;
                if (k < 128)
                  sm[k >> 6] |= (1ULL << (k & 63U));
                break;
              }
          }
          for (std::size_t k = 0; k < sl.size(); ++k) {
            if (k < 128) {
              if (!(sm[k >> 6] & (1ULL << (k & 63U))))
                su.push_back(sl[k]);
            } else if (std::ranges::none_of(sc, [&](std::uint32_t cid) {
                         return arena[cid].action == sl[k];
                       }))
              su.push_back(sl[k]);
          }
          double amu = anchor(arena[id], env.current_player());
          if (sc.empty())
            return expand(id, env, pick(env, su), amu, p);
          bool ce = !su.empty() && sc.size() < cfg.schedule.pw_limit(lv);
          if (rng.u01() <
              cfg.schedule.anytime_eps_coef / std::sqrt(double(lv) + 1.0)) {
            if (ce)
              return expand(id, env, pick(env, su), amu, p);
            std::uint32_t rc = sc[rng() % sc.size()];
            env.step(arena[rc].action);
            id = rc;
            continue;
          }
          double kap = cfg.schedule.kappa(p, lv), bs = -1e30;
          std::uint32_t best = UINT32_MAX;
          for (std::uint32_t cid : sc) {
            const Node &ch = arena[cid];
            double lam = ch.n / (ch.n + kap),
                   v = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
            if (v > bs) {
              bs = v;
              best = cid;
            }
          }
          if (ce) {
            Belief<kCont> mt;
            mt.init_child(amu, cfg.schedule.n0_meta(p),
                          arena[id].belief.var_scale());
            if ((1.0 / (1.0 + kap)) * mt.sample(rng, 1.0) +
                    (1.0 - 1.0 / (1.0 + kap)) * amu >
                bs)
              return expand(id, env, pick(env, su), amu, p);
          }
          env.step(arena[best].action);
          id = best;
        } else {
          Node &cur = arena[id];
          if constexpr (Env::kIsZeroSum)
            if (cur.solved)
              return id;
          double amu = anchor(cur, cur.to_move);
          if (cur.children.empty())
            return expand(id, env, pick(env, cur.untried), amu, p);
          bool ce = !cur.untried.empty() &&
                    cur.children.size() < cfg.schedule.pw_limit(cur.n),
               eh = rng.u01() < cfg.schedule.anytime_eps_coef /
                                    std::sqrt(double(cur.n) + 1.0);
          if (eh && ce)
            return expand(id, env, pick(env, cur.untried), amu, p);
          double kap = cfg.schedule.kappa(p, cur.n), bs = -1e30;
          std::uint32_t best = UINT32_MAX;
          sc.clear();
          for (std::uint32_t cid : cur.children) {
            const Node &ch = arena[cid];
            if constexpr (Env::kIsZeroSum)
              if (ch.solved &&
                  ((ch.jm_player == cur.to_move) ? *ch.solved
                                                 : (1.0 - *ch.solved)) <= 1e-9)
                continue;
            sc.push_back(cid);
            double lam = ch.n / (ch.n + kap),
                   v = lam * ch.belief.sample(rng, tau) + (1.0 - lam) * amu;
            if (v > bs) {
              bs = v;
              best = cid;
            }
          }
          if (sc.empty())
            return cur.untried.empty()
                       ? id
                       : expand(id, env, pick(env, cur.untried), amu, p);
          if (eh) {
            std::uint32_t rc = sc[rng() % sc.size()];
            env.step(arena[rc].action);
            id = rc;
            continue;
          }
          if (ce) {
            Belief<kCont> mt;
            mt.init_child(amu, cfg.schedule.n0_meta(p), cur.belief.var_scale());
            if ((1.0 / (1.0 + kap)) * mt.sample(rng, 1.0) +
                    (1.0 - 1.0 / (1.0 + kap)) * amu >
                bs)
              return expand(id, env, pick(env, cur.untried), amu, p);
          }
          env.step(arena[best].action);
          id = best;
        }
      }
      return id;
    }
    void run(const Env &root_env, std::size_t budget) {
      if (arena.size() < budget + 2)
        arena.resize(budget + 2);
      used = 0;
      max_d = 0;
      std::uint32_t rid = alloc();
      Node &rt = arena[rid];
      rt.to_move = root_env.current_player();
      rt.jm_player = Env::kIsZeroSum ? (1 - rt.to_move) : 0;
      rt.belief.init_root();
      rt.terminal = root_env.is_terminal();
      if constexpr (!kStoch)
        rt.untried = root_env.legal_actions();
      for (std::size_t t = 0; t < budget; ++t) {
        if constexpr (Env::kIsZeroSum && !kStoch)
          if (arena[rid].solved)
            break;
        double p = (budget <= 1) ? 0.0
                                 : std::clamp(double(t) / double(budget), 0.0,
                                              1.0 - 1e-6);
        Env sim = root_env;
        if constexpr (requires(Env &e, std::uint64_t s) { e.set_seed(s); })
          sim.set_seed(rng());
        std::uint32_t lid = select(rid, sim, p, cfg.schedule.tau(p));
        max_d = std::max(max_d, arena[lid].depth);
        double r0 = 0.0;
        if constexpr (Env::kIsZeroSum && !kStoch) {
          if (arena[lid].solved)
            r0 = (arena[lid].jm_player == 0) ? *arena[lid].solved
                                             : (1.0 - *arena[lid].solved);
          else {
            for (std::size_t s = 0;
                 !sim.is_terminal() && s < cfg.rollout_max_depth; ++s)
              sim.step(sim.rollout_action(rng));
            r0 = std::clamp(sim.evaluate_p0(), 0.0, 1.0);
          }
          if (arena[lid].terminal && !arena[lid].solved)
            arena[lid].solved = (arena[lid].jm_player == 0) ? r0 : (1.0 - r0);
        } else {
          for (std::size_t s = 0;
               !sim.is_terminal() && s < cfg.rollout_max_depth; ++s)
            sim.step(sim.rollout_action(rng));
          r0 = kCont ? sim.evaluate_p0()
                     : std::clamp(sim.evaluate_p0(), 0.0, 1.0);
        }
        for (std::uint32_t cid = lid; cid != UINT32_MAX;
             cid = arena[cid].parent) {
          Node &u = arena[cid];
          u.belief.update((Env::kIsZeroSum && u.jm_player != 0) ? (1.0 - r0)
                                                                : r0);
          u.n += 1;
          if constexpr (Env::kIsZeroSum && !kStoch)
            if (!u.terminal && !u.solved && !u.children.empty()) {
              bool win = false, all = u.untried.empty();
              double mx = -1.0;
              for (std::uint32_t ch : u.children) {
                if (!arena[ch].solved) {
                  all = false;
                  continue;
                }
                double vm = (arena[ch].jm_player == u.to_move)
                                ? *arena[ch].solved
                                : (1.0 - *arena[ch].solved);
                if (vm >= 1.0 - 1e-9) {
                  win = true;
                  break;
                }
                mx = std::max(mx, vm);
              }
              if (win)
                u.solved = (u.jm_player == u.to_move) ? 1.0 : 0.0;
              else if (all)
                u.solved = (u.jm_player == u.to_move) ? mx : (1.0 - mx);
            }
        }
      }
      root_exp = arena[rid].children.size();
      stats.clear();
      for (std::uint32_t cid : arena[rid].children) {
        const Node &ch = arena[cid];
        std::optional<double> sv;
        if (ch.solved)
          sv = (ch.jm_player == arena[rid].to_move) ? *ch.solved
                                                    : (1.0 - *ch.solved);
        stats.push_back({ch.action, ch.n, ch.belief.ci95(), sv, ch.belief});
      }
    }
  };
  Config cfg_;
  ThreadPool *pool_;
  std::vector<Worker> ws_;
  std::vector<ActionStats> st_;
  std::size_t max_d_ = 0, root_exp_ = 0;
};

template <GameEnv Env> class StandardUCT {
public:
  using Action = typename Env::Action;
  struct N {
    Action a{};
    N *p = nullptr;
    std::size_t d = 0, n = 0;
    double s = 0;
    bool term = false;
    std::vector<Action> u;
    std::vector<std::unique_ptr<N>> c;
  };
  explicit StandardUCT(double c = 1.414, std::uint64_t seed = 42)
      : c_(c), rng_(seed) {}
  Action search(const Env &root_env, std::size_t budget) {
    auto root = std::make_unique<N>();
    root->term = root_env.is_terminal();
    root->u = root_env.legal_actions();
    md_ = 0;
    for (std::size_t t = 0; t < budget; ++t) {
      Env env = root_env;
      N *cur = root.get();
      while (!cur->term) {
        if (!cur->u.empty()) {
          Action a = cur->u.back();
          cur->u.pop_back();
          env.step(a);
          auto ch = std::make_unique<N>();
          ch->a = a;
          ch->p = cur;
          ch->d = cur->d + 1;
          ch->term = env.is_terminal();
          if (!ch->term)
            ch->u = env.legal_actions();
          cur = ch.get();
          cur->p->c.push_back(std::move(ch));
          break;
        }
        double ln = std::log(double(cur->n)), bs = -1e18;
        N *bn = nullptr;
        for (auto &ch : cur->c) {
          double v = ch->s / ch->n + c_ * std::sqrt(ln / ch->n);
          if (v > bs) {
            bs = v;
            bn = ch.get();
          }
        }
        env.step(bn->a);
        cur = bn;
      }
      md_ = std::max(md_, cur->d);
      for (std::size_t s = 0; !env.is_terminal() && s < 64; ++s)
        env.step(env.rollout_action(rng_));
      double r = env.evaluate_p0();
      for (; cur; cur = cur->p) {
        cur->s += r;
        cur->n += 1;
      }
    }
    re_ = root->c.size();
    return (*std::ranges::max_element(root->c, {},
                                      [](const auto &x) { return x->n; }))
        ->a;
  }
  std::size_t root_expanded_count() const noexcept { return re_; }
  std::size_t max_depth_reached() const noexcept { return md_; }

private:
  double c_;
  FastRNG rng_;
  std::size_t re_ = 0, md_ = 0;
};
} // namespace hb_mcts

// ========================== 基准 1-5 (独立 namespace + 全一步一景)
// ==========================
namespace bench_mdp {
struct MDP {
  using Action = int;
  static constexpr bool kIsZeroSum = false, kOrderedActions = true;
  std::size_t d = 0, g = 0;
  bool tr = false;
  std::uint64_t h = 17;
  bool is_terminal() const noexcept { return d >= 5 || tr; }
  int current_player() const noexcept { return 0; }
  std::vector<int> legal_actions() const {
    std::vector<int> a;
    a.reserve(250);
    for (int i = 249; i >= 2; --i)
      a.push_back(i);
    a.insert(a.end() - 14, 0);
    a.push_back(1);
    return a;
  }
  void step(int a) {
    h = h * 1315423911ULL + std::uint64_t(a + 1);
    if (!d && a == 1) {
      tr = true;
      ++d;
      return;
    }
    if (!a)
      ++g;
    ++d;
  }
  int rollout_action(hb_mcts::FastRNG &r) const { return int(r() % 250); }
  double evaluate_p0() const noexcept {
    return tr ? (((h >> 8) % 5ULL) ? 0.0 : 1.0)
              : (g == 5 ? 0.9
                        : (g >= 3 ? 0.65
                                  : 0.2 + 0.06 * g + double(h % 21) * 0.005));
  }
};
inline void run() {
  using namespace hb_mcts;
  std::cout << "=== Benchmark 1: Large-Branching Trap MDP (B=250, Depth=5, "
               "Budget=3000) ===\n";
  MDP e;
  StandardUCT<MDP> uct(1.414, 123);
  auto t0 = std::chrono::steady_clock::now();
  int uc = uct.search(e, 3000);
  auto ums = std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count();
  std::cout << std::format("[Standard UCT]  best={} (opt=0,trap=1), "
                           "exp={}/250, max_d={}, time={}ms\n",
                           uc, uct.root_expanded_count(),
                           uct.max_depth_reached(), ums);
  MCTSEngine<MDP>::Config c{.seed = 123};
  c.schedule.pw_coef = 4.6;
  MCTSEngine<MDP> m(c);
  t0 = std::chrono::steady_clock::now();
  int hc = m.search(e, 3000);
  auto hms = std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count();
  std::cout << std::format(
      "[PW-HBTS-MCTS]  best={} (opt=0,trap=1), exp={}/250, max_d={}, "
      "time={}ms\n  Top-5 root children:\n",
      hc, m.root_expanded_count(), m.max_depth_reached(), hms);
  for (const auto &s : m.root_stats() | std::views::take(5))
    std::cout << std::format("    action={:3d} | visits={:4d} | mean={:.4f} | "
                             "sd={:.4f} | 95%CI=[{:.4f}, {:.4f}]\n",
                             s.action, s.visits, s.ci.mean, s.ci.std_dev,
                             s.ci.lower_95, s.ci.upper_95);
}
} // namespace bench_mdp

namespace bench_nim {
struct Nim {
  struct Action {
    std::size_t pile = 0;
    int remove = 1;
    bool operator==(const Action &) const = default;
  };
  static constexpr bool kIsZeroSum = true;
  std::vector<int> p;
  int pl = 0;
  bool is_terminal() const noexcept {
    return std::ranges::all_of(p, [](int x) { return !x; });
  }
  int current_player() const noexcept { return pl; }
  std::vector<Action> legal_actions() const {
    std::vector<Action> a;
    for (std::size_t i = 0; i < p.size(); ++i)
      for (int r = 1; r <= p[i]; ++r)
        a.push_back({i, r});
    return a;
  }
  void step(Action a) {
    p[a.pile] -= a.remove;
    pl = 1 - pl;
  }
  Action rollout_action(hb_mcts::FastRNG &r) const {
    auto a = legal_actions();
    return a[r() % a.size()];
  }
  double evaluate_p0() const noexcept { return pl ? 1.0 : 0.0; }
  int nim_sum(Action a) const noexcept {
    int s = 0;
    for (std::size_t i = 0; i < p.size(); ++i)
      s ^= (p[i] - (i == a.pile ? a.remove : 0));
    return s;
  }
};
inline void run() {
  using namespace hb_mcts;
  std::cout << "\n=== Benchmark 2: Two-Player Zero-Sum Nim(3, 4, 8) "
               "(Budget=60000) ===\n";
  Nim n{{3, 4, 8}};
  MCTSEngine<Nim> m({.seed = 999});
  auto t0 = std::chrono::steady_clock::now();
  auto b = m.search(n, 60000);
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
  std::cout << std::format("[PW-HBTS-MCTS] chosen=({}, rm {}), nim_sum={} "
                           "(0=opt), time={}ms\n  Top-10 moves:\n",
                           b.pile, b.remove, n.nim_sum(b), ms);
  for (const auto &s : m.root_stats() | std::views::take(10)) {
    std::string_view tag =
        !s.solved_for_mover
            ? "UNSOLVED"
            : (*s.solved_for_mover >= 1 - 1e-9
                   ? "PROVEN_WIN"
                   : (*s.solved_for_mover <= 1e-9 ? "PROVEN_LOSS"
                                                  : "PROVEN_DRAW"));
    std::cout << std::format(
        "    (pile={}, rm={:2d}) | {:>11} | visits={:5d} | mean={:.4f} | "
        "95%CI=[{:.4f}, {:.4f}] | nim_sum={}\n",
        s.action.pile, s.action.remove, tag, s.visits, s.ci.mean, s.ci.lower_95,
        s.ci.upper_95, n.nim_sum(s.action));
  }
}
} // namespace bench_nim

namespace bench_ttt {
struct TTT {
  using Action = int;
  static constexpr bool kIsZeroSum = true;
  std::array<int, 9> b{-1, -1, -1, -1, -1, -1, -1, -1, -1};
  int p = 0, w = -1;
  std::size_t m = 0;
  bool is_terminal() const noexcept { return w != -1 || m == 9; }
  int current_player() const noexcept { return p; }
  std::vector<int> legal_actions() const {
    std::vector<int> a;
    if (!is_terminal())
      for (int i = 0; i < 9; ++i)
        if (b[i] == -1)
          a.push_back(i);
    return a;
  }
  void step(int a) {
    b[a] = p;
    ++m;
    p = 1 - p;
    static constexpr int L[8][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6},
                                    {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6}};
    for (auto &l : L)
      if (b[l[0]] != -1 && b[l[0]] == b[l[1]] && b[l[0]] == b[l[2]])
        w = b[l[0]];
  }
  int rollout_action(hb_mcts::FastRNG &r) const {
    auto a = legal_actions();
    return a[r() % a.size()];
  }
  double evaluate_p0() const noexcept {
    return w == 0 ? 1.0 : (w == 1 ? 0.0 : 0.5);
  }
  void print(std::optional<int> last = std::nullopt) const {
    std::cout << "     0   1   2\n   +---+---+---+\n";
    for (int r = 0; r < 3; ++r) {
      std::string s = std::format(" {} |", r);
      for (int c = 0; c < 3; ++c) {
        int i = r * 3 + c;
        char ch = b[i] == 0 ? 'X' : (b[i] == 1 ? 'O' : '.');
        s += (last && *last == i) ? std::format("[{}]|", ch)
                                  : std::format(" {} |", ch);
      }
      std::cout << std::format("{}\n   +---+---+---+\n", s);
    }
  }
};
inline void run() {
  using namespace hb_mcts;
  std::cout << "\n=== Benchmark 3: Tic-Tac-Toe Self-Play (Step-by-Step) "
               "===\nInitial Board:\n";
  TTT g;
  g.print();
  MCTSEngine<TTT> ax({.seed = 101}), ao({.seed = 202});
  for (std::size_t t = 1; !g.is_terminal(); ++t) {
    int pl = g.current_player();
    auto &ag = pl ? ao : ax;
    int mv = ag.search(g, 2000);
    const auto &st = ag.root_stats();
    g.step(mv);
    std::string sv =
        st[0].solved_for_mover
            ? std::format(" | SOLVED={:.4f}", *st[0].solved_for_mover)
            : "";
    std::cout << std::format(
        "\n[Turn {}] {} plays ({},{}) | visits={}/2000 | est={:.4f} | "
        "95%CI=[{:.4f},{:.4f}]{}\n  Candidates: ",
        t, (pl ? 'O' : 'X'), mv / 3, mv % 3, st[0].visits, st[0].ci.mean,
        st[0].ci.lower_95, st[0].ci.upper_95, sv);
    for (const auto &c : st | std::views::take(3))
      std::cout << std::format("({},{})[n={},mu={:.4f}] ", c.action / 3,
                               c.action % 3, c.visits, c.ci.mean);
    std::cout << "\n";
    g.print(mv);
  }
  std::cout << std::format(
      "\n=== Tic-Tac-Toe Over: {} ===\n",
      g.w == 0 ? "X Wins" : (g.w == 1 ? "O Wins" : "Draw (Equilibrium)!"));
}
} // namespace bench_ttt

namespace bench_2048 {
class Game2048 {
public:
  using Action = int;
  static constexpr bool kIsZeroSum = false, kContinuousReward = true,
                        kIsStochastic = true;
  struct Tables {
    std::array<std::uint16_t, 65536> rl{}, rr{};
    std::array<std::uint32_t, 65536> rsc{};
    std::array<std::uint8_t, 65536> remp{}, rmx{};
    std::array<std::array<double, 65536>, 4> rsnk{};
    std::array<double, 65536> rms{};
    Tables() {
      static constexpr double W[4][4] = {{65536, 32768, 16384, 8192},
                                         {512, 1024, 2048, 4096},
                                         {256, 128, 64, 32},
                                         {2, 4, 8, 16}};
      for (std::uint32_t row = 0; row < 65536; ++row) {
        std::array<int, 4> l{int(row & 15), int((row >> 4) & 15),
                             int((row >> 8) & 15), int((row >> 12) & 15)};
        std::uint8_t e = 0, mx = 0;
        int mg = 0, pv = 0;
        double sm = 0;
        for (int c = 0; c < 4; ++c) {
          if (!l[c])
            ++e;
          else {
            mx = std::max(mx, std::uint8_t(l[c]));
            if (pv == l[c])
              ++mg;
            pv = l[c];
          }
          if (c && l[c] && l[c - 1])
            sm += std::abs(l[c] - l[c - 1]) *
                  double(1U << std::max(l[c], l[c - 1]));
        }
        remp[row] = e;
        rmx[row] = mx;
        rms[row] = mg * 200000.0 - sm * 800.0;
        for (int r = 0; r < 4; ++r)
          for (int c = 0; c < 4; ++c)
            if (l[c])
              rsnk[r][row] += double(1ULL << l[c]) * W[r][c];
        auto sl = [](std::array<int, 4> a, std::uint32_t &sc) {
          int cp[4]{}, p = 0, o[4]{}, op = 0;
          for (int v : a)
            if (v)
              cp[p++] = v;
          for (int i = 0; i < p; ++i) {
            if (i + 1 < p && cp[i] == cp[i + 1] && cp[i] < 15) {
              int m = cp[i] + 1;
              o[op++] = m;
              sc += 1U << m;
              ++i;
            } else
              o[op++] = cp[i];
          }
          return std::uint16_t(o[0] | (o[1] << 4) | (o[2] << 8) | (o[3] << 12));
        };
        auto rev = [](std::uint16_t r) {
          return std::uint16_t(((r & 15) << 12) | ((r & 0xF0) << 4) |
                               ((r & 0xF00) >> 4) | ((r & 0xF000) >> 12));
        };
        std::uint32_t sc = 0, d = 0;
        rl[row] = sl(l, sc);
        rsc[row] = sc;
        std::uint16_t rv = rev(row);
        rr[row] = rev(sl({int(rv & 15), int((rv >> 4) & 15),
                          int((rv >> 8) & 15), int((rv >> 12) & 15)},
                         d));
      }
    }
  };
  static const Tables &tables() {
    static const Tables t;
    return t;
  }
  explicit Game2048(std::uint64_t seed = 2048ULL) : rng_(seed) {
    (void)tables();
    spawn();
    spawn();
  }
  void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
  bool is_terminal() const noexcept {
    for (int d = 0; d < 4; ++d)
      if (slide(d, b_).first != b_)
        return false;
    return true;
  }
  int current_player() const noexcept { return 0; }
  void fill_legal_actions(std::vector<int> &out) const {
    for (int d = 0; d < 4; ++d)
      if (slide(d, b_).first != b_)
        out.push_back(d);
  }
  std::vector<int> legal_actions() const {
    std::vector<int> a;
    a.reserve(4);
    fill_legal_actions(a);
    return a;
  }
  void step(int a) {
    auto [nb, g] = slide(a, b_);
    b_ = nb;
    sc_ += g;
    spawn();
  }
  int rollout_action(hb_mcts::FastRNG &rng) const {
    int a[4], n = 0, ba = 0;
    double bh = -1e30;
    for (int d = 0; d < 4; ++d)
      if (slide(d, b_).first != b_)
        a[n++] = d;
    if (n == 1)
      return a[0];
    if (!(rng() & 63ULL))
      return a[rng() % n];
    for (int i = 0; i < n; ++i) {
      auto [nb, g] = slide(a[i], b_);
      double h = heur(nb) + g * 2000.0;
      if (h > bh) {
        bh = h;
        ba = a[i];
      }
    }
    return ba;
  }
  double evaluate_p0() const noexcept {
    return is_terminal() ? -100.0 : heur(b_) / 1e6;
  }
  int max_tile() const noexcept {
    int m = 0;
    for (int i = 0; i < 16; ++i)
      m = std::max(m, int((b_ >> (i * 4)) & 15));
    return m ? (1 << m) : 0;
  }
  std::uint64_t score() const noexcept { return sc_; }
  static constexpr std::string_view aname(int a) noexcept {
    constexpr std::array<std::string_view, 4> N{"UP", "DOWN", "LEFT", "RIGHT"};
    return N[a & 3];
  }
  void print() const {
    std::cout << "  +------+------+------+------+\n";
    for (int r = 0; r < 4; ++r) {
      std::string s = "  |";
      for (int c = 0; c < 4; ++c) {
        int k = int((b_ >> ((r * 4 + c) * 4)) & 15);
        s += k ? std::format("{:5d} |", 1 << k) : "   .  |";
      }
      std::cout << std::format("{}\n  +------+------+------+------+\n", s);
    }
  }

private:
  std::uint64_t b_ = 0, sc_ = 0;
  hb_mcts::FastRNG rng_;
  void spawn() noexcept {
    int e[16], c = 0;
    for (int i = 0; i < 16; ++i)
      if (!((b_ >> (i * 4)) & 15))
        e[c++] = i;
    if (c)
      b_ |= (((!(rng_() % 10ULL)) ? 2ULL : 1ULL) << (e[rng_() % c] * 4));
  }
  static std::uint64_t tr(std::uint64_t x) noexcept {
    std::uint64_t a = (x & 0xF0F00F0FF0F00F0FULL) |
                      ((x & 0x0000F0F00000F0F0ULL) << 12) |
                      ((x & 0x0F0F00000F0F0000ULL) >> 12);
    return (a & 0xFF00FF0000FF00FFULL) | ((a & 0x00FF00FF00000000ULL) >> 24) |
           ((a & 0x00000000FF00FF00ULL) << 24);
  }
  static std::pair<std::uint64_t, std::uint32_t>
  slide(int d, std::uint64_t b) noexcept {
    const auto &t = tables();
    std::uint64_t res = 0;
    std::uint32_t g = 0;
    if (d >= 2) {
      for (int r = 0; r < 4; ++r) {
        auto rw = std::uint16_t((b >> (r * 16)) & 0xFFFF);
        res |= std::uint64_t(d == 2 ? t.rl[rw] : t.rr[rw]) << (r * 16);
        g += t.rsc[rw];
      }
    } else {
      std::uint64_t tb = tr(b), ts = 0;
      for (int c = 0; c < 4; ++c) {
        auto cl = std::uint16_t((tb >> (c * 16)) & 0xFFFF);
        ts |= std::uint64_t(d == 0 ? t.rl[cl] : t.rr[cl]) << (c * 16);
        g += t.rsc[cl];
      }
      res = tr(ts);
    }
    return {res, g};
  }
  static double heur(std::uint64_t b) noexcept {
    const auto &t = tables();
    std::uint64_t tb = tr(b);
    double sn = 0, ms = 0;
    int emp = 0;
    std::uint8_t mx = 0;
    for (int i = 0; i < 4; ++i) {
      auto r = std::uint16_t((b >> (i * 16)) & 0xFFFF),
           c = std::uint16_t((tb >> (i * 16)) & 0xFFFF);
      sn += t.rsnk[i][r];
      ms += t.rms[r] + t.rms[c];
      emp += t.remp[r];
      mx = std::max(mx, t.rmx[r]);
    }
    return sn + ms +
           emp * (100000.0 + (mx ? double(1ULL << mx) : 0.0) * 1200.0);
  }
};
inline void run(hb_mcts::ThreadPool &pool) {
  using namespace hb_mcts;
  std::cout << std::format("\n=== Benchmark 4: 2048 Challenge "
                           "(Budget=2000/move, {} threads) ===\nInitial:\n",
                           pool.size());
  Game2048 g(20252048ULL);
  g.print();
  MCTSEngine<Game2048> ag({.rollout_max_depth = 4, .seed = 77777ULL}, &pool);
  int bt = g.max_tile();
  std::size_t mv_cnt = 0;
  auto t0 = std::chrono::steady_clock::now();
  while (!g.is_terminal()) {
    int mv = ag.search(g, 2000);
    const auto &top = ag.root_stats().front();
    g.step(mv);
    ++mv_cnt;
    if (g.max_tile() > bt && (bt = g.max_tile()) >= 128) {
      std::cout << std::format(
          "\n[2048] Tile {} @ #{} | score={} | {} | n={}/2000 | mu={:.4f} | "
          "95%CI=[{:.4f},{:.4f}]\n",
          bt, mv_cnt, g.score(), Game2048::aname(mv), top.visits, top.ci.mean,
          top.ci.lower_95, top.ci.upper_95);
      g.print();
    }
  }
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
  std::cout << "\n=== 2048 Game Over ===\n";
  g.print();
  std::cout << std::format(
      "MaxTile: {} {} | Score={} | Moves={} | Time={}ms ({:.4f} ms/move)\n",
      g.max_tile(), g.max_tile() >= 2048 ? "[PASSED!]" : "[FAILED]", g.score(),
      mv_cnt, ms, double(ms) / mv_cnt);
}
} // namespace bench_2048

namespace bench_tetris_marathon {
struct Cell {
  std::int8_t dx, dy;
};
struct NormShape {
  std::uint8_t width = 0;
  std::array<Cell, 4> cells{};
};
struct MTab {
  std::array<std::uint8_t, 7> cnt{};
  std::array<std::array<NormShape, 4>, 7> sh{};
};
consteval MTab build_mtab() {
  constexpr std::array<std::array<Cell, 4>, 7> B = {
      {{{{0, 0}, {1, 0}, {2, 0}, {3, 0}}},
       {{{0, 0}, {1, 0}, {0, 1}, {1, 1}}},
       {{{0, 0}, {1, 0}, {2, 0}, {1, 1}}},
       {{{0, 0}, {1, 0}, {1, 1}, {2, 1}}},
       {{{1, 0}, {2, 0}, {0, 1}, {1, 1}}},
       {{{0, 0}, {1, 0}, {2, 0}, {0, 1}}},
       {{{0, 0}, {1, 0}, {2, 0}, {2, 1}}}}};
  MTab t{.cnt = {2, 1, 4, 2, 2, 4, 4}};
  for (int p = 0; p < 7; ++p) {
    auto cur = B[p];
    for (int r = 0; r < t.cnt[p]; ++r) {
      std::int8_t mx = 10, my = 10, rx = -10;
      for (auto c : cur) {
        mx = std::min(mx, c.dx);
        my = std::min(my, c.dy);
      }
      NormShape ns{};
      for (int i = 0; i < 4; ++i) {
        ns.cells[i] = {std::int8_t(cur[i].dx - mx),
                       std::int8_t(cur[i].dy - my)};
        rx = std::max(rx, ns.cells[i].dx);
      }
      ns.width = std::uint8_t(rx + 1);
      t.sh[p][r] = ns;
      for (auto &c : cur)
        c = {c.dy, std::int8_t(-c.dx)};
    }
  }
  return t;
}
inline constexpr MTab kS = build_mtab();
class TetrisGame {
public:
  static constexpr int kW = 10, kH = 20;
  struct Action {
    std::uint8_t piece = 0, rot = 0, col = 0;
    bool operator==(const Action &) const = default;
  };
  static constexpr bool kIsZeroSum = false, kContinuousReward = true,
                        kIsStochastic = true;
  explicit TetrisGame(std::size_t tg = 1000, std::uint64_t sd = 1337ULL)
      : tg_(tg), rng_(sd) {
    cur_ = draw();
  }
  void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
  bool is_terminal() const noexcept { return to_ || ln_ >= tg_; }
  int current_player() const noexcept { return 0; }
  void fill_legal_actions(std::vector<Action> &out) const {
    if (is_terminal())
      return;
    for (std::uint8_t r = 0; r < kS.cnt[cur_]; ++r)
      for (int c = 0; c <= kW - kS.sh[cur_][r].width; ++c)
        if (can(cur_, r, c))
          out.push_back({cur_, r, std::uint8_t(c)});
  }
  std::vector<Action> legal_actions() const {
    std::vector<Action> a;
    a.reserve(34);
    fill_legal_actions(a);
    return a;
  }
  Action pick_best_heuristic(std::span<const Action> cs) const noexcept {
    Action ba = cs.front();
    double bv = -1e30;
    for (const auto &a : cs) {
      double v = qeval(a);
      if (v > bv) {
        bv = v;
        ba = a;
      }
    }
    return ba;
  }
  void step(Action act) {
    const auto &sh = kS.sh[act.piece][act.rot];
    int dr = drop(sh, act.col);
    for (auto [dx, dy] : sh.cells)
      if (dr + dy >= kH) {
        to_ = true;
        return;
      }
    for (auto [dx, dy] : sh.cells)
      rw_[dr + dy] |= std::uint16_t(1U << (act.col + dx));
    std::size_t cl = 0;
    int wr = 0, lim = std::min(kH - 1, mh_ + 3);
    for (int rr = 0; rr <= lim; ++rr) {
      if (rw_[rr] == 0x3FFU)
        ++cl;
      else
        rw_[wr++] = rw_[rr];
    }
    while (wr <= lim)
      rw_[wr++] = 0;
    if (cl) {
      static constexpr std::uint64_t B[5] = {0, 100, 300, 500, 800};
      std::uint64_t g = B[std::min<std::size_t>(4, cl)] * (1ULL + ln_ / 10ULL);
      if (cl == 4) {
        if (b2b_)
          g = (g * 3ULL) / 2ULL;
        b2b_ = true;
        ++t4_;
      } else
        b2b_ = false;
      sc_ += g;
      ln_ += cl;
    }
    ++pc_;
    recomp();
    cur_ = draw();
    bool ok = false;
    for (std::uint8_t r = 0; r < kS.cnt[cur_] && !ok; ++r)
      for (int c = 0; c <= kW - kS.sh[cur_][r].width; ++c)
        if (can(cur_, r, c)) {
          ok = true;
          break;
        }
    if (!ok)
      to_ = true;
  }
  Action rollout_action(hb_mcts::FastRNG &r) const {
    auto a = legal_actions();
    return (r() & 63ULL) ? pick_best_heuristic(a) : a[r() % a.size()];
  }
  double evaluate_p0() const noexcept {
    return to_ ? -2000.0 : eval(rw_, ch_, mh_);
  }
  std::size_t lines() const noexcept { return ln_; }
  std::uint64_t score() const noexcept { return sc_; }
  std::size_t pieces() const noexcept { return pc_; }
  std::size_t t4() const noexcept { return t4_; }
  int mh() const noexcept { return mh_; }
  bool to() const noexcept { return to_; }
  static constexpr char pch(std::uint8_t p) noexcept {
    return "IOTSZJL"[p < 7 ? p : 0];
  }
  void print(int mr = 10) const {
    std::cout << "  +--------------------+\n";
    for (int r = std::min(kH - 1, std::max(mr - 1, mh_ + 1)); r >= 0; --r) {
      std::string s;
      for (int c = 0; c < kW; ++c)
        s += (((rw_[r] >> c) & 1U) ? "[]" : " .");
      std::cout << std::format("{:2d}|{}|\n", r + 1, s);
    }
    std::cout << "  +--------------------+\n" << std::flush;
  }

private:
  std::size_t tg_, ln_ = 0, pc_ = 0, t4_ = 0;
  std::uint64_t sc_ = 0;
  std::array<std::uint16_t, kH> rw_{};
  std::array<std::uint8_t, kW> ch_{};
  int mh_ = 0;
  std::uint8_t cur_ = 0, bag_ = 0x7FU;
  hb_mcts::FastRNG rng_;
  bool b2b_ = false, to_ = false;
  std::uint8_t draw() noexcept {
    if (!bag_)
      bag_ = 0x7FU;
    std::uint8_t av[7];
    int n = 0;
    for (std::uint8_t p = 0; p < 7; ++p)
      if (bag_ & (1U << p))
        av[n++] = p;
    std::uint8_t c = av[rng_() % n];
    bag_ &= std::uint8_t(~(1U << c));
    return c;
  }
  int drop(const NormShape &sh, int col) const noexcept {
    int d = 0;
    for (auto [dx, dy] : sh.cells)
      d = std::max(d, int(ch_[col + dx]) - int(dy));
    return d;
  }
  bool can(std::uint8_t p, std::uint8_t r, int col) const noexcept {
    const auto &sh = kS.sh[p][r];
    int d = drop(sh, col);
    for (auto [dx, dy] : sh.cells)
      if (d + dy >= kH)
        return false;
    return true;
  }
  void recomp() noexcept {
    ch_.fill(0);
    mh_ = 0;
    std::uint16_t rem = 0x3FFU;
    for (int r = kH - 1; r >= 0 && rem; --r)
      if (std::uint16_t h = rw_[r] & rem) {
        if (!mh_)
          mh_ = r + 1;
        for (int c = 0; c < kW; ++c)
          if (h & (1U << c))
            ch_[c] = std::uint8_t(r + 1);
        rem &= std::uint16_t(~h);
      }
  }
  double qeval(const Action &act) const noexcept {
    auto nr = rw_;
    const auto &sh = kS.sh[act.piece][act.rot];
    int dr = drop(sh, act.col), lt = mh_;
    for (auto [dx, dy] : sh.cells) {
      int rr = dr + dy;
      if (rr >= kH)
        return -2000.0;
      nr[rr] |= std::uint16_t(1U << (act.col + dx));
      lt = std::max(lt, rr + 1);
    }
    int wr = 0;
    for (int rr = 0; rr < lt; ++rr)
      if (nr[rr] != 0x3FFU)
        nr[wr++] = nr[rr];
    while (wr < lt)
      nr[wr++] = 0;
    std::array<std::uint8_t, kW> nc{};
    int nm = 0;
    std::uint16_t rem = 0x3FFU;
    for (int r = lt - 1; r >= 0 && rem; --r)
      if (std::uint16_t h = nr[r] & rem) {
        if (!nm)
          nm = r + 1;
        for (int c = 0; c < kW; ++c)
          if (h & (1U << c))
            nc[c] = std::uint8_t(r + 1);
        rem &= std::uint16_t(~h);
      }
    return eval(nr, nc, nm);
  }
  static double eval(const std::array<std::uint16_t, kH> &rw,
                     const std::array<std::uint8_t, kW> &ch, int mh) noexcept {
    int agg = 0, bmp = 0;
    for (int c = 0; c < kW; ++c) {
      agg += ch[c];
      if (c + 1 < kW)
        bmp += std::abs(int(ch[c]) - int(ch[c + 1]));
    }
    int ho = 0, rt = 0, ct = 0, wl = 0, wd[kW]{};
    std::uint16_t fa = 0, pv = 0;
    for (int r = std::min(kH - 1, mh); r >= 0; --r) {
      std::uint16_t row = rw[r];
      ho += std::popcount(std::uint16_t(fa & (~row) & 0x3FFU));
      fa |= row;
      std::uint16_t pd = std::uint16_t((row << 1) | 1U | (1U << 11));
      rt += std::popcount(std::uint16_t((pd ^ (pd >> 1)) & 0x7FFU));
      ct += std::popcount(std::uint16_t((row ^ pv) & 0x3FFU));
      pv = row;
      std::uint16_t wm = std::uint16_t((~row) & ((row << 1) | 1U) &
                                       ((row >> 1) | (1U << 9)) & 0x3FFU);
      if (wm) {
        for (int c = 0; c < kW; ++c) {
          if (wm & (1U << c))
            wl += ++wd[c];
          else
            wd[c] = 0;
        }
      } else
        std::fill(std::begin(wd), std::end(wd), 0);
    }
    return -0.60 * agg - 1.50 * mh - 0.45 * bmp - 24.0 * ho - 3.22 * rt -
           9.35 * (ct + std::popcount(std::uint16_t((pv ^ 0x3FFU) & 0x3FFU))) -
           3.39 * wl;
  }
};
inline void run(hb_mcts::ThreadPool &pool, std::size_t tg, std::size_t bgt) {
  using namespace hb_mcts;
  std::cout << std::format("\n=== Benchmark 5: Tetris {}-Line Marathon "
                           "(Budget={}/piece, {} threads) ===\n",
                           tg, bgt, pool.size());
  TetrisGame g(tg, 20250505ULL);
  MCTSEngine<TetrisGame>::Config cfg{.rollout_max_depth = 0, .seed = 88888ULL};
  cfg.schedule.n0_max = 8.0;
  cfg.schedule.pw_coef = 3.5;
  MCTSEngine<TetrisGame> ag(cfg, &pool);
  std::size_t step = std::clamp<std::size_t>(tg / 10, 250, 100000), nx = step;
  auto t0 = std::chrono::steady_clock::now();
  while (!g.is_terminal()) {
    auto mv = ag.search(g, bgt);
    const auto &st = ag.root_stats();
    auto ps = g.score();
    g.step(mv);
    auto pc = g.pieces();
    if (pc <= 10 || g.lines() >= nx || g.is_terminal()) {
      double el = std::max(1e-6, std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count()),
             lps = double(g.lines()) / el;
      double eta =
          (lps > 0 && g.lines() < tg) ? double(tg - g.lines()) / lps : 0.0;
      std::cout << std::format(
          "\n[Piece #{}] {}(r{},c{}) | Lines={}/{} | Score={} (+{}) | MaxH={} "
          "| {:.2f} l/s | ETA={:.1f}s ({:.2f}h)\n  n={}/{} | mu={:.4f} | "
          "95%CI=[{:.4f},{:.4f}]\n  Top-3: ",
          pc, TetrisGame::pch(mv.piece), mv.rot, mv.col, g.lines(), tg,
          g.score(), g.score() - ps, g.mh(), lps, eta, eta / 3600.0,
          st[0].visits, bgt, st[0].ci.mean, st[0].ci.lower_95,
          st[0].ci.upper_95);
      for (const auto &c : st | std::views::take(3))
        std::cout << std::format("(r{},c{})[n={},mu={:.2f}] ", c.action.rot,
                                 c.action.col, c.visits, c.ci.mean);
      std::cout << "\n";
      g.print(pc <= 10 ? 6 : 10);
      while (nx <= g.lines())
        nx += step;
    }
  }
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
  std::cout << std::format(
      "\n=== Marathon Finished: {} | Lines={} (4L={}) | Score={} | Pieces={} | "
      "{}ms ({:.4f} ms/pc) ===\n",
      (!g.to() && g.lines() >= tg ? "[PASSED!]" : "[FAILED]"), g.lines(),
      g.t4(), g.score(), g.pieces(), ms, double(ms) / g.pieces());
}
} // namespace bench_tetris_marathon

// ========================== 基准 6: Guideline 对战 + Pimpl NNUE
// ==========================
namespace bench_tetris_vs {

struct NNUEOut {
  float value = 0.0f, policy_logit = 0.0f;
};
struct NNUEAcc {
  alignas(32) std::array<std::int16_t, 256> v{};
};

class NNUEEngine {
public:
  NNUEEngine();
  ~NNUEEngine();
  NNUEEngine(NNUEEngine &&) noexcept;
  NNUEEngine &operator=(NNUEEngine &&) noexcept;
  bool load(std::string_view path);
  bool is_ready() const noexcept;
  void refresh_board(NNUEAcc &acc, const std::uint16_t rows[20],
                     int mh) const noexcept;
  void apply_row_delta(NNUEAcc &acc, int row, std::uint16_t om,
                       std::uint16_t nm) const noexcept;
  NNUEOut eval(const NNUEAcc &acc, std::uint8_t cur, std::uint8_t hold,
               const std::uint8_t nq[5], std::uint8_t b2b, std::uint8_t cmb,
               std::uint8_t pend, std::uint8_t mh,
               std::uint8_t meta) const noexcept;
  bool open_writer(std::string_view path);
  void write_sample(const std::uint16_t rows[20], std::uint8_t cur,
                    std::uint8_t hold, const std::uint8_t nq[5],
                    std::uint8_t b2b, std::uint8_t cmb, std::uint8_t pend,
                    std::uint8_t mh, std::uint8_t meta, float vt, float pt,
                    std::uint32_t gid);
  std::uint64_t close_writer();

private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

struct NNUEEngine::Impl {
  static constexpr std::uint32_t kM = 0x45554E4EU, kT = 0x54414454U, kV = 1U;
  static constexpr int kB = 4, kR = 1024, kC = 128, H1 = 256, H2 = 32, H3 = 32;
  bool ok = false;
  std::vector<std::int16_t> re, ce;
  alignas(32) std::array<std::int16_t, H1> b0{};
  alignas(32) std::array<std::array<std::int8_t, H1>, H2> w1{};
  alignas(32) std::array<std::int32_t, H2> b1{};
  alignas(32) std::array<std::array<std::int8_t, H2>, H3> w2{};
  alignas(32) std::array<std::int32_t, H3> b2{};
  alignas(32) std::array<std::int8_t, H3> vw{}, pw{};
  std::int32_t vb = 0, pb = 0;
#pragma pack(push, 1)
  struct Hdr {
    std::uint32_t m = kT, v = kV;
    std::uint64_t n = 0;
  };
  struct S64 {
    std::uint16_t rows[20]{};
    std::uint8_t cur = 0, hold = 7, nq[5]{}, b2b = 0, cmb = 0, pend = 0, mh = 0,
                 meta = 0;
    float vt = 0, pt = 0;
    std::uint32_t gid = 0;
  };
#pragma pack(pop)
  static_assert(sizeof(S64) == 64);
  std::ofstream wf;
  std::vector<S64> wb;
  std::uint64_t wc = 0;
  const std::int16_t *rp(int r, std::uint16_t m) const noexcept {
    return re.data() +
           ((std::size_t(std::min(kB - 1, r >> 2)) * kR + (m & 0x3FFU)) * H1);
  }
  void flush() {
    if (!wb.empty() && wf) {
      wf.write(reinterpret_cast<const char *>(wb.data()),
               std::streamsize(wb.size() * 64));
      wc += wb.size();
      wb.clear();
    }
  }
};
inline NNUEEngine::NNUEEngine() : p_(std::make_unique<Impl>()) {}
inline NNUEEngine::~NNUEEngine() {
  if (p_)
    (void)close_writer();
}
inline NNUEEngine::NNUEEngine(NNUEEngine &&) noexcept = default;
inline NNUEEngine &NNUEEngine::operator=(NNUEEngine &&) noexcept = default;
inline bool NNUEEngine::is_ready() const noexcept { return p_ && p_->ok; }
inline bool NNUEEngine::load(std::string_view path) {
  auto &d = *p_;
  std::ifstream f(std::string(path), std::ios::binary);
  if (!f)
    return false;
  std::uint32_t h[5]{};
  f.read(reinterpret_cast<char *>(h), 20);
  if (!f || h[0] != Impl::kM || h[1] != Impl::kV || h[2] != Impl::H1 ||
      h[3] != Impl::H2 || h[4] != Impl::H3)
    return false;
  d.re.resize(Impl::kB * Impl::kR * Impl::H1);
  d.ce.resize(Impl::kC * Impl::H1);
  auto rd = [&](void *ptr, std::size_t sz) {
    f.read(static_cast<char *>(ptr), std::streamsize(sz));
  };
  rd(d.re.data(), d.re.size() * 2);
  rd(d.ce.data(), d.ce.size() * 2);
  rd(d.b0.data(), sizeof(d.b0));
  rd(d.w1.data(), sizeof(d.w1));
  rd(d.b1.data(), sizeof(d.b1));
  rd(d.w2.data(), sizeof(d.w2));
  rd(d.b2.data(), sizeof(d.b2));
  rd(d.vw.data(), sizeof(d.vw));
  rd(&d.vb, 4);
  rd(d.pw.data(), sizeof(d.pw));
  rd(&d.pb, 4);
  return d.ok = static_cast<bool>(f);
}
inline void NNUEEngine::refresh_board(NNUEAcc &acc,
                                      const std::uint16_t rows[20],
                                      int mh) const noexcept {
  const auto &d = *p_;
  acc.v = d.b0;
  for (int r = 0, lim = std::min(20, mh); r < lim; ++r)
    if (rows[r]) {
      const auto *p = d.rp(r, rows[r]);
      for (int i = 0; i < Impl::H1; ++i)
        acc.v[i] = std::int16_t(acc.v[i] + p[i]);
    }
}
inline void NNUEEngine::apply_row_delta(NNUEAcc &acc, int row, std::uint16_t om,
                                        std::uint16_t nm) const noexcept {
  if (row < 0 || row >= 20 || om == nm)
    return;
  const auto &d = *p_;
  const std::int16_t *po = om ? d.rp(row, om) : nullptr,
                     *pn = nm ? d.rp(row, nm) : nullptr;
  if (po && pn)
    for (int i = 0; i < Impl::H1; ++i)
      acc.v[i] = std::int16_t(acc.v[i] + pn[i] - po[i]);
  else if (pn)
    for (int i = 0; i < Impl::H1; ++i)
      acc.v[i] = std::int16_t(acc.v[i] + pn[i]);
  else if (po)
    for (int i = 0; i < Impl::H1; ++i)
      acc.v[i] = std::int16_t(acc.v[i] - po[i]);
}
inline NNUEOut NNUEEngine::eval(const NNUEAcc &ba, std::uint8_t cur,
                                std::uint8_t hold, const std::uint8_t nq[5],
                                std::uint8_t b2b, std::uint8_t cmb,
                                std::uint8_t pend, std::uint8_t mh,
                                std::uint8_t meta) const noexcept {
  const auto &d = *p_;
  alignas(32) auto acc = ba.v;
  int ci[15], cn = 0;
  ci[cn++] = cur % 7;
  ci[cn++] = 7 + std::min<int>(7, hold);
  for (int i = 0; i < 5; ++i)
    ci[cn++] = 15 + i * 7 + (nq[i] % 7);
  ci[cn++] = 50 + (b2b ? 1 : 0);
  ci[cn++] = 52 + std::min<int>(7, cmb);
  ci[cn++] = 60 + std::min<int>(9, pend);
  ci[cn++] = 70 + std::min<int>(19, mh);
  ci[cn++] = 90 + std::min<int>(4, meta & 7);
  ci[cn++] = 95 + std::min<int>(2, (meta >> 3) & 3);
  if (meta & 32)
    ci[cn++] = 98;
  if (meta & 64)
    ci[cn++] = 99;
  for (int k = 0; k < cn; ++k) {
    const auto *cp = d.ce.data() + std::size_t(ci[k]) * Impl::H1;
    for (int i = 0; i < Impl::H1; ++i)
      acc[i] = std::int16_t(acc[i] + cp[i]);
  }
  alignas(32) std::array<std::uint8_t, Impl::H1> a1{};
  for (int i = 0; i < Impl::H1; ++i) {
    std::int32_t c = std::clamp<std::int32_t>(acc[i], 0, 127);
    a1[i] = std::uint8_t((c * c) >> 7);
  }
  alignas(32) std::array<std::uint8_t, Impl::H2> a2{};
  for (int o = 0; o < Impl::H2; ++o) {
    std::int32_t s = d.b1[o];
    for (int i = 0; i < Impl::H1; ++i)
      s += std::int32_t(a1[i]) * d.w1[o][i];
    a2[o] = std::uint8_t(std::clamp<std::int32_t>(s >> 6, 0, 127));
  }
  alignas(32) std::array<std::uint8_t, Impl::H3> a3{};
  for (int o = 0; o < Impl::H3; ++o) {
    std::int32_t s = d.b2[o];
    for (int i = 0; i < Impl::H2; ++i)
      s += std::int32_t(a2[i]) * d.w2[o][i];
    a3[o] = std::uint8_t(std::clamp<std::int32_t>(s >> 6, 0, 127));
  }
  std::int32_t vs = d.vb, ps = d.pb;
  for (int i = 0; i < Impl::H3; ++i) {
    vs += std::int32_t(a3[i]) * d.vw[i];
    ps += std::int32_t(a3[i]) * d.pw[i];
  }
  constexpr float kI = 1.0f / (127.0f * 64.0f);
  return {float(vs) * kI, float(ps) * kI};
}
inline bool NNUEEngine::open_writer(std::string_view path) {
  auto &d = *p_;
  d.wf.open(std::string(path), std::ios::binary);
  if (!d.wf)
    return false;
  Impl::Hdr h{};
  d.wf.write(reinterpret_cast<const char *>(&h), 16);
  d.wc = 0;
  d.wb.reserve(4096);
  return true;
}
inline void NNUEEngine::write_sample(const std::uint16_t rows[20],
                                     std::uint8_t cur, std::uint8_t hold,
                                     const std::uint8_t nq[5], std::uint8_t b2b,
                                     std::uint8_t cmb, std::uint8_t pend,
                                     std::uint8_t mh, std::uint8_t meta,
                                     float vt, float pt, std::uint32_t gid) {
  auto &d = *p_;
  Impl::S64 s{};
  std::memcpy(s.rows, rows, 40);
  s.cur = cur;
  s.hold = hold;
  std::memcpy(s.nq, nq, 5);
  s.b2b = b2b;
  s.cmb = cmb;
  s.pend = pend;
  s.mh = mh;
  s.meta = meta;
  s.vt = vt;
  s.pt = pt;
  s.gid = gid;
  d.wb.push_back(s);
  if (d.wb.size() >= 4096)
    d.flush();
}
inline std::uint64_t NNUEEngine::close_writer() {
  auto &d = *p_;
  if (!d.wf.is_open())
    return d.wc;
  d.flush();
  d.wf.seekp(0);
  Impl::Hdr h{.n = d.wc};
  d.wf.write(reinterpret_cast<const char *>(&h), 16);
  d.wf.close();
  return d.wc;
}

struct Cell {
  std::int8_t dx, dy;
};
struct SRSTables {
  std::array<std::array<std::array<Cell, 4>, 4>, 7> shapes{};
  std::array<std::array<Cell, 5>, 4> jlstz_cw{}, i_cw{};
};
consteval SRSTables build_srs() {
  SRSTables t{};
  constexpr std::array<std::array<Cell, 4>, 7> S = {
      {{{{0, 2}, {1, 2}, {2, 2}, {3, 2}}},
       {{{1, 2}, {2, 2}, {1, 1}, {2, 1}}},
       {{{0, 1}, {1, 1}, {2, 1}, {1, 2}}},
       {{{1, 2}, {2, 2}, {0, 1}, {1, 1}}},
       {{{0, 2}, {1, 2}, {1, 1}, {2, 1}}},
       {{{0, 2}, {0, 1}, {1, 1}, {2, 1}}},
       {{{2, 2}, {0, 1}, {1, 1}, {2, 1}}}}};
  constexpr std::array<std::int8_t, 7> N = {4, 4, 3, 3, 3, 3, 3};
  for (int p = 0; p < 7; ++p) {
    t.shapes[p][0] = S[p];
    for (int r = 1; r < 4; ++r)
      for (int i = 0; i < 4; ++i) {
        auto [x, y] = t.shapes[p][r - 1][i];
        t.shapes[p][r][i] =
            (p == 1) ? Cell{x, y} : Cell{y, std::int8_t(N[p] - 1 - x)};
      }
  }
  t.jlstz_cw[0] = {{{0, 0}, {-1, 0}, {-1, 1}, {0, -2}, {-1, -2}}};
  t.jlstz_cw[1] = {{{0, 0}, {1, 0}, {1, -1}, {0, 2}, {1, 2}}};
  t.jlstz_cw[2] = {{{0, 0}, {1, 0}, {1, 1}, {0, -2}, {1, -2}}};
  t.jlstz_cw[3] = {{{0, 0}, {-1, 0}, {-1, -1}, {0, 2}, {-1, 2}}};
  t.i_cw[0] = {{{0, 0}, {-2, 0}, {1, 0}, {-2, -1}, {1, 2}}};
  t.i_cw[1] = {{{0, 0}, {-1, 0}, {2, 0}, {-1, 2}, {2, -1}}};
  t.i_cw[2] = {{{0, 0}, {2, 0}, {-1, 0}, {2, 1}, {-1, -2}}};
  t.i_cw[3] = {{{0, 0}, {1, 0}, {-2, 0}, {1, -2}, {-2, 1}}};
  return t;
}
inline constexpr SRSTables kSRS = build_srs();

struct EvalTT {
  static constexpr std::size_t kS = 8192, kM = kS - 1;
  struct E {
    std::uint64_t k = 0;
    int v = 0;
  };
  std::array<E, kS> tab{};
  std::uint64_t l = 0, h = 0;
  bool probe(std::uint64_t k, int &o) noexcept {
    ++l;
    auto &e = tab[k & kM];
    if (e.k == k) {
      ++h;
      o = e.v;
      return true;
    }
    return false;
  }
  void store(std::uint64_t k, int v) noexcept { tab[k & kM] = {k, v}; }
};
inline thread_local EvalTT tls_tt{};
inline std::atomic<std::uint64_t> g_ttl{0}, g_tth{0};
inline void flush_tt() noexcept {
  if (tls_tt.l) {
    g_ttl.fetch_add(tls_tt.l, std::memory_order_relaxed);
    g_tth.fetch_add(tls_tt.h, std::memory_order_relaxed);
    tls_tt.l = tls_tt.h = 0;
  }
}

class TetrisVersusEnv {
public:
  static constexpr int kW = 10, kVH = 20, kTH = 40;
  static constexpr bool kIsZeroSum = false, kContinuousReward = true,
                        kIsStochastic = true;
  struct Action {
    bool use_hold = false;
    std::uint8_t piece = 0, rot = 0;
    std::int8_t x = 0, y = 0;
    std::uint8_t spin = 0;
    bool operator==(const Action &) const = default;
  };
  struct ColBoard {
    std::uint64_t cols[10]{};
    void get_heights(int h[10]) const noexcept {
      for (int i = 0; i < 10; ++i)
        h[i] = 64 - std::countl_zero(cols[i]);
    }
    void to_rows(std::uint16_t o[20]) const noexcept {
      std::memset(o, 0, 40);
      for (int c = 0; c < 10; ++c)
        for (std::uint64_t v = cols[c] & 0xFFFFFULL; v; v &= v - 1)
          o[std::countr_zero(v)] |= std::uint16_t(1U << c);
    }
    std::uint64_t cmask() const noexcept {
      std::uint64_t r = cols[0];
      for (int i = 1; i < 10; ++i)
        r &= cols[i];
      return r;
    }
    int cnt() const noexcept {
      int r = 0;
      for (int i = 0; i < 10; ++i)
        r += std::popcount(cols[i]);
      return r;
    }
    bool empty() const noexcept {
      for (int i = 0; i < 10; ++i)
        if (cols[i])
          return false;
      return true;
    }
    bool occ(int x, int y) const noexcept {
      return (x < 0 || x > 9 || y < 0 || y > 39) ? true
                                                 : bool((cols[x] >> y) & 1ULL);
    }
    bool air(int x, int y) const noexcept {
      return (x < 0 || x > 9 || y < 0)
                 ? false
                 : (y >= 40 ? true : !((cols[x] >> y) & 1ULL));
    }
    std::uint64_t h64(std::uint64_t ctx) const noexcept {
      std::uint64_t h = hb_mcts::FastRNG::splitmix64(ctx);
      for (int i = 0; i < 10; ++i)
        h = hb_mcts::FastRNG::splitmix64(
            h ^ (cols[i] + 0x9E3779B97F4A7C15ULL * std::uint64_t(i + 1)));
      return h ? h : 1ULL;
    }
    int clear() noexcept {
      std::uint64_t m = cmask();
      if (!m)
        return 0;
      int tz = std::countr_zero(m);
      std::uint64_t sh = m >> tz;
      for (int i = 0; i < 10; ++i) {
        std::uint64_t lo = cols[i] & ((1ULL << tz) - 1ULL), hi = cols[i] >> tz;
        switch (sh) {
        case 1:
          hi >>= 1;
          break;
        case 3:
          hi >>= 2;
          break;
        case 7:
          hi >>= 3;
          break;
        case 15:
          hi >>= 4;
          break;
        case 5:
          hi = ((hi >> 1) & 1ULL) | ((hi >> 3) << 1);
          break;
        case 9:
          hi = ((hi >> 1) & 3ULL) | ((hi >> 4) << 2);
          break;
        case 11:
          hi = ((hi >> 2) & 1ULL) | ((hi >> 4) << 1);
          break;
        case 13:
          hi = ((hi >> 1) & 1ULL) | ((hi >> 4) << 1);
          break;
        default: {
          std::uint64_t nw = lo;
          int d = tz;
          for (int b = tz; b < 40; ++b)
            if (!((m >> b) & 1ULL)) {
              if ((cols[i] >> b) & 1ULL)
                nw |= (1ULL << d);
              ++d;
            }
          cols[i] = nw;
          continue;
        }
        }
        cols[i] = lo | (hi << tz);
      }
      return std::popcount(sh);
    }
  };

  explicit TetrisVersusEnv(std::uint64_t seed = 424242ULL, bool messy = false,
                           const NNUEEngine *nn = nullptr)
      : messy_(messy), nn_(nn && nn->is_ready() ? nn : nullptr), rng_(seed) {
    cur_ = draw();
    for (int i = 0; i < 5; ++i)
      nq_[i] = draw();
    b_.get_heights(h_);
    mh_ = *std::max_element(h_, h_ + 10);
    if (nn_) {
      b_.to_rows(nr_.data());
      nn_->refresh_board(na_, nr_.data(), mh_);
    }
  }
  void set_seed(std::uint64_t s) noexcept { rng_.reseed(s); }
  bool is_terminal() const noexcept { return to_; }
  int current_player() const noexcept { return 0; }
  void receive_garbage(int l) noexcept {
    if (l > 0)
      pend_ += l;
  }

  void fill_legal_actions(std::vector<Action> &out) const {
    if (to_)
      return;
    std::vector<Action> raw;
    raw.reserve(64);
    gather(false, cur_, raw);
    std::uint8_t sw = (hold_ == -1) ? nq_[0] : std::uint8_t(hold_);
    if (sw != cur_)
      gather(true, sw, raw);
    if (raw.size() <= 14) {
      out.insert(out.end(), raw.begin(), raw.end());
      return;
    }
    struct SA {
      Action a;
      double v;
      bool sp;
    };
    std::vector<SA> nm;
    nm.reserve(raw.size());
    bool ts = (cur_ == 2 || hold_ == 2 || nq_[0] == 2 || nq_[1] == 2),
         pc = (mh_ <= 4 && !pend_);
    for (const auto &a : raw) {
      if (a.spin) {
        out.push_back(a);
        continue;
      }
      auto [v, s] = qeval(a, ts, pc);
      nm.push_back({a, v, s});
    }
    std::size_t kp = std::min<std::size_t>(11, nm.size());
    std::ranges::partial_sort(nm, nm.begin() + kp, std::ranges::greater{},
                              &SA::v);
    for (std::size_t i = 0; i < kp; ++i)
      out.push_back(nm[i].a);
    for (std::size_t i = kp, ex = 0; i < nm.size() && ex < 4; ++i)
      if (nm[i].sp) {
        out.push_back(nm[i].a);
        ++ex;
      }
  }
  std::vector<Action> legal_actions() const {
    std::vector<Action> a;
    a.reserve(24);
    fill_legal_actions(a);
    return a;
  }
  Action pick_best_heuristic(std::span<const Action> cs) const noexcept {
    Action ba = cs.front();
    double bv = -1e30;
    for (const auto &a : cs) {
      double v = qeval(a, false, false).first;
      if (v > bv) {
        bv = v;
        ba = a;
      }
    }
    return ba;
  }

  int step_and_get_sent(const Action &act) {
    if (to_)
      return 0;
    if (act.use_hold) {
      if (hold_ == -1) {
        hold_ = std::int8_t(cur_);
        cur_ = nq_[0];
        shift();
      } else {
        std::uint8_t t = std::uint8_t(hold_);
        hold_ = std::int8_t(cur_);
        cur_ = t;
      }
    }
    int tr[4]{-1, -1, -1, -1}, trn = 0;
    for (auto [dx, dy] : kSRS.shapes[act.piece][act.rot]) {
      int gx = act.x + dx, gy = act.y + dy;
      if (gx < 0 || gx >= kW || gy < 0 || gy >= kTH) {
        to_ = true;
        return 0;
      }
      b_.cols[gx] |= (1ULL << gy);
      if (nn_ && gy < 20) {
        bool s = false;
        for (int k = 0; k < trn; ++k)
          if (tr[k] == gy)
            s = true;
        if (!s)
          tr[trn++] = gy;
      }
    }
    int cl = b_.clear(), pp = pend_, atk = 0, bel = 0;
    bool pb = b2b_, bh = false, pc = false;
    if (cl > 0) {
      if (act.spin == 2) {
        static constexpr int T[5] = {0, 2, 4, 6, 6};
        atk = T[std::min(4, cl)];
        if (cl == 1)
          ++t1_;
        else if (cl == 2)
          ++t2_;
        else
          ++t3_;
      } else if (act.spin == 1) {
        atk = (cl >= 2) ? 1 : 0;
        ++tm_;
      } else {
        static constexpr int N[5] = {0, 0, 1, 2, 4};
        atk = N[std::min(4, cl)];
        if (cl == 4)
          ++t4_;
      }
      if (cl == 4 || act.spin) {
        if (b2b_) {
          atk += 1;
          ++b2bh_;
          ++b2bs_;
          mb2bs_ = std::max(mb2bs_, b2bs_);
          bh = true;
        } else
          b2bs_ = 1;
        b2b_ = true;
        bel = atk;
      } else {
        b2b_ = false;
        b2bs_ = 0;
      }
      ++ren_;
      mcmb_ = std::max(mcmb_, ren_);
      static constexpr int CT[12] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5};
      atk += CT[std::min(11, ren_)];
      pc = b_.empty();
      if (pc) {
        atk += 10;
        ++pcc_;
        bel += 10;
      }
    } else
      ren_ = 0;
    int can = std::min(atk, pend_);
    pend_ -= can;
    int sent = atk - can;
    tatk_ += atk;
    batk_ += bel;
    tcan_ += can;
    tsent_ += sent;
    bool gr = false;
    if (!cl && pend_ > 0) {
      int rs = std::min(8, pend_);
      pend_ -= rs;
      rise_garb(rs);
      gr = true;
      if (to_) {
        dg_ = true;
        return sent;
      }
    }
    b_.get_heights(h_);
    mh_ = *std::max_element(h_, h_ + 10);
    pk_ = std::max(pk_, mh_);
    if (mh_ >= kVH + 1) {
      to_ = true;
      return sent;
    }
    lmeta_ = std::uint8_t((std::min(4, cl) & 7) | ((act.spin & 3) << 3) |
                          (act.use_hold ? 32 : 0) | (pc ? 64 : 0));
    acc_ += eval_act(act, cl, pb, b2b_, bh, ren_, pc, can, sent, pp, mh_);
    cur_ = nq_[0];
    shift();
    ++pcs_;
    if (nn_) {
      if (!cl && !gr) {
        for (int k = 0; k < trn; ++k) {
          int r = tr[k];
          std::uint16_t nm = 0;
          for (int c = 0; c < 10; ++c)
            nm |= std::uint16_t(((b_.cols[c] >> r) & 1ULL) << c);
          nn_->apply_row_delta(na_, r, nr_[r], nm);
          nr_[r] = nm;
        }
      } else {
        b_.to_rows(nr_.data());
        nn_->refresh_board(na_, nr_.data(), mh_);
      }
    }
    if (!fits(b_, cur_, 0, 3, 18))
      to_ = true;
    return sent;
  }
  void step(Action act) { (void)step_and_get_sent(act); }
  Action rollout_action(hb_mcts::FastRNG &r) const {
    auto a = legal_actions();
    return a.empty()
               ? Action{}
               : ((r() & 31ULL) ? pick_best_heuristic(a) : a[r() % a.size()]);
  }
  double evaluate_p0() const noexcept {
    if (to_)
      return -100.0;
    if (nn_)
      return double(nn_->eval(na_, cur_, hold_ < 0 ? 7 : std::uint8_t(hold_),
                              nq_.data(), b2b_ ? 1 : 0, std::uint8_t(ren_),
                              std::uint8_t(pend_), std::uint8_t(mh_), lmeta_)
                        .value) *
             10.0;
    return (acc_ + double(eval_tt(b_, h_, mh_, b2b_, ren_, pend_, hold_, cur_,
                                  nq_, bag_))) /
           100.0;
  }
  struct SampleSnap {
    std::uint16_t rows[20]{};
    std::uint8_t cur = 0, hold = 7, nq[5]{}, b2b = 0, cmb = 0, pend = 0, mh = 0,
                 meta = 0;
    float mcts_v = 0.0f, pol = 0.0f;
  };
  SampleSnap make_snap(float mcts_v, float pol) const noexcept {
    SampleSnap s{};
    b_.to_rows(s.rows);
    s.cur = cur_;
    s.hold = hold_ < 0 ? 7 : std::uint8_t(hold_);
    std::memcpy(s.nq, nq_.data(), 5);
    s.b2b = b2b_ ? 1 : 0;
    s.cmb = std::uint8_t(std::min(15, ren_));
    s.pend = std::uint8_t(std::min(31, pend_));
    s.mh = std::uint8_t(std::min(20, mh_));
    s.meta = lmeta_;
    s.mcts_v = mcts_v;
    s.pol = pol;
    return s;
  }
  double acc_base() const noexcept { return acc_ / 100.0; }

  std::size_t pieces() const noexcept { return pcs_; }
  std::size_t sent() const noexcept { return tsent_; }
  std::size_t canceled() const noexcept { return tcan_; }
  std::size_t atk() const noexcept { return tatk_; }
  std::size_t net() const noexcept { return tsent_ + tcan_; }
  double app() const noexcept { return pcs_ ? double(tatk_) / pcs_ : 0.0; }
  double b2b_pct() const noexcept {
    return tatk_ ? 100.0 * double(batk_) / tatk_ : 0.0;
  }
  int pend() const noexcept { return pend_; }
  int mh() const noexcept { return mh_; }
  int pk() const noexcept { return pk_; }
  bool dg() const noexcept { return dg_; }
  bool b2b() const noexcept { return b2b_; }
  int mcmb() const noexcept { return mcmb_; }
  std::size_t mb2bs() const noexcept { return mb2bs_; }
  std::size_t t1() const noexcept { return t1_; }
  std::size_t t2() const noexcept { return t2_; }
  std::size_t t3() const noexcept { return t3_; }
  std::size_t tm() const noexcept { return tm_; }
  std::size_t t4() const noexcept { return t4_; }
  std::size_t pcc() const noexcept { return pcc_; }
  std::size_t b2bh() const noexcept { return b2bh_; }
  int hold() const noexcept { return hold_; }
  std::uint8_t cur() const noexcept { return cur_; }
  static constexpr char pch(int p) noexcept {
    return (p >= 0 && p < 7) ? "IOTSZJL"[p] : '-';
  }
  std::string rstr(int r) const {
    std::string s = "|";
    for (int c = 0; c < kW; ++c)
      s += (((b_.cols[c] >> r) & 1ULL) ? "[]" : " .");
    return s + '|';
  }

private:
  ColBoard b_{};
  int h_[10]{}, mh_ = 0, pk_ = 0, pend_ = 0, lgc_ = 4, ren_ = 0, mcmb_ = 0;
  std::uint8_t cur_ = 0, bag_ = 0x7FU, lmeta_ = 0;
  std::int8_t hold_ = -1;
  std::array<std::uint8_t, 5> nq_{};
  bool b2b_ = false, to_ = false, dg_ = false, messy_ = false;
  double acc_ = 0.0;
  std::size_t pcs_ = 0, tatk_ = 0, batk_ = 0, tcan_ = 0, tsent_ = 0, t1_ = 0,
              t2_ = 0, t3_ = 0, tm_ = 0, t4_ = 0, pcc_ = 0, b2bh_ = 0,
              b2bs_ = 0, mb2bs_ = 0;
  const NNUEEngine *nn_ = nullptr;
  std::array<std::uint16_t, 20> nr_{};
  NNUEAcc na_{};
  hb_mcts::FastRNG rng_;

  std::uint8_t draw() noexcept {
    if (!bag_)
      bag_ = 0x7FU;
    std::uint8_t av[7];
    int n = 0;
    for (std::uint8_t p = 0; p < 7; ++p)
      if (bag_ & (1U << p))
        av[n++] = p;
    std::uint8_t c = av[rng_() % n];
    bag_ &= std::uint8_t(~(1U << c));
    return c;
  }
  void shift() noexcept {
    for (int i = 0; i < 4; ++i)
      nq_[i] = nq_[i + 1];
    nq_[4] = draw();
  }
  static bool fits(const ColBoard &cb, std::uint8_t p, std::uint8_t r, int x,
                   int y) noexcept {
    for (auto [dx, dy] : kSRS.shapes[p][r])
      if (!cb.air(x + dx, y + dy))
        return false;
    return true;
  }
  static constexpr std::uint32_t fp(std::uint8_t p, std::uint8_t r, int x,
                                    int y) noexcept {
    std::uint8_t c[4]{};
    for (int i = 0; i < 4; ++i)
      c[i] = std::uint8_t((y + kSRS.shapes[p][r][i].dy) * 10 +
                          (x + kSRS.shapes[p][r][i].dx));
    auto sw = [](std::uint8_t &a, std::uint8_t &b) {
      if (a > b) {
        auto t = a;
        a = b;
        b = t;
      }
    };
    sw(c[0], c[1]);
    sw(c[2], c[3]);
    sw(c[0], c[2]);
    sw(c[1], c[3]);
    sw(c[1], c[2]);
    return std::uint32_t(c[0]) | (std::uint32_t(c[1]) << 8) |
           (std::uint32_t(c[2]) << 16) | (std::uint32_t(c[3]) << 24);
  }
  static std::uint8_t tspin(const ColBoard &cb, std::uint8_t r, int x, int y,
                            bool lr, int ki) noexcept {
    if (!lr)
      return 0;
    bool tl = cb.occ(x, y + 2), tr = cb.occ(x + 2, y + 2), bl = cb.occ(x, y),
         br = cb.occ(x + 2, y);
    if (int(tl) + int(tr) + int(bl) + int(br) < 3)
      return 0;
    int f = (r == 0) ? (int(tl) + int(tr))
                     : ((r == 1) ? (int(tr) + int(br))
                                 : ((r == 2) ? (int(br) + int(bl))
                                             : (int(bl) + int(tl))));
    return (f == 2 || ki == 4) ? 2 : 1;
  }
  void gather(bool uh, std::uint8_t p, std::vector<Action> &out) const {
    if (!fits(b_, p, 0, 3, 18))
      return;
    struct St {
      std::uint8_t r;
      std::int8_t x, y;
      bool lr;
      std::int8_t k;
    };
    std::uint8_t vis[4][12][22]{};
    std::array<St, 1600> q{};
    int hd = 0, tl = 0;
    auto push = [&](std::uint8_t r, int x, int y, bool lr, int k) {
      if (x < -2 || x > 9 || y < 0 || y >= 22)
        return;
      std::uint8_t bt = lr ? 2U : 1U;
      if (!(vis[r][x + 2][y] & bt) && fits(b_, p, r, x, y)) {
        vis[r][x + 2][y] |= bt;
        if (tl < 1600)
          q[tl++] = {r, std::int8_t(x), std::int8_t(y), lr, std::int8_t(k)};
      }
    };
    if (mh_ <= 15) {
      int sy = mh_ + 2, nr = (p == 1) ? 1 : 4;
      for (std::uint8_t r = 0; r < nr; ++r)
        for (int x = -2; x <= 9; ++x)
          if (fits(b_, p, r, x, sy)) {
            int yy = sy;
            while (yy > 0 && fits(b_, p, r, x, yy - 1))
              --yy;
            push(r, x, yy, false, -1);
            for (int o = 1; o <= 3 && yy + o <= sy; ++o)
              push(r, x, yy + o, false, -1);
            push(r, x, sy, false, -1);
          }
    } else
      push(0, 3, 18, false, -1);
    struct UL {
      std::uint32_t f;
      Action a;
    };
    std::array<UL, 96> u{};
    int uc = 0;
    while (hd < tl) {
      St st = q[hd++];
      if (fits(b_, p, st.r, st.x, st.y - 1))
        push(st.r, st.x, st.y - 1, false, -1);
      else {
        std::uint8_t sp =
            (p == 2) ? tspin(b_, st.r, st.x, st.y, st.lr, st.k) : 0;
        std::uint32_t f = fp(p, st.r, st.x, st.y);
        bool mg = false;
        for (int i = 0; i < uc; ++i)
          if (u[i].f == f) {
            if (sp > u[i].a.spin)
              u[i].a = {uh, p, st.r, st.x, st.y, sp};
            mg = true;
            break;
          }
        if (!mg && uc < 96)
          u[uc++] = {f, {uh, p, st.r, st.x, st.y, sp}};
      }
      push(st.r, st.x - 1, st.y, false, -1);
      push(st.r, st.x + 1, st.y, false, -1);
      if (p != 1)
        for (int dir : {1, 3}) {
          std::uint8_t nr = (st.r + dir) & 3;
          const auto &ks = (p == 0) ? kSRS.i_cw : kSRS.jlstz_cw;
          int kr = (dir == 1) ? st.r : nr, sg = (dir == 1) ? 1 : -1;
          for (int k = 0; k < 5; ++k) {
            int nx = st.x + sg * ks[kr][k].dx, ny = st.y + sg * ks[kr][k].dy;
            if (fits(b_, p, nr, nx, ny)) {
              push(nr, nx, ny, true, k);
              break;
            }
          }
        }
    }
    for (int i = 0; i < uc; ++i)
      out.push_back(u[i].a);
  }
  void rise_garb(int n) noexcept {
    for (int g = 0; g < n; ++g) {
      if (messy_) {
        int nc = int(rng_() % (kW - 1));
        if (nc >= lgc_)
          ++nc;
        lgc_ = nc;
      } else if ((rng_() % 10ULL) < 3ULL)
        lgc_ = int(rng_() % kW);
      for (int c = 0; c < kW; ++c) {
        if ((b_.cols[c] >> (kVH - 1)) & 1ULL)
          to_ = true;
        b_.cols[c] <<= 1;
        if (c != lgc_)
          b_.cols[c] |= 1ULL;
      }
    }
    b_.get_heights(h_);
    mh_ = *std::max_element(h_, h_ + 10);
    if (mh_ >= kVH + 1)
      to_ = true;
  }

  static std::pair<int, int> get_well(const ColBoard &cb,
                                      const int h[10]) noexcept {
    int wx = 0;
    for (int i = 1; i < 10; ++i)
      if (h[i] < h[wx])
        wx = i;
    std::uint64_t m = ~0ULL;
    for (int i = 0; i < 10; ++i)
      if (i != wx)
        m &= cb.cols[i];
    return {std::countr_one(m >> h[wx]), wx};
  }
  static int get_bump(const int h[10], int wx) noexcept {
    int b = 0, l = (wx == 0) ? 1 : 0;
    for (int i = 1; i < 10; ++i) {
      if (i == wx)
        continue;
      int d = std::abs(h[l] - h[i]);
      b += d * d;
      l = i;
    }
    return b;
  }
  static int get_trans(const ColBoard &cb, int mh) noexcept {
    if (mh <= 0)
      return 0;
    std::uint64_t wm = (1ULL << mh) - 1ULL;
    int r =
        std::popcount((~cb.cols[0]) & wm) + std::popcount((~cb.cols[9]) & wm);
    for (int i = 0; i < 9; ++i)
      r += std::popcount(cb.cols[i] ^ cb.cols[i + 1]);
    return r;
  }
  struct HM {
    int cav, ov, tb, hmin, cov;
  };
  static HM get_hm(const ColBoard &cb, const int h[10], int wx) noexcept {
    int cav = 0, ov = 0, cov = 0, tcy = -1, tb = 0;
    for (int x = 0; x < 10; ++x)
      if (h[x] > 1)
        for (std::uint64_t ho = (~cb.cols[x]) & ((1ULL << h[x]) - 1ULL); ho;
             ho &= ho - 1) {
          int y = std::countr_zero(ho);
          bool ol = (x > 0 && h[x - 1] <= y) ||
                    (x > 1 && h[x - 1] <= y - 1 && h[x - 2] <= y),
               or_ = (x < 9 && h[x + 1] <= y) ||
                     (x < 8 && h[x + 1] <= y - 1 && h[x + 2] <= y);
          if (ol || or_)
            ++ov;
          else {
            ++cav;
            int b = h[x] - 1 - y;
            if (y > tcy) {
              tcy = y;
              tb = b;
            } else if (y == tcy)
              tb = std::min(tb, b);
          }
          cov += std::min(h[x] - 1 - y, 5);
        }
    return {cav, ov, tb, h[wx], cov};
  }
  static bool pc_next(const ColBoard &cb, int np) noexcept {
    if (np < 0 || np >= 7)
      return false;
    int c = cb.cnt();
    if (c != 6 && c != 16 && c != 26 && c != 36)
      return false;
    if (np == 0) {
      if (c == 36) {
        for (int i = 0; i < 10; ++i)
          if (!cb.cols[i])
            return true;
      } else if (c == 6) {
        for (int i = 0; i < 7; ++i)
          if (!cb.cols[i] && !cb.cols[i + 1] && !cb.cols[i + 2] &&
              !cb.cols[i + 3])
            return true;
      }
    } else if (np == 1 && c == 16) {
      for (int i = 0; i < 9; ++i)
        if (!cb.cols[i] && !cb.cols[i + 1])
          return true;
    } else if (np == 2 && c == 16) {
      for (int i = 0; i < 8; ++i)
        if (cb.cols[i] == 1 && !cb.cols[i + 1] && cb.cols[i + 2] == 1)
          return true;
    } else if (np == 3 && c == 16) {
      for (int i = 0; i < 8; ++i)
        if (cb.cols[i] == 2 && !cb.cols[i + 1] && cb.cols[i + 2] == 1)
          return true;
    } else if (np == 4 && c == 16) {
      for (int i = 0; i < 8; ++i)
        if (cb.cols[i] == 1 && !cb.cols[i + 1] && cb.cols[i + 2] == 2)
          return true;
    } else if (np == 6) {
      if (c == 26) {
        for (int i = 0; i < 9; ++i)
          if (cb.cols[i] == 3 && !cb.cols[i + 1])
            return true;
      } else if (c == 16)
        for (int i = 0; i < 8; ++i)
          if ((!cb.cols[i] && cb.cols[i + 1] == 1 && cb.cols[i + 2] == 1) ||
              (cb.cols[i] == 2 && cb.cols[i + 1] == 2 && !cb.cols[i + 2]))
            return true;
    } else if (np == 5) {
      if (c == 26) {
        for (int i = 0; i < 9; ++i)
          if (!cb.cols[i] && cb.cols[i + 1] == 3)
            return true;
      } else if (c == 16)
        for (int i = 0; i < 8; ++i)
          if ((cb.cols[i] == 1 && cb.cols[i + 1] == 1 && !cb.cols[i + 2]) ||
              (!cb.cols[i] && cb.cols[i + 1] == 2 && cb.cols[i + 2] == 2))
            return true;
    }
    return false;
  }
  static int pc_need(const ColBoard &cb, const int h[10], int rg,
                     std::uint8_t cp, const std::array<std::uint8_t, 5> &nq,
                     std::int8_t hp) noexcept {
    if (rg > 0)
      return 0;
    int cnt = cb.cnt();
    if (!cnt || cnt > 36 || (cnt & 1))
      return 0;
    if (pc_next(cb, cp) || pc_next(cb, hp) || pc_next(cb, nq[0]))
      return 1;
    int ht = *std::max_element(h, h + 10);
    if (ht > 4)
      return 0;
    if ((ht * 10 - cnt) & 3)
      ++ht;
    int ph = 0;
    while (ht <= 4) {
      std::uint64_t m = (1ULL << ht) - 1ULL;
      int e = 0;
      bool ok = true;
      for (int i = 0; i < 10 && ok; ++i) {
        if (cb.cols[i] == m && (e & 3))
          ok = false;
        e += ht - std::popcount(cb.cols[i]);
        if (cb.cols[i] != m && !(cb.cols[i] == 0 && ht == 4)) {
          std::uint64_t ho = (~cb.cols[i]) & m, l = i ? cb.cols[i - 1] : m,
                        r = i < 9 ? cb.cols[i + 1] : m;
          if ((ho & l & r) == ho)
            ok = false;
        }
      }
      if (ok) {
        ph = ht;
        break;
      }
      ht += 2;
    }
    if (!ph)
      return 0;
    int need = (ph * 10 - cnt) / 4;
    if (need < 2 || need > 8)
      return 0;
    int par = 0;
    for (int i = 0; i < 10; ++i)
      par += (i & 1) ? std::popcount(cb.cols[i]) : -std::popcount(cb.cols[i]);
    par = std::abs(par) / 2;
    if (need > 6)
      return par <= need ? need : 0;
    std::uint8_t seq[7];
    int sn = 0;
    seq[sn++] = cp;
    for (int i = 0; i < 5 && sn < need; ++i)
      seq[sn++] = nq[i];
    int cm = 0, nlj = 0;
    for (int i = 0; i < sn; ++i) {
      auto p = seq[i];
      cm += (p == 5 || p == 6 || p == 2) ? 1 : (p == 0 ? 2 : 0);
      if (p != 5 && p != 6)
        ++nlj;
    }
    if (hp >= 0) {
      cm += (hp == 5 || hp == 6 || hp == 2) ? 1 : (hp == 0 ? 2 : 0);
      if (hp != 5 && hp != 6)
        ++nlj;
    }
    if (par > cm)
      return 0;
    int mc = need - std::min(nlj, need);
    return (mc == cm && ((par ^ mc) & 1)) ? 0 : need;
  }

  struct TPose {
    std::uint8_t r;
    int cx, cy;
  };
  static std::optional<TPose> find_tslot(const ColBoard &cb,
                                         const int h[10]) noexcept {
    for (int x = 0; x <= 7; ++x) {
      if (h[x + 1] <= h[x + 2] - 1 && h[x + 2] >= 1) {
        int y = h[x + 2] + 1;
        if (cb.occ(x, y) && !cb.occ(x, y - 1) && cb.occ(x, y - 2))
          return TPose{2, x + 1, h[x + 2]};
      }
      if (h[x + 1] <= h[x] - 1 && h[x] >= 1) {
        int y = h[x] + 1;
        if (cb.occ(x + 2, y) && !cb.occ(x + 2, y - 1) && cb.occ(x + 2, y - 2))
          return TPose{2, x + 1, h[x]};
      }
    }
    for (int x = 0; x <= 7; ++x) {
      std::optional<TPose> tst;
      if (h[x] <= h[x + 1] && h[x + 1] >= 3 &&
          cb.occ(x - 1, h[x + 1]) == cb.occ(x - 1, h[x + 1] + 1)) {
        int y = h[x + 1] + 1;
        if (cb.occ(x + 2, y) && !cb.occ(x + 2, y - 1) &&
            !cb.occ(x + 2, y - 2) && !cb.occ(x + 1, y - 3) &&
            !cb.occ(x + 2, y - 3) && !cb.occ(x + 2, y - 4))
          tst = TPose{3, x + 2, h[x + 1] - 2};
      } else if (h[x + 2] <= h[x + 1] && h[x + 1] >= 3 &&
                 cb.occ(x + 3, h[x + 1]) == cb.occ(x + 3, h[x + 1] + 1)) {
        int y = h[x + 1] + 1;
        if (cb.occ(x, y) && !cb.occ(x, y - 1) && !cb.occ(x, y - 2) &&
            !cb.occ(x, y - 3) && !cb.occ(x + 1, y - 3) && !cb.occ(x, y - 4))
          tst = TPose{1, x, h[x + 1] - 2};
      }
      if (tst) {
        TPose sp = *tst;
        while (sp.cy > 0 && fits(cb, 2, sp.r, sp.cx - 1, sp.cy - 2))
          --sp.cy;
        int cx = sp.cx, cy = sp.cy;
        if (sp.r == 1) {
          if (!cb.occ(cx - 1, cy) && cb.occ(cx - 1, cy - 1) &&
              cb.occ(cx + 1, cy - 1) && cb.occ(cx - 1, cy + 1))
            return TPose{2, cx, cy};
          if (!cb.occ(cx + 1, cy - 1) && !cb.occ(cx + 2, cy - 1) &&
              !cb.occ(cx + 1, cy - 2) && cb.occ(cx - 1, cy) &&
              cb.occ(cx + 2, cy) && cb.occ(cx, cy - 2) &&
              cb.occ(cx + 2, cy - 2))
            return TPose{2, cx + 1, cy - 1};
        } else {
          if (!cb.occ(cx + 1, cy) && cb.occ(cx + 1, cy + 1) &&
              cb.occ(cx + 1, cy - 1) && cb.occ(cx - 1, cy - 1))
            return TPose{2, cx, cy};
          if (!cb.occ(cx - 1, cy - 1) && !cb.occ(cx - 2, cy - 1) &&
              !cb.occ(cx - 1, cy - 2) && cb.occ(cx + 1, cy) &&
              cb.occ(cx - 2, cy) && cb.occ(cx - 2, cy - 2) &&
              cb.occ(cx, cy - 2))
            return TPose{2, cx - 1, cy - 1};
        }
        int cn = int(cb.occ(tst->cx - 1, tst->cy - 1)) +
                 int(cb.occ(tst->cx + 1, tst->cy - 1)) +
                 int(cb.occ(tst->cx - 1, tst->cy + 1)) +
                 int(cb.occ(tst->cx + 1, tst->cy + 1));
        if (cn >= 3 && fits(cb, 2, tst->r, tst->cx - 1, tst->cy - 1) &&
            !fits(cb, 2, tst->r, tst->cx - 1, tst->cy - 2))
          return tst;
      }
    }
    for (int x = 0; x <= 6; ++x) {
      if (h[x] <= h[x + 1] + 1 && h[x + 1] >= 2) {
        int y = h[x + 1] + 2;
        if (cb.occ(x + 2, y) && cb.occ(x + 3, y) && !cb.occ(x + 2, y - 1) &&
            !cb.occ(x + 3, y - 1) && !cb.occ(x + 2, y - 2) &&
            !cb.occ(x + 3, y - 2) && cb.occ(x + 4, y - 2) &&
            !cb.occ(x + 2, y - 3) && !cb.occ(x + 3, y - 3) &&
            cb.occ(x + 2, y - 4) && !cb.occ(x + 3, y - 4) &&
            cb.occ(x + 4, y - 4))
          return TPose{3, x + 3, h[x + 1] - 1};
      }
      if (h[x + 3] <= h[x + 2] + 1 && h[x + 2] >= 2 &&
          cb.occ(x - 1, h[x + 2]) && cb.occ(x - 1, h[x + 2] - 2)) {
        int y = h[x + 2] + 2;
        if (cb.occ(x, y) && cb.occ(x + 1, y) && !cb.occ(x, y - 1) &&
            !cb.occ(x + 1, y - 1) && !cb.occ(x, y - 2) &&
            !cb.occ(x + 1, y - 2) && !cb.occ(x, y - 3) &&
            !cb.occ(x + 1, y - 3) && !cb.occ(x, y - 4) && cb.occ(x + 1, y - 4))
          return TPose{1, x, h[x + 2] - 1};
      }
    }
    return std::nullopt;
  }

  static double eval_act(const Action &act, int cl, bool pb, bool nb, bool bh,
                         int nr, bool pc, int can, int sent, int pp,
                         int mh) noexcept {
    int tr = (mh >= 16) ? 2 : ((mh >= 10 || pp >= 4) ? 1 : 0), acc = -30;
    if (pc)
      acc += 1800;
    else if (cl > 0) {
      if (act.spin == 2) {
        static constexpr int S[3] = {90, 720, 1250}, C[3] = {280, 780, 1300};
        acc += (tr == 1 ? C : S)[std::min(2, cl - 1)];
      } else if (act.spin == 1)
        acc += tr == 2 ? cl * 80 : (tr == 1 ? cl * 40 : (cl >= 2 ? -60 : -150));
      else if (cl >= 4)
        acc += 460;
      else if (tr == 2)
        acc += cl * 100;
      else if (tr == 1)
        acc += cl * 15;
      else {
        static constexpr int SC[3] = {-195, -130, -65};
        acc += SC[cl - 1];
      }
      if (pp > 0)
        acc += 110 + can * 190;
      if (nr > 1) {
        static constexpr int CG[12] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5};
        acc += (tr == 1 ? 105 : 150) * CG[std::min(11, nr)];
        if (cl == 4 || act.spin == 2)
          acc += 180;
      }
    }
    if (cl > 0 && bh)
      acc += tr == 1 ? 250 : 220;
    if (tr < 2 && cl > 0 && pb && !nb && !pc)
      acc += tr == 0 ? -190 : -110;
    if (!pc && tr == 0) {
      if (act.piece == 2 && !(act.spin == 2 && cl > 0))
        acc += -380;
      if (act.piece == 0 && cl < 4)
        acc += -85;
    } else if (!pc && tr == 1 && act.piece == 2 && !(act.spin == 2 && cl > 0))
      acc += -200;
    if (!pc && act.use_hold)
      acc += -8;
    return double(acc + sent * 70);
  }

  static int eval_tt(const ColBoard &cb, const int oh[10], int emh, bool b2b,
                     int ren, int rg, std::int8_t hp, std::uint8_t cp,
                     const std::array<std::uint8_t, 5> &nq,
                     std::uint8_t bag) noexcept {
    bool ht = (cp == 2) || (std::ranges::find(nq, 2) != nq.end());
    int tr = (emh >= 16) ? 2 : ((emh >= 10 || rg >= 4) ? 1 : 0),
        rts = (hp == 2 ? 1 : 0) + (ht || (bag & 4U) ? 1 : 0);
    int ts = (tr == 2) ? 0 : (tr == 1 ? std::min(1, rts) : rts),
        pcn = (tr == 0) ? pc_need(cb, oh, rg, cp, nq, hp) : 0;
    std::uint64_t ctx =
        std::uint64_t(b2b) | (std::uint64_t(std::min(15, ren)) << 1) |
        (std::uint64_t(std::min(31, rg)) << 5) | (std::uint64_t(ts) << 10) |
        (std::uint64_t(pcn) << 13) | (std::uint64_t(std::min(31, emh)) << 17);
    std::uint64_t key = cb.h64(ctx);
    int cached = 0;
    if (tls_tt.probe(key, cached))
      return cached;

    int sc = 0, h[10], tsf = 0;
    ColBoard w = cb;
    std::memcpy(h, oh, 40);
    static constexpr int kTS[4] = {10, 120, 440, 880},
                         kTC[4] = {10, 260, 520, 900};
    for (int i = 0; i < ts; ++i) {
      auto loc = find_tslot(w, h);
      if (!loc)
        break;
      int ox = loc->cx - 1, oy = loc->cy - 1;
      if (!fits(w, 2, loc->r, ox, oy))
        break;
      ColBoard nb = w;
      for (auto [dx, dy] : kSRS.shapes[2][loc->r])
        nb.cols[ox + dx] |= (1ULL << (oy + dy));
      int cl = nb.clear();
      sc += (tr == 1 ? kTC : kTS)[std::clamp(cl, 0, 3)];
      ++tsf;
      if (cl >= 2) {
        w = nb;
        w.get_heights(h);
      } else
        break;
    }
    if (tr < 2 && !tsf && ts > 0) {
      int tv = 0;
      for (int x = 1; x <= 8; ++x)
        if (h[x - 1] >= h[x] + 1 && h[x + 1] >= h[x] + 1 &&
            std::min(h[x - 1], h[x + 1]) - h[x] == 1 && !w.occ(x, h[x]))
          ++tv;
      sc += (tr == 0 ? 55 : 40) * std::min(tv, 2);
    }
    int mh = std::max(emh, *std::max_element(h, h + 10));
    sc += (tr == 2 ? -65 : (tr == 1 ? -42 : -24)) * mh +
          (mh > 11 ? -140 * (mh - 11) : 0) + (mh > 15 ? -480 * (mh - 15) : 0) -
          165 * rg;
    auto [wl, wx] = get_well(w, h);
    static constexpr int kWM[10] = {25, 10, 10, 45, 40, 20, 45, 10, 10, 25};
    int ew = (tr == 0) ? std::min(wl, 4) : std::min(wl, 2);
    sc += ew * (tr == 0 ? 48 : 25) + ((ew > 0 && tr == 0) ? kWM[wx] : 0) -
          14 * get_bump(h, wx) +
          (tr == 2 ? -18 : -11) * get_trans(w, *std::max_element(h, h + 10));
    auto hm = get_hm(w, h, wx);
    sc += (tr == 2 ? -210 : (tr == 1 ? -185 : -175)) * hm.cav +
          (tr == 2 ? -115 : (tr == 1 ? -32 : -22)) * hm.ov +
          (tr == 2 ? -110 : (tr == 1 ? -70 : -35)) * hm.tb +
          (tr == 2 ? -60 : (tr == 1 ? -40 : -22)) * hm.hmin +
          (tr == 2 ? -40 : (tr == 1 ? -26 : -16)) * hm.cov;
    if (pcn > 0 && !hm.cav) {
      static constexpr int kPR[9] = {0, 1650, 720, 420, 240, 140, 90, 60, 40};
      sc += kPR[pcn];
    }
    if (b2b)
      sc += tr == 1 ? 140 : 120;
    if (ren > 1) {
      static constexpr int RS[5] = {120, 240, 380, 520, 680};
      sc +=
          (ren - 1) * 45 + (ren > 2 ? RS[std::clamp((ren - 2) / 2, 0, 4)] : 0);
    }
    tls_tt.store(key, sc);
    return sc;
  }

  std::pair<double, bool> qeval(const Action &act, bool cts,
                                bool cpc) const noexcept {
    ColBoard nb = b_;
    std::int8_t nh = hold_;
    std::uint8_t nc = nq_[0];
    auto nq = nq_;
    if (act.use_hold) {
      if (nh == -1) {
        nh = std::int8_t(cur_);
        nc = nq[1];
        for (int i = 0; i < 4; ++i)
          nq[i] = nq[i + 1];
      } else
        nh = std::int8_t(cur_);
    }
    int tr[4]{-1, -1, -1, -1}, trn = 0;
    for (auto [dx, dy] : kSRS.shapes[act.piece][act.rot]) {
      int gx = act.x + dx, gy = act.y + dy;
      if (gx < 0 || gx >= kW || gy < 0 || gy >= kTH)
        return {-100.0, false};
      nb.cols[gx] |= (1ULL << gy);
      if (nn_ && gy < 20) {
        bool s = false;
        for (int k = 0; k < trn; ++k)
          if (tr[k] == gy)
            s = true;
        if (!s)
          tr[trn++] = gy;
      }
    }
    int cl = nb.clear(), nha[10];
    nb.get_heights(nha);
    int nmh = *std::max_element(nha, nha + 10);
    int atk = 0, nren = cl ? ren_ + 1 : 0;
    bool nb2b = b2b_, bh = false, pc = false;
    if (cl > 0) {
      if (act.spin == 2)
        atk = cl == 1 ? 2 : (cl == 2 ? 4 : 6);
      else if (act.spin == 1)
        atk = cl >= 2 ? 1 : 0;
      else
        atk = cl == 4 ? 4 : (cl == 3 ? 2 : (cl == 2 ? 1 : 0));
      if (cl == 4 || act.spin) {
        if (nb2b) {
          atk += 1;
          bh = true;
        }
        nb2b = true;
      } else
        nb2b = false;
      static constexpr int CT[12] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5};
      atk += CT[std::min(11, nren)];
      pc = nb.empty();
      if (pc)
        atk += 10;
    }
    int can = std::min(atk, pend_), sent = atk - can, rg = pend_ - can,
        emh = nmh + ((!cl && rg > 0) ? std::min(8, rg) : 0);
    if (emh >= kVH)
      return {-99.0 - double(emh - kVH), false};
    if (nn_) {
      NNUEAcc tmp = na_;
      if (!cl) {
        for (int k = 0; k < trn; ++k) {
          int r = tr[k];
          std::uint16_t nm = 0;
          for (int c = 0; c < 10; ++c)
            nm |= std::uint16_t(((nb.cols[c] >> r) & 1ULL) << c);
          nn_->apply_row_delta(tmp, r, nr_[r], nm);
        }
      } else {
        std::uint16_t rows[20];
        nb.to_rows(rows);
        nn_->refresh_board(tmp, rows, nmh);
      }
      std::uint8_t mt =
          std::uint8_t((std::min(4, cl) & 7) | ((act.spin & 3) << 3) |
                       (act.use_hold ? 32 : 0) | (pc ? 64 : 0));
      auto out = nn_->eval(tmp, nc, nh < 0 ? 7 : std::uint8_t(nh), nq.data(),
                           nb2b ? 1 : 0, std::uint8_t(nren), std::uint8_t(rg),
                           std::uint8_t(emh), mt);
      return {double(out.policy_logit) + double(out.value) * 2.0, false};
    }
    double v =
        (acc_ +
         eval_act(act, cl, b2b_, nb2b, bh, nren, pc, can, sent, pend_, emh) +
         double(eval_tt(nb, nha, emh, nb2b, nren, rg, nh, nc, nq, bag_))) /
        100.0;
    bool sp = (cts && emh <= 15 && find_tslot(nb, nha).has_value()) ||
              (cpc && nmh <= 4 && pc_need(nb, nha, rg, nc, nq, nh) > 0);
    return {v, sp};
  }
};
static_assert(hb_mcts::GameEnv<TetrisVersusEnv>);

inline void print_duel(const TetrisVersusEnv &a, const TetrisVersusEnv &b,
                       std::string_view na, std::string_view nb, std::size_t t,
                       int as, int bs) {
  int tr = std::min(19, std::max({9, a.mh() + 1, b.mh() + 1}));
  std::cout << std::format(
      "\n[Duel #{}] {} (H:{},C:{},P:{},T2:{},T3:{},4L:{},PC:{},B2B:{},+{})  VS "
      " {} (H:{},C:{},P:{},T2:{},T3:{},4L:{},PC:{},B2B:{},+{})\n"
      "  +--------------------+          +--------------------+\n",
      t, na, TetrisVersusEnv::pch(a.hold()), TetrisVersusEnv::pch(a.cur()),
      a.pend(), a.t2(), a.t3(), a.t4(), a.pcc(), (a.b2b() ? "ON" : "off"), as,
      nb, TetrisVersusEnv::pch(b.hold()), TetrisVersusEnv::pch(b.cur()),
      b.pend(), b.t2(), b.t3(), b.t4(), b.pcc(), (b.b2b() ? "ON" : "off"), bs);
  for (int r = tr; r >= 0; --r)
    std::cout << std::format("{:2d}{}      {:2d}{}\n", r + 1, a.rstr(r), r + 1,
                             b.rstr(r));
  std::cout << "  +--------------------+          +--------------------+\n"
            << std::flush;
}

inline void print_one(const TetrisVersusEnv &e, std::string_view title) {
  int tr = std::min(19, std::max(9, e.mh() + 1));
  std::cout << std::format("\n{}\n  +--------------------+\n", title);
  for (int r = tr; r >= 0; --r)
    std::cout << std::format("{:2d}{}\n", r + 1, e.rstr(r));
  std::cout << "  +--------------------+\n" << std::flush;
}

inline void generate_training_data(hb_mcts::ThreadPool& pool, std::string_view out, std::size_t games, std::size_t bgt, const NNUEEngine* nn) {
    using namespace hb_mcts;
    NNUEEngine wr;
    if (!wr.open_writer(out)) { std::cerr << "Cannot open output" << std::endl; return; }
    std::cout << std::format("=== Gen AlphaZero Data -> {} ({} games, budget={}, NNUE={}) ===", out, games, bgt, (nn && nn->is_ready() ? "ON" : "Heur-Distill")) << std::endl;
    MCTSEngine<TetrisVersusEnv>::Config c{.rollout_max_depth = 0, .seed = 123456ULL};
    c.schedule.n0_max = 8.0; c.schedule.pw_coef = 2.4;
    MCTSEngine<TetrisVersusEnv> ag(c, &pool);
    struct StepRec { std::vector<TetrisVersusEnv::SampleSnap> cands; std::size_t chosen_idx = 0; float step_reward = 0.0f; };
    std::uint32_t gid = 0;
    auto t0 = std::chrono::steady_clock::now();
    auto flush_episode = [&](const std::vector<StepRec>& traj, float terminal_bonus) {
        float G = terminal_bonus;
        for (int t = int(traj.size()) - 1; t >= 0; --t) {
            G = traj[t].step_reward + 0.92f * G;
            const float real_v = std::clamp(G / 6.0f, -5.0f, 5.0f);
            const auto& cs = traj[t].cands;
            if (cs.size() < 2) continue;
            const float chosen_mcts = cs[traj[t].chosen_idx].mcts_v;
            ++gid;
            for (const auto& s : cs) {
                const float anchored = real_v + (s.mcts_v - chosen_mcts);
                const float vt = std::clamp(0.5f * anchored + 0.5f * s.mcts_v, -5.0f, 5.0f);
                wr.write_sample(s.rows, s.cur, s.hold, s.nq, s.b2b, s.cmb, s.pend, s.mh, s.meta, vt, s.pol, gid);
            }
        }
    };
    auto record_and_step = [&](TetrisVersusEnv& env, std::vector<StepRec>& traj) -> int {
        const auto mv = ag.search(env, bgt);
        const auto& st = ag.root_stats();
        std::size_t sv = 0; for (auto& x : st) sv += x.visits;
        StepRec rec{};
        if (st.size() >= 2 && sv) {
            const double base = env.acc_base();
            const std::size_t K = std::min<std::size_t>(16, st.size());
            rec.cands.reserve(K);
            for (std::size_t k = 0; k < K; ++k) {
                TetrisVersusEnv af = env; af.step(st[k].action);
                if (st[k].action == mv) rec.chosen_idx = k;
                const float mv_rel = float(std::clamp((st[k].ci.mean - base) / 10.0, -5.0, 5.0));
                rec.cands.push_back(af.make_snap(mv_rel, float(st[k].visits) / float(sv)));
            }
        }
        const auto pre_can = env.canceled(), pre_b2b = env.b2bh();
        const int sent = env.step_and_get_sent(mv);
        const int can_now = int(env.canceled() - pre_can);
        const bool b2b_now = env.b2bh() > pre_b2b;
        rec.step_reward = float(sent) + 0.85f * float(can_now) + (b2b_now ? 0.35f : 0.0f);
        traj.push_back(std::move(rec));
        return sent;
    };
    for (std::size_t g = 0; g < games; ++g) {
        const std::size_t mode = g % 3;
        if (mode == 1) {
            TetrisVersusEnv p1(20260000ULL + g * 7919ULL, false, nn), p2(20260000ULL + g * 7919ULL, false, nn);
            std::vector<StepRec> t1, t2; t1.reserve(180); t2.reserve(180);
            for (std::size_t s = 0; !p1.is_terminal() && !p2.is_terminal() && s < 180; ++s) {
                const int s1 = record_and_step(p1, t1), s2 = record_and_step(p2, t2);
                if (s1 > 0) p2.receive_garbage(s1);
                if (s2 > 0) p1.receive_garbage(s2);
            }
            const float b1 = p1.is_terminal() ? -10.0f : (p2.is_terminal() ? +8.0f : (p1.net() >= p2.net() ? +2.0f : -2.0f));
            const float b2 = p2.is_terminal() ? -10.0f : (p1.is_terminal() ? +8.0f : (p2.net() >= p1.net() ? +2.0f : -2.0f));
            flush_episode(t1, b1); flush_episode(t2, b2);
            std::cout << std::format("[Gen {}/{} 1v1] groups={} P1_APP={:.3f} P2_APP={:.3f}", g + 1, games, gid, p1.app(), p2.app()) << std::endl;
        } else {
            TetrisVersusEnv env(20260000ULL + g * 7919ULL, (mode == 2), nn);
            std::vector<StepRec> traj; traj.reserve(180);
            for (std::size_t s = 0; !env.is_terminal() && s < 160; ++s) {
                const int sent = record_and_step(env, traj);
                if (mode == 2 && sent > 0 && !env.is_terminal()) env.receive_garbage(sent);
            }
            flush_episode(traj, env.is_terminal() ? -10.0f : +1.0f);
            std::cout << std::format("[Gen {}/{} {}] groups={} APP={:.3f} T2={} PC={}", g + 1, games, (mode == 2 ? "Cheese" : "Sprint"), gid, env.app(), env.t2(), env.pcc()) << std::endl;
        }
    }
    const auto tot = wr.close_writer();
    std::cout << std::format("=== Exported {} samples ({} groups) with True G_t Backfill -> {} ===", tot, gid, out) << std::endl;
}

inline void run_duel(hb_mcts::ThreadPool & pool,
const NNUEEngine *nn = nullptr, std::size_t sp_pcs = 150,
std::size_t max_t = 250) {
using namespace hb_mcts;
bool use_nn = nn && nn->is_ready();
g_ttl.store(0);
g_tth.store(0);
auto rep = [&](std::string_view nm, const TetrisVersusEnv &e) {
std::cout << std::format(
"  [{:<16}] Pcs={} | Atk={} | Sent={} | Can={} | APP={:.4f} | "
          "B2B%={:.1f}% | T1/2/3/M={}/{}/{}/{} | 4L={} | B2B={}(Max={}) | "
          "Cmb={} | PC={}\n",
          nm, e.pieces(), e.atk(), e.sent(), e.canceled(), e.app(), e.b2b_pct(),
          e.t1(), e.t2(), e.t3(), e.tm(), e.t4(), e.b2bh(), e.mb2bs(), e.mcmb(),
          e.pcc());
    };

    std::cout << std::format(
        "\n=== Stage 6A: {}-Piece Sprint ({}, Budget=1600, {} threads) ===\n",
        sp_pcs, use_nn ? "NNUE" : "Pure-MCTS", pool.size());
    {
      TetrisVersusEnv e(20261001ULL, false, nn);
      MCTSEngine<TetrisVersusEnv>::Config c{.rollout_max_depth = 0,
                                            .seed = 77777ULL};
      c.schedule.n0_max = 8.0;
      c.schedule.pw_coef = 2.4;
      MCTSEngine<TetrisVersusEnv> ag(c, &pool);
      auto t0 = std::chrono::steady_clock::now();
      std::size_t sd = 0;
      while (!e.is_terminal() && e.pieces() < sp_pcs) {
        auto mv = ag.search(e, 1600);
        sd += ag.max_depth_reached();
        int sent = e.step_and_get_sent(mv);
        if (sent >= 4 || mv.spin == 2 || e.pieces() == sp_pcs)
          std::cout << std::format(
              "  [#{:3d}] {}{}(r{},x{},y{},sp={}) -> +{:2d} | Atk={:3d} | "
              "APP={:.4f} | T2={} T3={} 4L={} B2B={} PC={} | H={}\n",
              e.pieces(), mv.use_hold ? "[H]" : "",
              TetrisVersusEnv::pch(mv.piece), mv.rot, mv.x, mv.y, mv.spin, sent,
              e.atk(), e.app(), e.t2(), e.t3(), e.t4(), e.b2bh(), e.pcc(),
              e.mh());
      }
      double el = std::max(1e-6, std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count());
      std::cout << std::format(
          "=== 6A ({:.3f}s, {:.2f} PPS, AvgD={:.2f}) ===\n", el,
          double(e.pieces()) / el,
          double(sd) / std::max<std::size_t>(1, e.pieces()));
      rep(use_nn ? "NNUE Sprint" : "PW-HBTS Sprint", e);
    }

    std::string_view n1 = use_nn ? "NNUE-1600" : "MCTS-1600",
                     n2 = use_nn ? "Heur-1600" : "MCTS-800";
    std::cout << std::format(
        "\n=== Stage 6B: Arena Duel ({} vs {}, {} threads) ===\n", n1, n2,
        pool.size());
    {
      TetrisVersusEnv p1(20260001ULL, false, nn),
          p2(20260001ULL, false, nullptr);
      MCTSEngine<TetrisVersusEnv>::Config c1{.rollout_max_depth = 0,
                                             .seed = 55555ULL},
          c2{.rollout_max_depth = 0, .seed = 66666ULL};
      c1.schedule.n0_max = c2.schedule.n0_max = 8.0;
      c1.schedule.pw_coef = c2.schedule.pw_coef = 2.4;
      MCTSEngine<TetrisVersusEnv> a1(c1, &pool), a2(c2, &pool);
      auto t0 = std::chrono::steady_clock::now();
      std::size_t t = 0;
      while (!p1.is_terminal() && !p2.is_terminal() && t < max_t) {
        ++t;
        int s1 = p1.step_and_get_sent(a1.search(p1, 1600)),
            s2 = p2.step_and_get_sent(a2.search(p2, use_nn ? 1600 : 800));
        if (s1 > 0)
          p2.receive_garbage(s1);
        if (s2 > 0)
          p1.receive_garbage(s2);
        if (s1 >= 6 || s2 >= 6 || t % 50 == 0 || p1.is_terminal() ||
            p2.is_terminal())
          print_duel(p1, p2, n1, n2, t, s1, s2);
      }
      double el = std::max(1e-6, std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count());
      std::string w =
          (p2.is_terminal() && !p1.is_terminal()) ? std::format("{} (KO!)", n1)
          : (p1.is_terminal() && !p2.is_terminal())
              ? std::format("{} (KO!)", n2)
              : (p1.net() >= p2.net() ? std::format("{} (NetEff)", n1)
                                      : std::format("{} (NetEff)", n2));
      std::cout << std::format(
          "\n=== 6B Summary ({} turns, {:.3f}s) | WINNER: {} ===\n", t, el, w);
      rep(n1, p1);
      rep(n2, p2);
    }

    std::cout << "\n=== Stage 6C: Self-Attack 100%-Messy-Cheese Crucible (Max "
                 "250 Pcs, Budget=1600) ===\n";
    {
      TetrisVersusEnv se(20269999ULL, true, nn);
      MCTSEngine<TetrisVersusEnv>::Config c{.rollout_max_depth = 0,
                                            .seed = 99991ULL};
      c.schedule.n0_max = 8.0;
      c.schedule.pw_coef = 2.4;
      MCTSEngine<TetrisVersusEnv> ag(c, &pool);
      auto t0 = std::chrono::steady_clock::now();
      while (!se.is_terminal() && se.pieces() < 250) {
        auto mv = ag.search(se, 1600);
        int sent = se.step_and_get_sent(mv);
        if (sent > 0 && !se.is_terminal())
          se.receive_garbage(sent);
        if (sent >= 5 || se.mh() >= 16 || se.pieces() % 50 == 0 ||
            se.is_terminal())
          print_one(
              se,
              std::format(
                  "[Self-Atk #{}] {}{}(sp={}) -> +{} | P:{} | H:{}(Pk:{}) | "
                  "APP:{:.4f} | B2B%:{:.1f}% | Can:{} | T1/2/3/4={}/{}/{}/{}",
                  se.pieces(), mv.use_hold ? "[H]" : "",
                  TetrisVersusEnv::pch(mv.piece), mv.spin, sent, se.pend(),
                  se.mh(), se.pk(), se.app(), se.b2b_pct(), se.canceled(),
                  se.t1(), se.t2(), se.t3(), se.t4()));
      }
      double el = std::max(1e-6, std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count());
      std::string_view v =
          !se.is_terminal()
              ? (se.b2b_pct() >= 60.0
                     ? "[ELITE! SURVIVED 250 PCS WITH >60% B2B!]"
                     : "[SURVIVED 250 PCS - MESSY DOWNSTACK + CHEESE T-SPIN!]")
              : (se.dg() && se.app() >= 0.75 && se.b2b_pct() >= 60.0
                     ? "[VALID SELF-OVERKILL!]"
                     : "[INVALID / DRY SUICIDE]");
      std::cout << std::format(
          "\n=== 6C Summary ({} pcs, {:.3f}s, PkH={}) ===\n  Verdict: {}\n",
          se.pieces(), el, se.pk(), v);
      rep("Self-Attack AI", se);
    }

    pool.parallel_run(pool.size(), [](std::size_t) { flush_tt(); });
    auto ttl = g_ttl.load(), tth = g_tth.load();
    std::cout << std::format("\n[Eval-TT Stats] HitRate={:.2f}% [{}/{}]\n",
                             ttl ? 100.0 * double(tth) / ttl : 0.0, tth, ttl);
  }
} // namespace bench_tetris_vs

int main(int argc, char **argv) {
  bool only_vs = false, only_mar = false, gen = false;
  std::size_t ml = 1000, mb = 600, gg = 20, gb = 800;
  std::string np, go = "selfplay.bin";
  for (int i = 1; i < argc; ++i) {
    std::string_view a(argv[i]);
    if (a == "--vs")
      only_vs = true;
    else if (a == "--nnue" && i + 1 < argc)
      np = argv[++i];
    else if (a == "--gen-data" && i + 1 < argc) {
      gen = true;
      go = argv[++i];
      if (i + 1 < argc && std::atoll(argv[i + 1]) > 0)
        gg = std::size_t(std::atoll(argv[++i]));
      if (i + 1 < argc && std::atoll(argv[i + 1]) > 0)
        gb = std::size_t(std::atoll(argv[++i]));
    } else if (a == "--marathon") {
      only_mar = true;
      if (i + 1 < argc && std::atoll(argv[i + 1]) > 0)
        ml = std::size_t(std::atoll(argv[++i]));
      if (i + 1 < argc && std::atoll(argv[i + 1]) > 0)
        mb = std::size_t(std::atoll(argv[++i]));
    } else if (i == 1 && std::atoll(argv[i]) > 0) {
      only_mar = true;
      ml = std::size_t(std::atoll(argv[i]));
      if (i + 1 < argc && std::atoll(argv[i + 1]) > 0)
        mb = std::size_t(std::atoll(argv[++i]));
    }
  }
  (void)bench_2048::Game2048::tables();
  hb_mcts::ThreadPool pool;
  std::cout << std::format(
      "[System] Lock-Free ThreadPool ready with {} threads.\n", pool.size());
  bench_tetris_vs::NNUEEngine nnue;
  const bench_tetris_vs::NNUEEngine *nn = nullptr;
  if (!np.empty()) {
    if (nnue.load(np)) {
      nn = &nnue;
      std::cout << std::format("[NNUE] Loaded Pimpl weights: {}\n", np);
    } else
      std::cerr << std::format(
          "[NNUE] Failed to load {}, fallback to Pure-MCTS.\n", np);
  }
  std::cout << "\n";
  if (gen) {
    bench_tetris_vs::generate_training_data(pool, go, gg, gb, nn);
    return 0;
  }
  if (only_vs) {
    bench_tetris_vs::run_duel(pool, nn);
    return 0;
  }
  if (only_mar) {
    bench_tetris_marathon::run(pool, ml, mb);
    return 0;
  }
  bench_mdp::run();
  bench_nim::run();
  bench_ttt::run();
  bench_2048::run(pool);
  bench_tetris_marathon::run(pool, ml, mb);
  bench_tetris_vs::run_duel(pool, nn);
  return 0;
}
