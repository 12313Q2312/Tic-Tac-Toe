#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "tictactoe/board.hpp"
#include "tictactoe/minimax.hpp"
#include "tictactoe/opponents.hpp"

namespace ttt {

struct EvalMetrics {
  double win_rate = 0.0;
  double draw_rate = 0.0;
  double loss_rate = 0.0;
};

struct TrainConfig {
  int episodes_per_role = 250000;
  double alpha_start = 0.25;
  double alpha_end = 0.01;
  double gamma = 0.98;  // Slight discount favors faster traps/wins
  double epsilon_start = 0.30;
  double epsilon_end = 0.02;
  uint64_t seed = 20261206ULL;
};

// Constrained Tabular Q-Learning Agent (Afterstate Value Formulation):
//   - Hard Safety Shield: restricts all exploration, updates, and greedy selection
//     to MinimaxSolver::safe_action_mask(board), guaranteeing 0% loss rate.
//   - Exact D4 Stabilizer Symmetry Sharing: indexes Q(s, a) by the canonical code
//     of the post-move afterstate `b.play(a).canonicalize().code`. Two moves that
//     are symmetric under the board's stabilizer group (e.g., all 4 corners on an
//     empty board) automatically share the exact same value entry!
class SafeTrapQLearningAgent {
 public:
  SafeTrapQLearningAgent(const MinimaxSolver& solver,
                         const HumanOpponentPool& opponents)
      : solver_(solver), opponents_(opponents) {
    v_afterstate_.fill(0.0);
  }

  void train(const TrainConfig& cfg = TrainConfig{}) {
    std::mt19937_64 rng(cfg.seed);
    train_role(Player::X, cfg, rng);
    train_role(Player::O, cfg, rng);
  }

  double q_value(const Board& b, int action) const {
    int after_canon = b.play(action).canonicalize().code;
    return v_afterstate_[after_canon];
  }

  // Deterministic greedy action within the hard Safe Action Mask.
  // Ties broken by faster forced win depth_score, then lowest cell index.
  int best_safe_action(const Board& b) const {
    uint16_t safe = solver_.safe_action_mask(b);
    int best_a = -1;
    double best_q = -std::numeric_limits<double>::infinity();
    int best_depth = -1000;

    for (int a = 0; a < kBoardCells; ++a) {
      if (!((safe >> a) & 1u)) continue;
      double q = q_value(b, a);
      int d = solver_.move_depth_score(b, a);
      if (best_a == -1 || q > best_q + 1e-9 ||
          (std::abs(q - best_q) <= 1e-9 && d > best_depth)) {
        best_a = a;
        best_q = q;
        best_depth = d;
      }
    }
    return best_a;
  }

  // Returns all safe actions sorted by learned trap Q-value descending
  std::vector<std::pair<int, double>> ranked_safe_actions(const Board& b) const {
    uint16_t safe = solver_.safe_action_mask(b);
    std::vector<std::pair<int, double>> res;
    for (int a = 0; a < kBoardCells; ++a) {
      if (!((safe >> a) & 1u)) continue;
      res.emplace_back(a, q_value(b, a));
    }
    std::sort(res.begin(), res.end(), [&](const auto& lhs, const auto& rhs) {
      if (std::abs(lhs.second - rhs.second) > 1e-9) {
        return lhs.second > rhs.second;
      }
      return solver_.move_depth_score(b, lhs.first) >
             solver_.move_depth_score(b, rhs.first);
    });
    return res;
  }

  // Exact analytical policy evaluation against the human opponent mixture
  // (zero sampling noise: computes exact probability tree expectation).
  EvalMetrics exact_evaluate(Player ai_role, bool use_rl_policy) const {
    Board empty;
    return eval_recursive(empty, ai_role, use_rl_policy);
  }

  // Exact theoretical upper bound on win rate achievable by ANY guaranteed
  // non-losing policy against the composite human opponent pool.
  double exact_safe_optimal_win_rate(Player ai_role) const {
    std::array<double, kNumStates> dp{};
    std::array<bool, kNumStates> vis{};
    Board empty;
    return dp_opt_win(empty, ai_role, dp, vis);
  }

 private:
  const MinimaxSolver& solver_;
  const HumanOpponentPool& opponents_;
  // Afterstate table indexed by canonical board code (0..19682).
  // X-afterstates (odd ply) and O-afterstates (even ply) are strictly disjoint.
  std::array<double, kNumStates> v_afterstate_{};

  double max_safe_q(const Board& b) const {
    if (b.is_terminal()) return 0.0;
    uint16_t safe = solver_.safe_action_mask(b);
    double best = -std::numeric_limits<double>::infinity();
    for (int a = 0; a < kBoardCells; ++a) {
      if (!((safe >> a) & 1u)) continue;
      double q = q_value(b, a);
      if (q > best) best = q;
    }
    return (best == -std::numeric_limits<double>::infinity()) ? 0.0 : best;
  }

  int select_safe_eps_greedy(const Board& b, double eps,
                             std::mt19937_64& rng) const {
    auto safe_list = solver_.safe_actions(b);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (u01(rng) < eps) {
      std::uniform_int_distribution<size_t> idx_dist(0, safe_list.size() - 1);
      return safe_list[idx_dist(rng)];
    }
    return best_safe_action(b);
  }

  void train_role(Player ai_role, const TrainConfig& cfg, std::mt19937_64& rng) {
    const int N = cfg.episodes_per_role;
    for (int ep = 0; ep < N; ++ep) {
      double progress = static_cast<double>(ep) / static_cast<double>(N);
      double alpha = cfg.alpha_start * (1.0 - progress) + cfg.alpha_end * progress;
      double eps = cfg.epsilon_start * (1.0 - progress) + cfg.epsilon_end * progress;

      Board b;
      if (ai_role == Player::O) {
        int opp_a = opponents_.sample_mixture_move(b, rng);
        b = b.play(opp_a);
      }

      while (!b.is_terminal()) {
        int a = select_safe_eps_greedy(b, eps, rng);
        Board after_ai = b.play(a);
        int after_code = after_ai.canonicalize().code;

        double reward = 0.0;
        double target = 0.0;

        if (after_ai.is_terminal()) {
          Player w = after_ai.winner();
          reward = (w == ai_role) ? 1.0 : (w == Player::Empty ? 0.0 : -1.0);
          target = reward;
          v_afterstate_[after_code] +=
              alpha * (target - v_afterstate_[after_code]);
          break;
        }

        int opp_a = opponents_.sample_mixture_move(after_ai, rng);
        Board next_b = after_ai.play(opp_a);

        if (next_b.is_terminal()) {
          Player w = next_b.winner();
          reward = (w == ai_role) ? 1.0 : (w == Player::Empty ? 0.0 : -1.0);
          target = reward;
          v_afterstate_[after_code] +=
              alpha * (target - v_afterstate_[after_code]);
          break;
        } else {
          target = reward + cfg.gamma * max_safe_q(next_b);
          v_afterstate_[after_code] +=
              alpha * (target - v_afterstate_[after_code]);
          b = next_b;
        }
      }
    }
  }

  EvalMetrics eval_recursive(const Board& b, Player ai_role,
                             bool use_rl_policy) const {
    if (b.is_terminal()) {
      Player w = b.winner();
      if (w == ai_role) return {1.0, 0.0, 0.0};
      if (w == Player::Empty) return {0.0, 1.0, 0.0};
      return {0.0, 0.0, 1.0};
    }

    if (b.current_player() == ai_role) {
      if (use_rl_policy) {
        int a = best_safe_action(b);
        return eval_recursive(b.play(a), ai_role, true);
      } else {
        auto safe = solver_.safe_actions(b);
        EvalMetrics avg{};
        double inv = 1.0 / static_cast<double>(safe.size());
        for (int a : safe) {
          EvalMetrics m = eval_recursive(b.play(a), ai_role, false);
          avg.win_rate += inv * m.win_rate;
          avg.draw_rate += inv * m.draw_rate;
          avg.loss_rate += inv * m.loss_rate;
        }
        return avg;
      }
    } else {
      ActionProbs opp_p = opponents_.mixture_probs(b);
      EvalMetrics agg{};
      for (int a = 0; a < kBoardCells; ++a) {
        if (opp_p[a] <= 0.0) continue;
        EvalMetrics m = eval_recursive(b.play(a), ai_role, use_rl_policy);
        agg.win_rate += opp_p[a] * m.win_rate;
        agg.draw_rate += opp_p[a] * m.draw_rate;
        agg.loss_rate += opp_p[a] * m.loss_rate;
      }
      return agg;
    }
  }

  double dp_opt_win(const Board& b, Player ai_role,
                    std::array<double, kNumStates>& dp,
                    std::array<bool, kNumStates>& vis) const {
    int code = b.encode();
    if (vis[code]) return dp[code];
    vis[code] = true;

    if (b.is_terminal()) {
      dp[code] = (b.winner() == ai_role) ? 1.0 : 0.0;
      return dp[code];
    }

    if (b.current_player() == ai_role) {
      double best = -1.0;
      uint16_t safe = solver_.safe_action_mask(b);
      for (int a = 0; a < kBoardCells; ++a) {
        if (!((safe >> a) & 1u)) continue;
        double v = dp_opt_win(b.play(a), ai_role, dp, vis);
        if (v > best) best = v;
      }
      dp[code] = best;
    } else {
      ActionProbs opp_p = opponents_.mixture_probs(b);
      double expected = 0.0;
      for (int a = 0; a < kBoardCells; ++a) {
        if (opp_p[a] <= 0.0) continue;
        expected += opp_p[a] * dp_opt_win(b.play(a), ai_role, dp, vis);
      }
      dp[code] = expected;
    }
    return dp[code];
  }
};

}  // namespace ttt
