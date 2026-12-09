#pragma once

#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "tictactoe/board.hpp"
#include "tictactoe/minimax.hpp"

namespace ttt {

using ActionProbs = std::array<double, kBoardCells>;

// Returns mask of immediate 1-ply winning moves for player `p` on board `b`.
inline uint16_t immediate_winning_mask(const Board& b, Player p) {
  uint16_t my_mask = (p == Player::X) ? b.x_mask : b.o_mask;
  uint16_t empty = b.empty_mask();
  uint16_t wins = 0;
  for (int i = 0; i < kBoardCells; ++i) {
    if (!((empty >> i) & 1u)) continue;
    if (Board::mask_wins(static_cast<uint16_t>(my_mask | (1u << i)))) {
      wins |= static_cast<uint16_t>(1u << i);
    }
  }
  return wins;
}

inline int sample_action(const ActionProbs& probs, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double u = dist(rng);
  double cum = 0.0;
  int last_nonzero = -1;
  for (int i = 0; i < kBoardCells; ++i) {
    if (probs[i] > 0.0) {
      last_nonzero = i;
      cum += probs[i];
      if (u <= cum) return i;
    }
  }
  return last_nonzero;
}

// Bounded-rationality human opponent pool.
// Models realistic human play:
//   1. TacticalHuman (50%): Always wins in 1, always blocks 1-ply threat,
//      misses 2-ply forks; otherwise prefers center > corners > edges.
//   2. SoftmaxMinimax (35%): Experienced player who mostly sees ahead,
//      samples via Boltzmann distribution over Negamax scores (tau = 0.65),
//      always takes 1-ply immediate win.
//   3. CasualHuman (15%): Always wins in 1, blocks 1-ply threats 75% of the time,
//      otherwise plays uniformly among legal squares.
class HumanOpponentPool {
 public:
  explicit HumanOpponentPool(const MinimaxSolver& solver) : solver_(solver) {}

  ActionProbs tactical_human_probs(const Board& b) const {
    ActionProbs probs{};
    Player me = b.current_player();
    Player opp = opponent(me);

    uint16_t win_m = immediate_winning_mask(b, me);
    if (win_m) return uniform_from_mask(win_m);

    uint16_t block_m = immediate_winning_mask(b, opp);
    if (block_m) return uniform_from_mask(block_m);

    // Human positional intuition: center (2.0) > corners (1.5) > edges (1.0)
    constexpr std::array<double, 9> kPosBias = {
        1.5, 1.0, 1.5,
        1.0, 2.0, 1.0,
        1.5, 1.0, 1.5};
    uint16_t empty = b.empty_mask();
    double total = 0.0;
    for (int i = 0; i < kBoardCells; ++i) {
      if ((empty >> i) & 1u) {
        probs[i] = kPosBias[i];
        total += kPosBias[i];
      }
    }
    for (double& p : probs) p /= total;
    return probs;
  }

  ActionProbs softmax_minimax_probs(const Board& b, double tau = 0.65) const {
    ActionProbs probs{};
    Player me = b.current_player();
    uint16_t win_m = immediate_winning_mask(b, me);
    if (win_m) return uniform_from_mask(win_m);

    uint16_t empty = b.empty_mask();
    std::array<double, kBoardCells> logits{};
    double max_logit = -1e9;
    for (int i = 0; i < kBoardCells; ++i) {
      if (!((empty >> i) & 1u)) continue;
      int out = solver_.move_outcome(b, i);
      double logit = static_cast<double>(out) / tau;
      logits[i] = logit;
      if (logit > max_logit) max_logit = logit;
    }

    double sum_exp = 0.0;
    for (int i = 0; i < kBoardCells; ++i) {
      if (!((empty >> i) & 1u)) continue;
      probs[i] = std::exp(logits[i] - max_logit);
      sum_exp += probs[i];
    }
    for (double& p : probs) p /= sum_exp;
    return probs;
  }

  ActionProbs casual_human_probs(const Board& b) const {
    ActionProbs probs{};
    Player me = b.current_player();
    Player opp = opponent(me);

    uint16_t win_m = immediate_winning_mask(b, me);
    if (win_m) return uniform_from_mask(win_m);

    ActionProbs unif = uniform_from_mask(b.empty_mask());
    uint16_t block_m = immediate_winning_mask(b, opp);
    if (!block_m) return unif;

    ActionProbs blk = uniform_from_mask(block_m);
    for (int i = 0; i < kBoardCells; ++i) {
      probs[i] = 0.75 * blk[i] + 0.25 * unif[i];
    }
    return probs;
  }

  // Exact mixture distribution representing the composite human population
  ActionProbs mixture_probs(const Board& b) const {
    ActionProbs p_tac = tactical_human_probs(b);
    ActionProbs p_soft = softmax_minimax_probs(b);
    ActionProbs p_cas = casual_human_probs(b);
    ActionProbs mix{};
    for (int i = 0; i < kBoardCells; ++i) {
      mix[i] = 0.50 * p_tac[i] + 0.35 * p_soft[i] + 0.15 * p_cas[i];
    }
    return mix;
  }

  int sample_mixture_move(const Board& b, std::mt19937_64& rng) const {
    return sample_action(mixture_probs(b), rng);
  }

  int sample_tactical_move(const Board& b, std::mt19937_64& rng) const {
    return sample_action(tactical_human_probs(b), rng);
  }

 private:
  const MinimaxSolver& solver_;

  static ActionProbs uniform_from_mask(uint16_t mask) {
    ActionProbs probs{};
    int cnt = popcount16(mask);
    double p = 1.0 / static_cast<double>(cnt);
    for (int i = 0; i < kBoardCells; ++i) {
      if ((mask >> i) & 1u) probs[i] = p;
    }
    return probs;
  }
};

}  // namespace ttt
