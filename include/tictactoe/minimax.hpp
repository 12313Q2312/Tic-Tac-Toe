#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "tictactoe/board.hpp"

namespace ttt {

struct SolveInfo {
  bool computed = false;
  int outcome = 0;          // Exact Negamax value from current player's view: +1 win, 0 draw, -1 loss
  int depth_score = 0;      // +10 - plies_to_win (faster win preferred), 0 draw, -10 + plies_to_loss
  uint16_t safe_mask = 0;   // All legal moves preserving optimal outcome (hard non-losing shield)
  uint16_t fastest_mask = 0;// Subset of safe moves achieving optimal depth_score
};

class MinimaxSolver {
 public:
  MinimaxSolver() { solve_all(); }

  const SolveInfo& query(const Board& b) const { return table_[b.encode()]; }

  const SolveInfo& query_code(int code) const { return table_[code]; }

  uint16_t safe_action_mask(const Board& b) const {
    const auto& info = table_[b.encode()];
    // If winning, restrict to fastest forced wins? No: allow all forced wins so RL/analyzer
    // still wins 100%, or prefer fastest_mask when outcome == +1 so games finish cleanly.
    // Using safe_mask guarantees exact optimal outcome (+1 stays +1, 0 stays 0).
    return info.safe_mask;
  }

  std::vector<int> safe_actions(const Board& b) const {
    std::vector<int> actions;
    uint16_t mask = safe_action_mask(b);
    for (int i = 0; i < kBoardCells; ++i) {
      if ((mask >> i) & 1u) actions.push_back(i);
    }
    return actions;
  }

  int move_outcome(const Board& b, int cell) const {
    Board next = b.play(cell);
    return -table_[next.encode()].outcome;
  }

  int move_depth_score(const Board& b, int cell) const {
    Board next = b.play(cell);
    return -table_[next.encode()].depth_score;
  }

  int reachable_states_count() const { return reachable_states_; }

 private:
  std::array<SolveInfo, kNumStates> table_{};
  int reachable_states_ = 0;

  void solve_all() {
    Board empty;
    negamax(empty);
  }

  const SolveInfo& negamax(const Board& b) {
    int code = b.encode();
    if (table_[code].computed) return table_[code];

    SolveInfo info;
    info.computed = true;
    ++reachable_states_;

    Player w = b.winner();
    if (w != Player::Empty) {
      // The previous player just completed 3-in-a-row, so current player has already lost.
      info.outcome = -1;
      info.depth_score = -10;
      info.safe_mask = 0;
      info.fastest_mask = 0;
      table_[code] = info;
      return table_[code];
    }

    if (b.is_full()) {
      info.outcome = 0;
      info.depth_score = 0;
      info.safe_mask = 0;
      info.fastest_mask = 0;
      table_[code] = info;
      return table_[code];
    }

    int best_outcome = -2;
    int best_depth = -100;
    std::array<int, kBoardCells> child_outcomes{};
    std::array<int, kBoardCells> child_depths{};
    uint16_t empty = b.empty_mask();

    for (int cell = 0; cell < kBoardCells; ++cell) {
      if (!((empty >> cell) & 1u)) continue;
      Board next = b.play(cell);
      const SolveInfo& child = negamax(next);

      int val_outcome = -child.outcome;
      // Decay magnitude by 1 per ply so faster wins (+9 > +7) and slower losses (-7 > -9) rank higher
      int val_depth = 0;
      if (child.depth_score > 0) {
        val_depth = -(child.depth_score - 1);
      } else if (child.depth_score < 0) {
        val_depth = -(child.depth_score + 1);
      }

      child_outcomes[cell] = val_outcome;
      child_depths[cell] = val_depth;
      if (val_outcome > best_outcome) best_outcome = val_outcome;
      if (val_depth > best_depth) best_depth = val_depth;
    }

    uint16_t safe_mask = 0;
    uint16_t fastest_mask = 0;
    for (int cell = 0; cell < kBoardCells; ++cell) {
      if (!((empty >> cell) & 1u)) continue;
      if (child_outcomes[cell] == best_outcome) {
        safe_mask |= static_cast<uint16_t>(1u << cell);
      }
      if (child_depths[cell] == best_depth) {
        fastest_mask |= static_cast<uint16_t>(1u << cell);
      }
    }

    info.outcome = best_outcome;
    info.depth_score = best_depth;
    info.safe_mask = safe_mask;
    info.fastest_mask = fastest_mask;
    table_[code] = info;
    return table_[code];
  }
};

}  // namespace ttt
