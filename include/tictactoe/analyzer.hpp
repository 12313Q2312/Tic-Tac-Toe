#pragma once

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tictactoe/board.hpp"
#include "tictactoe/minimax.hpp"
#include "tictactoe/opponents.hpp"
#include "tictactoe/rl_agent.hpp"

namespace ttt {

struct WinningLine {
  std::vector<int> moves;  // Representative full winning move sequence (X, O, X, O, ...)
  int ai_steps = 0;        // Number of moves made by AI (<=5 for X, <=4 for O)
  double probability = 0.0;  // Combined exact probability of this distinct winning trap
  int variant_count = 1;     // Merged D4-symmetric + helpless-final-block variants
  std::string finish_note;   // Explains the final fork/kill finish
  std::string trap_summary;  // Explains where opponent blundered & how AI trapped
};

class TopLinesAnalyzer {
 public:
  TopLinesAnalyzer(const MinimaxSolver& solver,
                   const HumanOpponentPool& opponents,
                   const SafeTrapQLearningAgent& agent)
      : solver_(solver), opponents_(opponents), agent_(agent) {}

  // Extracts the Top K structurally distinct winning trap playbooks when AI plays
  // `ai_role` using its trained Safe+RL policy against the human opponent pool.
  //
  // Deduplication rules:
  //   1. D4 symmetry merging (rotations & reflections are treated as one playbook).
  //   2. Fork-endgame merging: if AI already created a >=2 threat Fork on its
  //      penultimate move, the opponent's helpless final reply (blocking threat A
  //      vs threat B before losing on the very next ply) is grouped into the same
  //      distinct trap strategy with summed probability.
  std::vector<WinningLine> extract_top_winning_lines(Player ai_role,
                                                     size_t top_k = 5) const {
    std::map<std::vector<int>, WinningLine> grouped;
    Board empty;
    std::vector<int> path;
    dfs_collect(empty, ai_role, 1.0, path, grouped);

    std::vector<WinningLine> results;
    results.reserve(grouped.size());
    for (auto& kv : grouped) {
      kv.second.trap_summary = describe_trap(kv.second.moves, ai_role);
      kv.second.finish_note = describe_finish(kv.second.moves, ai_role);
      results.push_back(std::move(kv.second));
    }

    std::sort(results.begin(), results.end(),
              [](const WinningLine& a, const WinningLine& b) {
                if (std::abs(a.probability - b.probability) > 1e-12) {
                  return a.probability > b.probability;
                }
                if (a.ai_steps != b.ai_steps) return a.ai_steps < b.ai_steps;
                return a.moves < b.moves;
              });

    if (results.size() > top_k) results.resize(top_k);
    return results;
  }

  static std::string format_move_sequence(const std::vector<int>& moves) {
    std::ostringstream oss;
    for (size_t i = 0; i < moves.size(); ++i) {
      char who = (i % 2 == 0) ? 'X' : 'O';
      oss << who << ":" << Board::cell_label(moves[i]);
      if (i + 1 < moves.size()) oss << " -> ";
    }
    return oss.str();
  }

 private:
  const MinimaxSolver& solver_;
  const HumanOpponentPool& opponents_;
  const SafeTrapQLearningAgent& agent_;

  // Canonicalize a sequence under D4 symmetry and return the transform id used
  static std::pair<std::vector<int>, int> canonicalize_sequence_with_sym(
      const std::vector<int>& seq) {
    std::vector<int> best = seq;
    int best_t = 0;
    std::vector<int> cand(seq.size());
    for (int t = 1; t < kNumSymmetries; ++t) {
      for (size_t i = 0; i < seq.size(); ++i) {
        cand[i] = kSymPerm[t][seq[i]];
      }
      if (cand < best) {
        best = cand;
        best_t = t;
      }
    }
    return {best, best_t};
  }

  // Group key: if AI already created a double-threat Fork 2 plies before the end,
  // group by the canonical prefix up to that Fork move so opponent's helpless
  // final-turn choices merge into one distinct trap strategy.
  static std::pair<std::vector<int>, std::vector<int>> make_group_key_and_rep(
      const std::vector<int>& path, Player ai_role) {
    bool penultimate_is_fork = false;
    if (path.size() >= 3) {
      Board b;
      for (size_t i = 0; i + 2 < path.size(); ++i) {
        b = b.play(path[i]);
      }
      // After AI's penultimate move (path[size-3]), check if AI has >= 2 instant wins
      if (popcount16(immediate_winning_mask(b, ai_role)) >= 2) {
        penultimate_is_fork = true;
      }
    }

    if (penultimate_is_fork) {
      std::vector<int> prefix(path.begin(), path.end() - 2);
      auto [canon_prefix, sym_t] = canonicalize_sequence_with_sym(prefix);
      std::vector<int> rep(path.size());
      for (size_t i = 0; i < path.size(); ++i) {
        rep[i] = kSymPerm[sym_t][path[i]];
      }
      return {canon_prefix, rep};
    } else {
      auto [canon_full, sym_t] = canonicalize_sequence_with_sym(path);
      (void)sym_t;
      return {canon_full, canon_full};
    }
  }

  void dfs_collect(const Board& b, Player ai_role, double prob,
                   std::vector<int>& path,
                   std::map<std::vector<int>, WinningLine>& out) const {
    if (prob <= 0.0) return;

    if (b.is_terminal()) {
      if (b.winner() == ai_role) {
        int ai_steps = 0;
        for (size_t i = 0; i < path.size(); ++i) {
          Player p = (i % 2 == 0) ? Player::X : Player::O;
          if (p == ai_role) ++ai_steps;
        }
        auto [key, rep] = make_group_key_and_rep(path, ai_role);
        auto it = out.find(key);
        if (it == out.end()) {
          WinningLine line;
          line.moves = rep;
          line.ai_steps = ai_steps;
          line.probability = prob;
          line.variant_count = 1;
          out.emplace(key, std::move(line));
        } else {
          it->second.probability += prob;
          it->second.variant_count += 1;
          if (rep < it->second.moves) {
            it->second.moves = rep;
          }
        }
      }
      return;
    }

    if (b.current_player() == ai_role) {
      int a = agent_.best_safe_action(b);
      path.push_back(a);
      dfs_collect(b.play(a), ai_role, prob, path, out);
      path.pop_back();
    } else {
      ActionProbs opp_p = opponents_.mixture_probs(b);
      for (int a = 0; a < kBoardCells; ++a) {
        if (opp_p[a] <= 0.0) continue;
        path.push_back(a);
        dfs_collect(b.play(a), ai_role, prob * opp_p[a], path, out);
        path.pop_back();
      }
    }
  }

  std::string describe_finish(const std::vector<int>& seq, Player ai_role) const {
    if (seq.size() < 3) return "";
    Board b;
    for (size_t i = 0; i + 2 < seq.size(); ++i) {
      b = b.play(seq[i]);
    }
    uint16_t threats = immediate_winning_mask(b, ai_role);
    if (popcount16(threats) >= 2) {
      std::vector<int> pts;
      for (int c = 0; c < kBoardCells; ++c) {
        if ((threats >> c) & 1u) pts.push_back(c);
      }
      std::ostringstream oss;
      oss << "双杀听牌点: ";
      for (size_t i = 0; i < pts.size(); ++i) {
        oss << Board::cell_label(pts[i]);
        if (i + 1 < pts.size()) oss << " & ";
      }
      oss << " (对手任挡其一，我方落另一点即胜)";
      return oss.str();
    }
    return "对手漏防直接连三获胜";
  }

  std::string describe_trap(const std::vector<int>& seq, Player ai_role) const {
    Board b;
    int first_blunder_ply = -1;
    bool fork_created = false;
    int fork_ply = -1;

    for (size_t i = 0; i < seq.size(); ++i) {
      Player mover = b.current_player();
      int move = seq[i];
      int before_out = solver_.query(b).outcome;
      Board next = b.play(move);
      int after_out_for_mover = -solver_.query(next).outcome;

      if (mover != ai_role && first_blunder_ply == -1 && before_out == 0 &&
          after_out_for_mover == -1) {
        first_blunder_ply = static_cast<int>(i + 1);
      }

      if (mover == ai_role && !next.is_terminal()) {
        uint16_t threats = immediate_winning_mask(next, ai_role);
        if (popcount16(threats) >= 2 && !fork_created) {
          fork_created = true;
          fork_ply = static_cast<int>(i + 1);
        }
      }
      b = next;
    }

    std::ostringstream oss;
    if (first_blunder_ply != -1) {
      oss << "对手第" << first_blunder_ply << "手失误";
    } else {
      oss << "对手漏挡";
    }
    if (fork_created) {
      oss << "，AI在第" << fork_ply << "手构成双听(Fork)绝杀";
    } else {
      oss << "，AI直接连三终结";
    }
    return oss.str();
  }
};

}  // namespace ttt
