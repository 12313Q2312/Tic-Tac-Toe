#include <cassert>
#include <cmath>
#include <iostream>

#include "tictactoe/analyzer.hpp"
#include "tictactoe/board.hpp"
#include "tictactoe/minimax.hpp"
#include "tictactoe/opponents.hpp"
#include "tictactoe/rl_agent.hpp"

using namespace ttt;

static void test_d4_symmetries() {
  for (int t = 0; t < kNumSymmetries; ++t) {
    for (int i = 0; i < kBoardCells; ++i) {
      assert(kSymInvPerm[t][kSymPerm[t][i]] == i);
      assert(kSymPerm[t][kSymInvPerm[t][i]] == i);
    }
  }

  Board b;
  b = b.play(0).play(4).play(8).play(1);
  CanonicalState c0 = b.canonicalize();
  for (int t = 0; t < kNumSymmetries; ++t) {
    Board bt = b.transform(t);
    assert(bt.canonicalize().code == c0.code);
  }
  std::cout << "[PASS] test_d4_symmetries\n";
}

static void test_minimax_zero_loss_invariant(const MinimaxSolver& solver) {
  Board empty;
  assert(solver.reachable_states_count() == 5478);
  assert(solver.query(empty).outcome == 0);
  // Every opening move on an empty 3x3 board is a theoretical draw under optimal play
  assert(popcount16(solver.safe_action_mask(empty)) == 9);

  // Exhaustively verify that if AI plays ANY move in safe_action_mask from empty,
  // AI NEVER loses against ANY opponent move sequence.
  auto verify_no_loss = [&](auto&& self, const Board& b, Player ai_role) -> void {
    if (b.is_terminal()) {
      assert(b.winner() != opponent(ai_role));
      return;
    }
    if (b.current_player() == ai_role) {
      uint16_t safe = solver.safe_action_mask(b);
      assert(safe != 0);
      for (int a = 0; a < kBoardCells; ++a) {
        if ((safe >> a) & 1u) {
          self(self, b.play(a), ai_role);
        }
      }
    } else {
      uint16_t empty_m = b.empty_mask();
      for (int a = 0; a < kBoardCells; ++a) {
        if ((empty_m >> a) & 1u) {
          self(self, b.play(a), ai_role);
        }
      }
    }
  };

  verify_no_loss(verify_no_loss, empty, Player::X);
  verify_no_loss(verify_no_loss, empty, Player::O);
  std::cout << "[PASS] test_minimax_zero_loss_invariant (5478 states exhaustively verified)\n";
}

static void test_rl_agent_and_top5(const MinimaxSolver& solver) {
  HumanOpponentPool opponents(solver);
  SafeTrapQLearningAgent agent(solver, opponents);
  TrainConfig cfg;
  cfg.episodes_per_role = 150000;
  cfg.seed = 42ULL;
  agent.train(cfg);

  auto x_naive = agent.exact_evaluate(Player::X, false);
  auto x_rl = agent.exact_evaluate(Player::X, true);
  auto o_naive = agent.exact_evaluate(Player::O, false);
  auto o_rl = agent.exact_evaluate(Player::O, true);

  // Strict 0.0% loss rate invariant
  assert(x_rl.loss_rate == 0.0);
  assert(o_rl.loss_rate == 0.0);

  // RL must strictly outperform naive Minimax in win rate against human pool
  assert(x_rl.win_rate > x_naive.win_rate + 0.05);
  assert(o_rl.win_rate > o_naive.win_rate + 0.02);

  // Verify Top-5 winning lines for X (<= 5 X moves) and O (<= 4 O moves)
  TopLinesAnalyzer analyzer(solver, opponents, agent);
  auto top_x = analyzer.extract_top_winning_lines(Player::X, 5);
  auto top_o = analyzer.extract_top_winning_lines(Player::O, 5);
  assert(top_x.size() == 5);
  assert(top_o.size() == 5);

  for (const auto& l : top_x) {
    assert(l.ai_steps >= 3 && l.ai_steps <= 5);
    assert(l.probability > 0.0);
    Board b;
    for (int m : l.moves) b = b.play(m);
    assert(b.winner() == Player::X);
  }
  for (const auto& l : top_o) {
    assert(l.ai_steps >= 3 && l.ai_steps <= 4);
    assert(l.probability > 0.0);
    Board b;
    for (int m : l.moves) b = b.play(m);
    assert(b.winner() == Player::O);
  }

  std::cout << "[PASS] test_rl_agent_and_top5 (0% loss, RL > Naive Minimax, Top-5 lines valid)\n";
}

int main() {
  test_d4_symmetries();
  MinimaxSolver solver;
  test_minimax_zero_loss_invariant(solver);
  test_rl_agent_and_top5(solver);
  std::cout << "All tests passed successfully!\n";
  return 0;
}
