#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "tictactoe/analyzer.hpp"
#include "tictactoe/board.hpp"
#include "tictactoe/minimax.hpp"
#include "tictactoe/opponents.hpp"
#include "tictactoe/rl_agent.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --episodes N   Training episodes per role (default: 250000)\n"
            << "  --seed S       RNG seed for reproducibility (default: 20261206)\n"
            << "  --play         Start interactive human vs AI match after analysis\n"
            << "  --help         Show this help message\n";
}

void print_top_lines(const std::string& title,
                     const std::vector<ttt::WinningLine>& lines) {
  std::cout << "\n============================================================\n";
  std::cout << title << "\n";
  std::cout << "============================================================\n";
  std::cout << std::fixed << std::setprecision(2);
  for (size_t i = 0; i < lines.size(); ++i) {
    const auto& l = lines[i];
    std::cout << "Top " << (i + 1)
              << " | 独立陷阱触发概率: " << (l.probability * 100.0) << "%"
              << " | 我方步数: " << l.ai_steps << " 步"
              << " | 合并分支数: " << l.variant_count << "\n";
    std::cout << "  代表走法: " << ttt::TopLinesAnalyzer::format_move_sequence(l.moves)
              << "\n";
    std::cout << "  陷阱机制: " << l.trap_summary << "\n";
    if (!l.finish_note.empty()) {
      std::cout << "  终结方式: " << l.finish_note << "\n";
    }
  }
}

void print_opening_q_table(const ttt::SafeTrapQLearningAgent& agent) {
  ttt::Board empty;
  auto ranked = agent.ranked_safe_actions(empty);
  std::cout << "\n[先手开局各安全落子点的 RL 诱惑度 (Q 值 / 预期折扣胜率)]\n";
  std::cout << std::fixed << std::setprecision(4);
  for (const auto& [cell, q] : ranked) {
    std::cout << "  格 " << ttt::Board::cell_label(cell)
              << " (" << ttt::Board::cell_role(cell) << "): Q = " << q << "\n";
  }
}

void run_interactive_game(const ttt::MinimaxSolver& solver,
                          const ttt::SafeTrapQLearningAgent& agent) {
  std::cout << "\n--- 人机实战模式 (输入 1-9 落子，输入 0 退出) ---\n";
  std::cout << "你想执先手(X)还是后手(O)? 输入 x 或 o: ";
  char choice = 'x';
  if (!(std::cin >> choice)) return;
  ttt::Player human_role =
      (choice == 'o' || choice == 'O') ? ttt::Player::O : ttt::Player::X;
  ttt::Player ai_role = ttt::opponent(human_role);

  ttt::Board b;
  while (!b.is_terminal()) {
    std::cout << "\n当前棋盘:\n" << b.to_string();
    if (b.current_player() == human_role) {
      int pos = 0;
      std::cout << "你的回合 (" << ttt::player_char(human_role)
                << ")，请输入 1-9: ";
      if (!(std::cin >> pos) || pos == 0) return;
      int cell = pos - 1;
      if (cell < 0 || cell >= 9 || !b.is_empty(cell)) {
        std::cout << "非法落子，请重新输入。\n";
        continue;
      }
      b = b.play(cell);
    } else {
      int ai_cell = agent.best_safe_action(b);
      double q = agent.q_value(b, ai_cell);
      int outcome = solver.move_outcome(b, ai_cell);
      std::cout << "AI 落子 (" << ttt::player_char(ai_role) << "): 格 "
                << ttt::Board::cell_label(ai_cell)
                << " [保底结果=" << (outcome > 0 ? "必胜" : "必不败")
                << ", 诱惑Q值=" << std::fixed << std::setprecision(3) << q
                << "]\n";
      b = b.play(ai_cell);
    }
  }

  std::cout << "\n终局棋盘:\n" << b.to_string();
  ttt::Player w = b.winner();
  if (w == ttt::Player::Empty) {
    std::cout << "结果: 平局！\n";
  } else if (w == ai_role) {
    std::cout << "结果: AI 获胜！\n";
  } else {
    std::cout << "结果: 你赢了！(理论上不可能发生)\n";
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  ttt::TrainConfig cfg;
  bool interactive = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--play") {
      interactive = true;
    } else if (arg == "--episodes" && i + 1 < argc) {
      cfg.episodes_per_role = std::atoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      cfg.seed = std::strtoull(argv[++i], nullptr, 10);
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  ttt::MinimaxSolver solver;
  auto t1 = std::chrono::steady_clock::now();

  ttt::HumanOpponentPool opponents(solver);
  ttt::SafeTrapQLearningAgent agent(solver, opponents);
  agent.train(cfg);
  auto t2 = std::chrono::steady_clock::now();

  double solve_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  double train_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count();

  std::cout << "============================================================\n";
  std::cout << " Tic-Tac-Toe Safe-Shield + Trap-Seeking RL Engine (C++17)\n";
  std::cout << "============================================================\n";
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "合法可达状态数: " << solver.reachable_states_count()
            << " (Negamax 精确求解耗时: " << solve_ms << " ms)\n";
  std::cout << "Q-Learning 训练轮数: 先手 " << cfg.episodes_per_role
            << " + 后手 " << cfg.episodes_per_role
            << " 局 (耗时: " << train_ms << " ms, seed=" << cfg.seed << ")\n";

  auto x_naive = agent.exact_evaluate(ttt::Player::X, false);
  auto x_rl = agent.exact_evaluate(ttt::Player::X, true);
  double x_opt = agent.exact_safe_optimal_win_rate(ttt::Player::X);

  auto o_naive = agent.exact_evaluate(ttt::Player::O, false);
  auto o_rl = agent.exact_evaluate(ttt::Player::O, true);
  double o_opt = agent.exact_safe_optimal_win_rate(ttt::Player::O);

  std::cout << "\n[精确解析评估: 面对有限理性人类对手池]\n";
  std::cout << "先手 (X):\n";
  std::cout << "  普通不输 Minimax : 胜率 " << (x_naive.win_rate * 100.0)
            << "% | 平率 " << (x_naive.draw_rate * 100.0)
            << "% | 败率 " << (x_naive.loss_rate * 100.0) << "%\n";
  std::cout << "  安全+RL 诱惑策略 : 胜率 " << (x_rl.win_rate * 100.0)
            << "% | 平率 " << (x_rl.draw_rate * 100.0)
            << "% | 败率 " << (x_rl.loss_rate * 100.0) << "%\n";
  std::cout << "  理论安全胜率上限 : " << (x_opt * 100.0) << "%\n";

  std::cout << "后手 (O):\n";
  std::cout << "  普通不输 Minimax : 胜率 " << (o_naive.win_rate * 100.0)
            << "% | 平率 " << (o_naive.draw_rate * 100.0)
            << "% | 败率 " << (o_naive.loss_rate * 100.0) << "%\n";
  std::cout << "  安全+RL 诱惑策略 : 胜率 " << (o_rl.win_rate * 100.0)
            << "% | 平率 " << (o_rl.draw_rate * 100.0)
            << "% | 败率 " << (o_rl.loss_rate * 100.0) << "%\n";
  std::cout << "  理论安全胜率上限 : " << (o_opt * 100.0) << "%\n";

  print_opening_q_table(agent);

  ttt::TopLinesAnalyzer analyzer(solver, opponents, agent);
  auto top_x = analyzer.extract_top_winning_lines(ttt::Player::X, 5);
  auto top_o = analyzer.extract_top_winning_lines(ttt::Player::O, 5);

  print_top_lines("先手 (X) 赢面最大的 Top 5 独立致胜走法 (最多 5 步，已合并D4对称与双杀终局)", top_x);
  print_top_lines("后手 (O) 赢面最大的 Top 5 独立致胜走法 (最多 4 步，已合并D4对称与双杀终局)", top_o);

  if (interactive) {
    run_interactive_game(solver, agent);
  }
  return 0;
}
