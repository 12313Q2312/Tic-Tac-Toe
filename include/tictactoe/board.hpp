#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttt {

constexpr int kBoardCells = 9;
constexpr int kNumStates = 19683;  // 3^9
constexpr int kNumSymmetries = 8;  // Dihedral group D4

enum class Player : uint8_t { Empty = 0, X = 1, O = 2 };

inline Player opponent(Player p) {
  return (p == Player::X) ? Player::O : Player::X;
}

inline char player_char(Player p) {
  switch (p) {
    case Player::X:
      return 'X';
    case Player::O:
      return 'O';
    default:
      return '.';
  }
}

inline int popcount16(uint16_t x) {
  return __builtin_popcount(static_cast<unsigned int>(x));
}

// 8 winning 3-in-a-row bitmasks on a 0..8 grid:
//  0 | 1 | 2
//  ---------
//  3 | 4 | 5
//  ---------
//  6 | 7 | 8
constexpr std::array<uint16_t, 8> kWinMasks = {
    0b000000111u,  // Row 0: 0,1,2
    0b000111000u,  // Row 1: 3,4,5
    0b111000000u,  // Row 2: 6,7,8
    0b001001001u,  // Col 0: 0,3,6
    0b010010010u,  // Col 1: 1,4,7
    0b100100100u,  // Col 2: 2,5,8
    0b100010001u,  // Main diag: 0,4,8
    0b001010100u   // Anti diag: 2,4,6
};

// Precomputed powers of 3 for O(1) ternary state encoding
constexpr std::array<int, 9> kPow3 = {1, 3, 9, 27, 81, 243, 729, 2187, 6561};

// D4 symmetry group: maps original cell index -> transformed cell index
constexpr std::array<std::array<int, 9>, kNumSymmetries> kSymPerm = {{
    {0, 1, 2, 3, 4, 5, 6, 7, 8},  // Identity
    {2, 5, 8, 1, 4, 7, 0, 3, 6},  // Rotate 90 CW
    {8, 7, 6, 5, 4, 3, 2, 1, 0},  // Rotate 180
    {6, 3, 0, 7, 4, 1, 8, 5, 2},  // Rotate 270 CW
    {2, 1, 0, 5, 4, 3, 8, 7, 6},  // Flip horizontal
    {6, 7, 8, 3, 4, 5, 0, 1, 2},  // Flip vertical
    {0, 3, 6, 1, 4, 7, 2, 5, 8},  // Flip main diagonal
    {8, 5, 2, 7, 4, 1, 6, 3, 0}   // Flip anti-diagonal
}};

// Exact inverse permutations: kSymInvPerm[t][kSymPerm[t][i]] == i
constexpr std::array<std::array<int, 9>, kNumSymmetries> kSymInvPerm = {{
    {0, 1, 2, 3, 4, 5, 6, 7, 8},  // Identity
    {6, 3, 0, 7, 4, 1, 8, 5, 2},  // Inv(Rot 90 CW) = Rot 270 CW
    {8, 7, 6, 5, 4, 3, 2, 1, 0},  // Inv(Rot 180) = Rot 180
    {2, 5, 8, 1, 4, 7, 0, 3, 6},  // Inv(Rot 270 CW) = Rot 90 CW
    {2, 1, 0, 5, 4, 3, 8, 7, 6},  // Flip horizontal
    {6, 7, 8, 3, 4, 5, 0, 1, 2},  // Flip vertical
    {0, 3, 6, 1, 4, 7, 2, 5, 8},  // Flip main diagonal
    {8, 5, 2, 7, 4, 1, 6, 3, 0}   // Flip anti-diagonal
}};

struct CanonicalState {
  int code = 0;
  int sym_id = 0;
};

struct Board {
  uint16_t x_mask = 0;
  uint16_t o_mask = 0;

  bool operator==(const Board& other) const {
    return x_mask == other.x_mask && o_mask == other.o_mask;
  }

  uint16_t occupied() const { return static_cast<uint16_t>(x_mask | o_mask); }

  uint16_t empty_mask() const {
    return static_cast<uint16_t>((~occupied()) & 0x1FFu);
  }

  bool is_empty(int cell) const {
    return ((occupied() >> cell) & 1u) == 0u;
  }

  Player at(int cell) const {
    if ((x_mask >> cell) & 1u) return Player::X;
    if ((o_mask >> cell) & 1u) return Player::O;
    return Player::Empty;
  }

  int ply_count() const { return popcount16(occupied()); }

  Player current_player() const {
    return (popcount16(x_mask) == popcount16(o_mask)) ? Player::X : Player::O;
  }

  static bool mask_wins(uint16_t mask) {
    for (uint16_t wm : kWinMasks) {
      if ((mask & wm) == wm) return true;
    }
    return false;
  }

  Player winner() const {
    if (mask_wins(x_mask)) return Player::X;
    if (mask_wins(o_mask)) return Player::O;
    return Player::Empty;
  }

  bool is_full() const { return occupied() == 0x1FFu; }

  bool is_terminal() const { return winner() != Player::Empty || is_full(); }

  Board play(int cell) const {
    if (cell < 0 || cell >= kBoardCells || !is_empty(cell)) {
      throw std::invalid_argument("Illegal move on cell " + std::to_string(cell));
    }
    Board next = *this;
    uint16_t bit = static_cast<uint16_t>(1u << cell);
    if (current_player() == Player::X) {
      next.x_mask |= bit;
    } else {
      next.o_mask |= bit;
    }
    return next;
  }

  int encode() const {
    int code = 0;
    for (int i = 0; i < kBoardCells; ++i) {
      if ((x_mask >> i) & 1u) {
        code += kPow3[i];
      } else if ((o_mask >> i) & 1u) {
        code += 2 * kPow3[i];
      }
    }
    return code;
  }

  static Board decode(int code) {
    Board b;
    for (int i = 0; i < kBoardCells; ++i) {
      int digit = code % 3;
      code /= 3;
      if (digit == 1) {
        b.x_mask |= static_cast<uint16_t>(1u << i);
      } else if (digit == 2) {
        b.o_mask |= static_cast<uint16_t>(1u << i);
      }
    }
    return b;
  }

  Board transform(int sym_id) const {
    Board out;
    const auto& perm = kSymPerm[sym_id];
    for (int i = 0; i < kBoardCells; ++i) {
      int dst = perm[i];
      if ((x_mask >> i) & 1u) out.x_mask |= static_cast<uint16_t>(1u << dst);
      if ((o_mask >> i) & 1u) out.o_mask |= static_cast<uint16_t>(1u << dst);
    }
    return out;
  }

  CanonicalState canonicalize() const {
    CanonicalState best{encode(), 0};
    for (int t = 1; t < kNumSymmetries; ++t) {
      int c = transform(t).encode();
      if (c < best.code) {
        best.code = c;
        best.sym_id = t;
      }
    }
    return best;
  }

  static int map_action_to_canonical(int action, int sym_id) {
    return kSymPerm[sym_id][action];
  }

  static int map_action_from_canonical(int canonical_action, int sym_id) {
    return kSymInvPerm[sym_id][canonical_action];
  }

  static std::string cell_label(int cell) {
    int r = cell / 3 + 1;
    int c = cell % 3 + 1;
    return std::to_string(cell + 1) + "(" + std::to_string(r) + "," + std::to_string(c) + ")";
  }

  static std::string cell_role(int cell) {
    if (cell == 4) return "中心";
    if (cell == 0 || cell == 2 || cell == 6 || cell == 8) return "角位";
    return "边位";
  }

  std::string to_string() const {
    std::ostringstream oss;
    for (int r = 0; r < 3; ++r) {
      oss << " ";
      for (int c = 0; c < 3; ++c) {
        int idx = r * 3 + c;
        Player p = at(idx);
        if (p == Player::Empty) {
          oss << static_cast<char>('1' + idx);
        } else {
          oss << player_char(p);
        }
        if (c < 2) oss << " | ";
      }
      oss << "\n";
      if (r < 2) oss << "---+---+---\n";
    }
    return oss.str();
  }
};

}  // namespace ttt
