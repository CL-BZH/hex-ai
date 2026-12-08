// Exact Hex solver for small boards (negamax with a transposition table).
// Used as an oracle in the tests: 3x3 is instant, 4x4 takes a few seconds,
// 5x5 is out of reach.
#pragma once
#include <cstdint>
#include <unordered_map>

#include "hex_board.h"
struct Solver
{
  int n;
  std::unordered_map<uint64_t, bool>
      memo;  // key: position, value: player to move wins
  explicit Solver(int n) : n(n)
  {
  }
  // cells: 0 empty, 1 blue, 2 red (2 bits per cell)
  static bool connected(const std::vector<int>& b, int n, int who)
  {  // who 1: W-E, 2: N-S
    std::vector<int> st, seen(n * n, 0);
    for (int i = 0; i < n; ++i)
    {
      int cell = who == 1 ? i * n : i;
      if (b[cell] == who)
      {
        st.push_back(cell);
        seen[cell] = 1;
      }
    }
    const int d[6][2]{{0, -1}, {0, 1}, {-1, 0}, {-1, 1}, {1, -1}, {1, 0}};
    while (!st.empty())
    {
      int x = st.back();
      st.pop_back();
      int r = x / n, c = x % n;
      if ((who == 1 && c == n - 1) || (who == 2 && r == n - 1)) return true;
      for (auto& o : d)
      {
        int rr = r + o[0], cc = c + o[1];
        if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
        int y = rr * n + cc;
        if (!seen[y] && b[y] == who)
        {
          seen[y] = 1;
          st.push_back(y);
        }
      }
    }
    return false;
  }
  uint64_t key(const std::vector<int>& b)
  {
    uint64_t k = 0;
    for (int v : b) k = k * 3 + v;
    return k;
  }
  bool wins(std::vector<int>& b, int who)
  {  // who to move (1 blue, 2 red)
    uint64_t k = key(b);
    auto it = memo.find(k);
    if (it != memo.end()) return it->second;
    bool res = false;
    for (int i = 0; i < n * n && !res; ++i)
      if (b[i] == 0)
      {
        b[i] = who;
        if (connected(b, n, who) || !wins(b, 3 - who)) res = true;
        b[i] = 0;
      }
    memo[k] = res;
    return res;
  }
  // winning moves for 'who' in position b
  std::vector<int> winning_moves(std::vector<int> b, int who)
  {
    std::vector<int> w;
    for (int i = 0; i < n * n; ++i)
      if (b[i] == 0)
      {
        b[i] = who;
        if (connected(b, n, who) || !wins(b, 3 - who)) w.push_back(i);
        b[i] = 0;
      }
    return w;
  }
};
