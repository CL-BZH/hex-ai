#ifndef HEX_NEURAL_NETWORK_H
#define HEX_NEURAL_NETWORK_H

/*
 * Policy/value network for AlphaZero on a Hex board (standard C++ only).
 *
 * Input: the board seen by the player to move, as 4 planes per cell
 *   0: stone of the player to move    1: stone of the opponent
 *   2: empty cell                     3: constant 1 (lets the network see the
 *                                        borders, since outside cells are 0)
 * The board is always oriented so that the player to move connects West-East
 * (see hex_alphazero.h), so a single network plays both colors.
 *
 * Architecture (a small residual network):
 *   trunk : hex-conv(4 -> C) + ReLU, then B residual blocks
 *           [hex-conv(C -> C) + ReLU, hex-conv(C -> C), + skip, ReLU]
 *   policy: 1x1 conv(C -> 2) + ReLU, fully connected (2 n^2 -> n^2),
 *           softmax over the empty cells only
 *   value : 1x1 conv(C -> 1) + ReLU, fully connected (n^2 -> H) + ReLU,
 *           fully connected (H -> 1), tanh
 *
 * A "hex convolution" is a convolution whose kernel covers a cell and its 6
 * neighbours on the Hex board (7 taps) instead of a 3x3 square: it follows
 * the real adjacency of the game.
 *
 * Loss for one example (s, pi, z):
 *   L = - sum_a pi(a) log p(a|s) + (z - v(s))^2      (+ L2 weight decay)
 * The gradients are computed by hand (backward()) and checked against
 * finite differences in the tests. Parameters are updated with Adam.
 *
 * Memory layout: activations are stored cell-major, act[cell * channels + c],
 * and convolution weights as w[tap][c_out][c_in], so that the innermost loops
 * run over contiguous memory.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace hexnn
{

// Number of input planes per cell
constexpr int input_planes = 4;
// Hex convolution taps: the cell itself and its 6 neighbours, as (row, col)
// offsets. Neighbours of (r, c) on the Hex rhombus: (r, c-1), (r, c+1),
// (r-1, c), (r-1, c+1), (r+1, c-1), (r+1, c).
constexpr int hex_taps = 7;
constexpr int tap_offsets[hex_taps][2]{{0, 0},  {0, -1}, {0, 1}, {-1, 0},
                                       {-1, 1}, {1, -1}, {1, 0}};

struct NetConfig
{
  int board_size{5};
  int channels{32};
  int blocks{2};
  int value_hidden{64};
  // ReLU after the 1x1 convolutions that start the two heads. Only for the
  // models saved before December 2026 (file format HEXAZ001): with 2 (policy)
  // and 1 (value) channels and no normalisation, these ReLUs can all die
  // early in training, which leaves a constant value and a policy that no
  // longer depends on the position. New models (HEXAZ002) have linear
  // projections there.
  bool head_relu{false};
};

template <typename T>
struct HexNet
{
  // Offsets of each parameter tensor in the flat parameter vector
  struct Layout
  {
    size_t conv0_w, conv0_b;
    std::vector<size_t> res_w1, res_b1, res_w2, res_b2;
    size_t pol_w, pol_b, pol_fc_w, pol_fc_b;
    size_t val_w, val_b, val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b;
    size_t total;
  };

  // Intermediate values of one forward pass (needed by backward())
  struct Workspace
  {
    std::vector<T> input;                 // P x 4
    std::vector<T> h0;                    // P x C (after first conv + ReLU)
    std::vector<std::vector<T>> blk_in;   // input of each block
    std::vector<std::vector<T>> blk_a;    // after first conv + ReLU
    std::vector<std::vector<T>> blk_out;  // block output (after ReLU)
    std::vector<T> pol_f;                 // P x 2
    std::vector<T> policy;                // P (probabilities, 0 if illegal)
    std::vector<T> val_f;                 // P
    std::vector<T> val_h;                 // H
    T value{0};
    // Scratch buffers for backward()
    std::vector<T> g_trunk, g_tmp, g_a;
  };

  explicit HexNet(const NetConfig& cfg) : cfg(cfg)
  {
    if (cfg.board_size < 2 || cfg.channels < 1 || cfg.blocks < 0 ||
        cfg.value_hidden < 1)
      throw std::runtime_error("Invalid network configuration");
    P = cfg.board_size * cfg.board_size;
    C = cfg.channels;
    H = cfg.value_hidden;
    build_layout();
    build_neighbors();
    params.assign(layout.total, T(0));
  }

  // He initialisation of the weights (biases start at 0)
  void init(uint32_t seed)
  {
    std::mt19937 gen(seed);
    auto fill = [&](size_t off, size_t n, size_t fan_in)
    {
      std::normal_distribution<double> d(0.0, std::sqrt(2.0 / fan_in));
      for (size_t i = 0; i < n; ++i) params[off + i] = static_cast<T>(d(gen));
    };
    fill(layout.conv0_w, hex_taps * C * input_planes, hex_taps * input_planes);
    for (int b = 0; b < cfg.blocks; ++b)
    {
      fill(layout.res_w1[b], hex_taps * C * C, hex_taps * C);
      // Second conv of a block starts small so blocks start close to identity
      fill(layout.res_w2[b], hex_taps * C * C, hex_taps * C);
      for (size_t i = 0; i < size_t(hex_taps * C * C); ++i)
        params[layout.res_w2[b] + i] *= T(0.1);
    }
    fill(layout.pol_w, 2 * C, C);
    fill(layout.pol_fc_w, P * 2 * P, 2 * P);
    fill(layout.val_w, C, C);
    fill(layout.val_fc1_w, H * P, P);
    fill(layout.val_fc2_w, H, H);
  }

  Workspace make_workspace() const
  {
    Workspace ws;
    ws.input.assign(P * input_planes, T(0));
    ws.h0.assign(P * C, T(0));
    ws.blk_in.assign(cfg.blocks, std::vector<T>(P * C));
    ws.blk_a.assign(cfg.blocks, std::vector<T>(P * C));
    ws.blk_out.assign(cfg.blocks, std::vector<T>(P * C));
    ws.pol_f.assign(P * 2, T(0));
    ws.policy.assign(P, T(0));
    ws.val_f.assign(P, T(0));
    ws.val_h.assign(H, T(0));
    ws.g_trunk.assign(P * C, T(0));
    ws.g_tmp.assign(P * C, T(0));
    ws.g_a.assign(P * C, T(0));
    return ws;
  }

  /*
   * Forward pass. 'ws.input' must hold the P x 4 input planes. Fills
   * ws.policy (probabilities over the empty cells, 0 elsewhere) and ws.value
   * (in [-1, 1], from the point of view of the player to move).
   */
  void forward(Workspace& ws) const
  {
    const T* p = params.data();
    hex_conv(ws.input.data(), input_planes, p + layout.conv0_w,
             p + layout.conv0_b, C, ws.h0.data());
    relu(ws.h0);

    const std::vector<T>* x = &ws.h0;
    for (int b = 0; b < cfg.blocks; ++b)
    {
      ws.blk_in[b] = *x;
      hex_conv(x->data(), C, p + layout.res_w1[b], p + layout.res_b1[b], C,
               ws.blk_a[b].data());
      relu(ws.blk_a[b]);
      hex_conv(ws.blk_a[b].data(), C, p + layout.res_w2[b],
               p + layout.res_b2[b], C, ws.blk_out[b].data());
      for (int i = 0; i < P * C; ++i) ws.blk_out[b][i] += (*x)[i];
      relu(ws.blk_out[b]);
      x = &ws.blk_out[b];
    }
    const std::vector<T>& trunk = *x;

    // Policy head
    conv1x1(trunk.data(), p + layout.pol_w, p + layout.pol_b, 2,
            ws.pol_f.data());
    if (cfg.head_relu) relu(ws.pol_f);
    const T* fw = p + layout.pol_fc_w;
    const T* fb = p + layout.pol_fc_b;
    T max_logit = std::numeric_limits<T>::lowest();
    for (int i = 0; i < P; ++i)
    {
      if (!is_legal(ws, i)) continue;
      T s = fb[i];
      const T* row = fw + size_t(i) * 2 * P;
      for (int j = 0; j < 2 * P; ++j) s += row[j] * ws.pol_f[j];
      ws.policy[i] = s;
      max_logit = std::max(max_logit, s);
    }
    T sum = 0;
    for (int i = 0; i < P; ++i)
    {
      if (!is_legal(ws, i))
      {
        ws.policy[i] = 0;
        continue;
      }
      ws.policy[i] = std::exp(ws.policy[i] - max_logit);
      sum += ws.policy[i];
    }
    if (sum > 0)
      for (auto& v : ws.policy) v /= sum;

    // Value head
    conv1x1(trunk.data(), p + layout.val_w, p + layout.val_b, 1,
            ws.val_f.data());
    if (cfg.head_relu) relu(ws.val_f);
    const T* w1 = p + layout.val_fc1_w;
    const T* b1 = p + layout.val_fc1_b;
    for (int k = 0; k < H; ++k)
    {
      T s = b1[k];
      for (int j = 0; j < P; ++j) s += w1[size_t(k) * P + j] * ws.val_f[j];
      ws.val_h[k] = s > 0 ? s : 0;
    }
    T s = p[layout.val_fc2_b];
    for (int k = 0; k < H; ++k) s += p[layout.val_fc2_w + k] * ws.val_h[k];
    ws.value = std::tanh(s);
  }

  /*
   * Backward pass for one example after forward(ws): adds to 'grad' the
   * gradient of  -sum pi log p + (z - v)^2  with respect to all parameters.
   * Returns the two loss terms.
   */
  std::pair<T, T> backward(Workspace& ws, const T* target_pi, T target_z,
                           std::vector<T>& grad) const
  {
    const T* p = params.data();
    T* g = grad.data();

    // Losses
    T policy_loss = 0;
    for (int i = 0; i < P; ++i)
      if (target_pi[i] > 0)
        policy_loss -=
            target_pi[i] * std::log(std::max(ws.policy[i], T(1e-12)));
    T value_loss = (target_z - ws.value) * (target_z - ws.value);

    std::fill(ws.g_trunk.begin(), ws.g_trunk.end(), T(0));

    // ---- Value head
    // d/ds of (z - tanh(s))^2 = -2 (z - v) (1 - v^2)
    T g_s = -2 * (target_z - ws.value) * (1 - ws.value * ws.value);
    g[layout.val_fc2_b] += g_s;
    std::vector<T> g_vh(H);
    for (int k = 0; k < H; ++k)
    {
      g[layout.val_fc2_w + k] += g_s * ws.val_h[k];
      g_vh[k] = ws.val_h[k] > 0 ? g_s * p[layout.val_fc2_w + k] : T(0);
    }
    std::vector<T> g_vf(P, T(0));
    for (int k = 0; k < H; ++k)
    {
      if (g_vh[k] == 0) continue;
      g[layout.val_fc1_b + k] += g_vh[k];
      T* gw = g + layout.val_fc1_w + size_t(k) * P;
      const T* w = p + layout.val_fc1_w + size_t(k) * P;
      for (int j = 0; j < P; ++j)
      {
        gw[j] += g_vh[k] * ws.val_f[j];
        g_vf[j] += g_vh[k] * w[j];
      }
    }
    if (cfg.head_relu)
      for (int j = 0; j < P; ++j)
        if (ws.val_f[j] <= 0) g_vf[j] = 0;
    const std::vector<T>& trunk =
        cfg.blocks > 0 ? ws.blk_out[cfg.blocks - 1] : ws.h0;
    conv1x1_backward(trunk.data(), p + layout.val_w, 1, g_vf.data(),
                     g + layout.val_w, g + layout.val_b, ws.g_trunk.data());

    // ---- Policy head: d/dlogit_i of cross-entropy = p_i - pi_i (legal i)
    std::vector<T> g_pf(2 * P, T(0));
    for (int i = 0; i < P; ++i)
    {
      if (!is_legal(ws, i)) continue;
      T gl = ws.policy[i] - target_pi[i];
      if (gl == 0) continue;
      g[layout.pol_fc_b + i] += gl;
      T* gw = g + layout.pol_fc_w + size_t(i) * 2 * P;
      const T* w = p + layout.pol_fc_w + size_t(i) * 2 * P;
      for (int j = 0; j < 2 * P; ++j)
      {
        gw[j] += gl * ws.pol_f[j];
        g_pf[j] += gl * w[j];
      }
    }
    if (cfg.head_relu)
      for (int j = 0; j < 2 * P; ++j)
        if (ws.pol_f[j] <= 0) g_pf[j] = 0;
    conv1x1_backward(trunk.data(), p + layout.pol_w, 2, g_pf.data(),
                     g + layout.pol_w, g + layout.pol_b, ws.g_trunk.data());

    // ---- Residual blocks, last to first. g_trunk holds dL/d(block output)
    for (int b = cfg.blocks - 1; b >= 0; --b)
    {
      // Through the final ReLU
      for (int i = 0; i < P * C; ++i)
        if (ws.blk_out[b][i] <= 0) ws.g_trunk[i] = 0;
      // g_trunk is now dL/d(conv2 + skip): it flows to the skip unchanged
      // and through conv2 into blk_a
      std::fill(ws.g_a.begin(), ws.g_a.end(), T(0));
      hex_conv_backward(ws.blk_a[b].data(), C, p + layout.res_w2[b], C,
                        ws.g_trunk.data(), g + layout.res_w2[b],
                        g + layout.res_b2[b], ws.g_a.data());
      for (int i = 0; i < P * C; ++i)
        if (ws.blk_a[b][i] <= 0) ws.g_a[i] = 0;
      // Skip connection: start from g_trunk, add the path through conv1
      ws.g_tmp = ws.g_trunk;
      hex_conv_backward(ws.blk_in[b].data(), C, p + layout.res_w1[b], C,
                        ws.g_a.data(), g + layout.res_w1[b],
                        g + layout.res_b1[b], ws.g_tmp.data());
      std::swap(ws.g_trunk, ws.g_tmp);
    }

    // ---- First convolution
    for (int i = 0; i < P * C; ++i)
      if (ws.h0[i] <= 0) ws.g_trunk[i] = 0;
    hex_conv_backward(ws.input.data(), input_planes, p + layout.conv0_w, C,
                      ws.g_trunk.data(), g + layout.conv0_w, g + layout.conv0_b,
                      nullptr);

    return {policy_loss, value_loss};
  }

  size_t num_params() const
  {
    return layout.total;
  }

  // ---- Saving / loading (always stored as 32-bit floats)
#ifndef HEX_NO_FILES  // file streams (not in the WebAssembly build)
  void save(const std::string& filename) const
  {
    std::ofstream f(filename, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + filename);
    write(f);
    if (!f) throw std::runtime_error("Error while writing " + filename);
  }
#endif

  // The model file's content, also embedded in the training checkpoints
  void write(std::ostream& f) const
  {
    f.write(cfg.head_relu ? magic_v1 : magic, sizeof(magic));
    int32_t dims[4]{cfg.board_size, cfg.channels, cfg.blocks, cfg.value_hidden};
    f.write(reinterpret_cast<const char*>(dims), sizeof(dims));
    std::vector<float> data(params.begin(), params.end());
    f.write(reinterpret_cast<const char*>(data.data()),
            data.size() * sizeof(float));
  }

#ifndef HEX_NO_FILES  // file streams (not in the WebAssembly build)
  static NetConfig read_config(const std::string& filename)
  {
    std::ifstream f(filename, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + filename);
    return read_config(f, filename);
  }
#endif

  static NetConfig read_config(std::istream& f, const std::string& filename)
  {
    char m[sizeof(magic)];
    f.read(m, sizeof(m));
    bool v1 = f && std::memcmp(m, magic_v1, sizeof(magic)) == 0;
    if (!f || (!v1 && std::memcmp(m, magic, sizeof(magic)) != 0))
      throw std::runtime_error(filename + " is not a Hex AlphaZero model");
    int32_t dims[4];
    f.read(reinterpret_cast<char*>(dims), sizeof(dims));
    if (!f) throw std::runtime_error("Truncated model file " + filename);
    return NetConfig{dims[0], dims[1], dims[2], dims[3], v1};
  }

#ifndef HEX_NO_FILES  // file streams (not in the WebAssembly build)
  static HexNet load(const std::string& filename)
  {
    std::ifstream f(filename, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + filename);
    return read(f, filename);
  }
#endif

  // Reads what write() wrote ('filename' only for the error messages)
  static HexNet read(std::istream& f, const std::string& filename)
  {
    HexNet net(read_config(f, filename));
    std::vector<float> data(net.params.size());
    f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
    if (!f) throw std::runtime_error("Truncated model file " + filename);
    std::copy(data.begin(), data.end(), net.params.begin());
    return net;
  }

  NetConfig cfg;
  int P, C, H;
  Layout layout;
  std::vector<T> params;
  // neighbors[cell * hex_taps + t] = neighbouring cell for tap t, or -1
  std::vector<int> neighbors;

private:
  // File formats: same layout, HEXAZ001 for the models with head_relu
  static constexpr char magic[8]{'H', 'E', 'X', 'A', 'Z', '0', '0', '2'};
  static constexpr char magic_v1[8]{'H', 'E', 'X', 'A', 'Z', '0', '0', '1'};

  bool is_legal(const Workspace& ws, int cell) const
  {
    return ws.input[size_t(cell) * input_planes + 2] > 0;  // empty plane
  }

  void build_layout()
  {
    size_t off = 0;
    auto take = [&](size_t n)
    {
      size_t o = off;
      off += n;
      return o;
    };
    layout.conv0_w = take(hex_taps * C * input_planes);
    layout.conv0_b = take(C);
    for (int b = 0; b < cfg.blocks; ++b)
    {
      layout.res_w1.push_back(take(hex_taps * C * C));
      layout.res_b1.push_back(take(C));
      layout.res_w2.push_back(take(hex_taps * C * C));
      layout.res_b2.push_back(take(C));
    }
    layout.pol_w = take(2 * C);
    layout.pol_b = take(2);
    layout.pol_fc_w = take(size_t(P) * 2 * P);
    layout.pol_fc_b = take(P);
    layout.val_w = take(C);
    layout.val_b = take(1);
    layout.val_fc1_w = take(size_t(H) * P);
    layout.val_fc1_b = take(H);
    layout.val_fc2_w = take(H);
    layout.val_fc2_b = take(1);
    layout.total = off;
  }

  void build_neighbors()
  {
    int n = cfg.board_size;
    neighbors.assign(P * hex_taps, -1);
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < n; ++c)
        for (int t = 0; t < hex_taps; ++t)
        {
          int rr = r + tap_offsets[t][0], cc = c + tap_offsets[t][1];
          if (rr >= 0 && rr < n && cc >= 0 && cc < n)
            neighbors[(r * n + c) * hex_taps + t] = rr * n + cc;
        }
  }

  static void relu(std::vector<T>& v)
  {
    for (auto& x : v)
      if (x < 0) x = 0;
  }

  // out[cell][co] = b[co] + sum_t sum_ci w[t][co][ci] * in[nb(cell,t)][ci]
  void hex_conv(const T* in, int cin, const T* w, const T* b, int cout,
                T* out) const
  {
    for (int cell = 0; cell < P; ++cell)
    {
      T* o = out + size_t(cell) * cout;
      for (int co = 0; co < cout; ++co) o[co] = b[co];
      for (int t = 0; t < hex_taps; ++t)
      {
        int nb = neighbors[cell * hex_taps + t];
        if (nb < 0) continue;
        const T* x = in + size_t(nb) * cin;
        const T* wt = w + size_t(t) * cout * cin;
        for (int co = 0; co < cout; ++co)
        {
          const T* wr = wt + size_t(co) * cin;
          T s = 0;
          for (int ci = 0; ci < cin; ++ci) s += wr[ci] * x[ci];
          o[co] += s;
        }
      }
    }
  }

  // Adds dL/dw, dL/db and (if g_in != nullptr) dL/din, given dL/dout
  void hex_conv_backward(const T* in, int cin, const T* w, int cout,
                         const T* g_out, T* g_w, T* g_b, T* g_in) const
  {
    for (int cell = 0; cell < P; ++cell)
    {
      const T* go = g_out + size_t(cell) * cout;
      for (int co = 0; co < cout; ++co) g_b[co] += go[co];
      for (int t = 0; t < hex_taps; ++t)
      {
        int nb = neighbors[cell * hex_taps + t];
        if (nb < 0) continue;
        const T* x = in + size_t(nb) * cin;
        const T* wt = w + size_t(t) * cout * cin;
        T* gwt = g_w + size_t(t) * cout * cin;
        T* gx = g_in ? g_in + size_t(nb) * cin : nullptr;
        for (int co = 0; co < cout; ++co)
        {
          T gco = go[co];
          if (gco == 0) continue;
          T* gw = gwt + size_t(co) * cin;
          for (int ci = 0; ci < cin; ++ci) gw[ci] += gco * x[ci];
          if (gx)
          {
            const T* wr = wt + size_t(co) * cin;
            for (int ci = 0; ci < cin; ++ci) gx[ci] += gco * wr[ci];
          }
        }
      }
    }
  }

  // out[cell][co] = b[co] + sum_ci w[co][ci] * in[cell][ci]
  void conv1x1(const T* in, const T* w, const T* b, int cout, T* out) const
  {
    for (int cell = 0; cell < P; ++cell)
    {
      const T* x = in + size_t(cell) * C;
      for (int co = 0; co < cout; ++co)
      {
        T s = b[co];
        const T* wr = w + size_t(co) * C;
        for (int ci = 0; ci < C; ++ci) s += wr[ci] * x[ci];
        out[cell * cout + co] = s;
      }
    }
  }

  void conv1x1_backward(const T* in, const T* w, int cout, const T* g_out,
                        T* g_w, T* g_b, T* g_in) const
  {
    for (int cell = 0; cell < P; ++cell)
    {
      const T* x = in + size_t(cell) * C;
      T* gx = g_in + size_t(cell) * C;
      for (int co = 0; co < cout; ++co)
      {
        T go = g_out[cell * cout + co];
        if (go == 0) continue;
        g_b[co] += go;
        T* gw = g_w + size_t(co) * C;
        const T* wr = w + size_t(co) * C;
        for (int ci = 0; ci < C; ++ci)
        {
          gw[ci] += go * x[ci];
          gx[ci] += go * wr[ci];
        }
      }
    }
  }
};

/*
 * Adam optimiser with decoupled weight decay (AdamW).
 */
template <typename T>
struct Adam
{
  explicit Adam(size_t n, double lr = 1e-3, double weight_decay = 1e-4)
      : lr(lr), weight_decay(weight_decay), m(n, 0.0), v(n, 0.0)
  {
  }

  // 'grad' is the gradient averaged over the batch
  void step(std::vector<T>& params, const std::vector<T>& grad)
  {
    ++t;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double c1 = 1.0 - std::pow(b1, t), c2 = 1.0 - std::pow(b2, t);
    for (size_t i = 0; i < params.size(); ++i)
    {
      double g = grad[i];
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      double update = (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
      params[i] -= static_cast<T>(lr * (update + weight_decay * params[i]));
    }
  }

  double lr, weight_decay;
  std::vector<double> m, v;
  long t{0};
};

}  // namespace hexnn

#endif  // HEX_NEURAL_NETWORK_H
