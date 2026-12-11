#ifndef HEX_TORCH_NETWORK_H
#define HEX_TORCH_NETWORK_H

/*
 * LibTorch version of the AlphaZero network, to run it on a GPU (optional:
 * only compiled with 'make TORCH=1', which defines HEX_USE_TORCH).
 *
 * The network is exactly the one of hex_neural_network.h (same layers, same
 * parameter layout), so model files are interchangeable: a model trained on
 * the GPU can be played by the plain C++ build and the other way round. The
 * parameters are copied from/to a hexnn::HexNet<float> to load and save.
 *
 * Tensors (B = batch, P = n*n cells, C = channels):
 *   input [B, P, 4] (cell-major planes, as in hex_neural_network.h)
 *   hex convolution: the 7 neighbours of every cell are gathered with an
 *   index tensor ([B, P, 7 * Cin]) and multiplied by the kernel seen as a
 *   [7 * Cin, Cout] matrix. Cells outside the board point to an extra zero
 *   row.
 *
 * Classes:
 *   TorchModel     the network on a device (CPU or CUDA), its optimiser and
 *                  a mutex (one forward or training step at a time)
 *   BatchServer    a thread that gathers the evaluation requests of all the
 *                  search threads and runs them as one forward pass
 *   TorchEvaluator the az::Evaluator that sends its batches to a BatchServer
 */

#include <torch/torch.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>

#include "hex_alphazero.h"
#include "hex_neural_network.h"

namespace hextorch
{

using hexnn::hex_taps;
using hexnn::input_planes;

// "cpu", "cuda" or "cuda:N" (checked by az::check_device) -> torch::Device
inline torch::Device parse_device(const std::string& name)
{
  az::check_device(name);
  torch::Device d(name);
  if (d.is_cuda() && !torch::cuda::is_available())
    throw std::runtime_error(
        "CUDA was requested but LibTorch does not see a GPU (is the CUDA "
        "build of LibTorch linked, see the Makefile?)");
  return d;
}

struct HexTorchNetImpl : torch::nn::Module
{
  explicit HexTorchNetImpl(const hexnn::NetConfig& cfg)
      : cfg(cfg),
        P(cfg.board_size * cfg.board_size),
        C(cfg.channels),
        H(cfg.value_hidden)
  {
    conv0_w = register_parameter("conv0_w", torch::zeros({hex_taps, C, 4}));
    conv0_b = register_parameter("conv0_b", torch::zeros({C}));
    for (int b = 0; b < cfg.blocks; ++b)
    {
      std::string k = std::to_string(b);
      res_w1.push_back(register_parameter("res" + k + "_w1",
                                          torch::zeros({hex_taps, C, C})));
      res_b1.push_back(
          register_parameter("res" + k + "_b1", torch::zeros({C})));
      res_w2.push_back(register_parameter("res" + k + "_w2",
                                          torch::zeros({hex_taps, C, C})));
      res_b2.push_back(
          register_parameter("res" + k + "_b2", torch::zeros({C})));
    }
    pol_w = register_parameter("pol_w", torch::zeros({2, C}));
    pol_b = register_parameter("pol_b", torch::zeros({2}));
    pol_fc_w = register_parameter("pol_fc_w", torch::zeros({P, 2 * P}));
    pol_fc_b = register_parameter("pol_fc_b", torch::zeros({P}));
    val_w = register_parameter("val_w", torch::zeros({1, C}));
    val_b = register_parameter("val_b", torch::zeros({1}));
    val_fc1_w = register_parameter("val_fc1_w", torch::zeros({H, P}));
    val_fc1_b = register_parameter("val_fc1_b", torch::zeros({H}));
    val_fc2_w = register_parameter("val_fc2_w", torch::zeros({H}));
    val_fc2_b = register_parameter("val_fc2_b", torch::zeros({1}));

    // Neighbour index of every (cell, tap); P (the zero row) outside
    hexnn::HexNet<float> ref(cfg);
    std::vector<int64_t> idx(ref.neighbors.size());
    for (size_t i = 0; i < idx.size(); ++i)
      idx[i] = ref.neighbors[i] < 0 ? P : ref.neighbors[i];
    neighbors = register_buffer(
        "neighbors",
        torch::tensor(idx, torch::dtype(torch::kLong)).view({P * hex_taps}));
  }

  // Parameters in the order of hexnn::HexNet::Layout
  std::vector<torch::Tensor> ordered_parameters() const
  {
    std::vector<torch::Tensor> v{conv0_w, conv0_b};
    for (int b = 0; b < cfg.blocks; ++b)
    {
      v.push_back(res_w1[b]);
      v.push_back(res_b1[b]);
      v.push_back(res_w2[b]);
      v.push_back(res_b2[b]);
    }
    for (auto t : {pol_w, pol_b, pol_fc_w, pol_fc_b, val_w, val_b, val_fc1_w,
                   val_fc1_b, val_fc2_w, val_fc2_b})
      v.push_back(t);
    return v;
  }

  // Copy the parameters of 'net' (same configuration) into the module
  void load_from(const hexnn::HexNet<float>& net)
  {
    torch::NoGradGuard no_grad;
    size_t off = 0;
    for (auto& t : ordered_parameters())
    {
      auto src = torch::from_blob(const_cast<float*>(net.params.data() + off),
                                  t.sizes(), torch::kFloat32);
      t.copy_(src);
      off += t.numel();
    }
    if (off != net.num_params())
      throw std::runtime_error("LibTorch network: parameter count mismatch");
  }

  // Copy the module's parameters into 'net' (same configuration)
  void store_to(hexnn::HexNet<float>& net) const
  {
    torch::NoGradGuard no_grad;
    size_t off = 0;
    for (const auto& t : ordered_parameters())
    {
      auto cpu = t.detach().to(torch::kCPU).contiguous();
      std::copy(cpu.data_ptr<float>(), cpu.data_ptr<float>() + cpu.numel(),
                net.params.begin() + off);
      off += t.numel();
    }
  }

  // x [B, P, Cin], w [7, Cout, Cin], b [Cout] -> [B, P, Cout]
  torch::Tensor hex_conv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& b) const
  {
    const int64_t B = x.size(0), cin = x.size(2), cout = w.size(1);
    auto padded = torch::cat({x, torch::zeros({B, 1, cin}, x.options())}, 1);
    auto gathered =
        padded.index_select(1, neighbors).view({B, P, hex_taps * cin});
    auto kernel = w.permute({0, 2, 1}).reshape({hex_taps * cin, cout});
    return torch::matmul(gathered, kernel) + b;
  }

  /*
   * input [B, P, 4] -> (log-probabilities of the moves [B, P], with a very
   * negative value on the occupied cells, and values [B] in [-1, 1] for the
   * player to move)
   */
  std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& input)
  {
    const int64_t B = input.size(0);
    auto x = torch::relu(hex_conv(input, conv0_w, conv0_b));
    for (int b = 0; b < cfg.blocks; ++b)
    {
      auto a = torch::relu(hex_conv(x, res_w1[b], res_b1[b]));
      x = torch::relu(hex_conv(a, res_w2[b], res_b2[b]) + x);
    }

    // Policy head (features in cell-major order, as in the C++ network)
    auto pf = torch::matmul(x, pol_w.t()) + pol_b;
    if (cfg.head_relu) pf = torch::relu(pf);
    pf = pf.view({B, 2 * P});
    auto logits = torch::matmul(pf, pol_fc_w.t()) + pol_fc_b;
    auto legal = input.select(2, 2) > 0;
    logits = logits.masked_fill(legal.logical_not(), -1e9);
    auto log_policy = torch::log_softmax(logits, 1);

    // Value head
    auto vf = torch::matmul(x, val_w.t()) + val_b;
    if (cfg.head_relu) vf = torch::relu(vf);
    vf = vf.view({B, P});
    auto vh = torch::relu(torch::matmul(vf, val_fc1_w.t()) + val_fc1_b);
    auto value = torch::tanh(torch::matmul(vh, val_fc2_w) + val_fc2_b);
    return {log_policy, value};
  }

  hexnn::NetConfig cfg;
  int64_t P, C, H;
  torch::Tensor conv0_w, conv0_b;
  std::vector<torch::Tensor> res_w1, res_b1, res_w2, res_b2;
  torch::Tensor pol_w, pol_b, pol_fc_w, pol_fc_b;
  torch::Tensor val_w, val_b, val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b;
  torch::Tensor neighbors;
};
TORCH_MODULE(HexTorchNet);

/*
 * The network on a device, with an AdamW optimiser for training (the same
 * update as hexnn::Adam: decoupled weight decay, betas 0.9 / 0.999).
 */
class TorchModel
{
public:
  TorchModel(const hexnn::HexNet<float>& net, torch::Device device,
             double lr = 1e-3, double weight_decay = 1e-4)
      : cfg(net.cfg), device(device), module(net.cfg)
  {
    module->load_from(net);
    module->to(device);
    module->eval();
    optimizer = std::make_unique<torch::optim::AdamW>(
        module->parameters(), torch::optim::AdamWOptions(lr)
                                  .betas({0.9, 0.999})
                                  .eps(1e-8)
                                  .weight_decay(weight_decay));
  }

  /*
   * planes: B positions of n*n*4 floats (az::encode). Writes the move
   * probabilities (B x n*n, 0 on occupied cells) and the values (B).
   */
  void forward(const float* planes, int64_t B, float* policy, float* value)
  {
    std::lock_guard<std::mutex> lock(mutex);
    torch::NoGradGuard no_grad;
    auto in = torch::from_blob(const_cast<float*>(planes),
                               {B, module->P, input_planes}, torch::kFloat32)
                  .to(device);
    auto [log_policy, v] = module->forward(in);
    auto p = log_policy.exp().to(torch::kCPU).contiguous();
    auto vc = v.to(torch::kCPU).contiguous();
    std::copy(p.data_ptr<float>(), p.data_ptr<float>() + p.numel(), policy);
    std::copy(vc.data_ptr<float>(), vc.data_ptr<float>() + vc.numel(), value);
  }

  /*
   * One AdamW step on a batch: planes [B * n*n*4], pi [B * n*n], z [B].
   * Returns the summed (policy loss, value loss) over the batch.
   */
  std::pair<double, double> train_step(const std::vector<float>& planes,
                                       const std::vector<float>& pi,
                                       const std::vector<float>& z)
  {
    std::lock_guard<std::mutex> lock(mutex);
    module->train();
    optimizer->zero_grad();
    auto [policy_loss, value_loss] = losses(planes, pi, z);
    (policy_loss.mean() + value_loss.mean()).backward();
    optimizer->step();
    module->eval();
    return {policy_loss.sum().item<double>(), value_loss.sum().item<double>()};
  }

  /*
   * Gradient of the mean loss of a batch with respect to the parameters, in
   * the order of the C++ network's parameter vector (used by the tests to
   * compare with hexnn::HexNet::backward())
   */
  std::vector<float> gradient(const std::vector<float>& planes,
                              const std::vector<float>& pi,
                              const std::vector<float>& z)
  {
    std::lock_guard<std::mutex> lock(mutex);
    module->zero_grad();
    auto [policy_loss, value_loss] = losses(planes, pi, z);
    (policy_loss.mean() + value_loss.mean()).backward();
    std::vector<float> g;
    for (const auto& t : module->ordered_parameters())
    {
      auto cpu = t.grad().to(torch::kCPU).contiguous();
      g.insert(g.end(), cpu.data_ptr<float>(),
               cpu.data_ptr<float>() + cpu.numel());
    }
    module->zero_grad();
    return g;
  }

  /*
   * AdamW state (first and second moments, step count) in the order of the
   * C++ network's parameters, as hexnn::Adam keeps it (the same update), for
   * the training checkpoints
   */
  void get_adam_state(std::vector<double>& m, std::vector<double>& v,
                      int64_t& t)
  {
    std::lock_guard<std::mutex> lock(mutex);
    m.clear();
    v.clear();
    t = 0;
    auto& state = optimizer->state();
    for (const auto& p : module->ordered_parameters())
    {
      auto it = state.find(p.unsafeGetTensorImpl());
      if (it == state.end())  // no step yet
      {
        m.insert(m.end(), p.numel(), 0.0);
        v.insert(v.end(), p.numel(), 0.0);
        continue;
      }
      auto& s = static_cast<torch::optim::AdamWParamState&>(*it->second);
      t = s.step();
      auto a = s.exp_avg().to(torch::kCPU, torch::kDouble).contiguous();
      auto b = s.exp_avg_sq().to(torch::kCPU, torch::kDouble).contiguous();
      m.insert(m.end(), a.data_ptr<double>(), a.data_ptr<double>() + a.numel());
      v.insert(v.end(), b.data_ptr<double>(), b.data_ptr<double>() + b.numel());
    }
  }

  void set_adam_state(const std::vector<double>& m,
                      const std::vector<double>& v, int64_t t)
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto& state = optimizer->state();
    size_t off = 0;
    for (const auto& p : module->ordered_parameters())
    {
      auto opts = torch::TensorOptions().dtype(torch::kDouble);
      auto a =
          torch::from_blob(const_cast<double*>(m.data() + off), p.sizes(), opts)
              .to(p.options());
      auto b =
          torch::from_blob(const_cast<double*>(v.data() + off), p.sizes(), opts)
              .to(p.options());
      auto s = std::make_unique<torch::optim::AdamWParamState>();
      s->step(t);
      s->exp_avg(a);
      s->exp_avg_sq(b);
      state[p.unsafeGetTensorImpl()] = std::move(s);
      off += p.numel();
    }
  }

  // The current parameters as a C++ network (to save it or to play on CPU)
  hexnn::HexNet<float> to_hexnet() const
  {
    hexnn::HexNet<float> net(cfg);
    module->store_to(net);
    return net;
  }

  hexnn::NetConfig cfg;
  torch::Device device;

private:
  HexTorchNet module;
  std::unique_ptr<torch::optim::AdamW> optimizer;
  std::mutex mutex;

  // Per-example losses -sum pi log p and (z - v)^2 (tensors of size B)
  std::pair<torch::Tensor, torch::Tensor> losses(
      const std::vector<float>& planes, const std::vector<float>& pi,
      const std::vector<float>& z)
  {
    const int64_t B = static_cast<int64_t>(z.size());
    auto in = torch::from_blob(const_cast<float*>(planes.data()),
                               {B, module->P, input_planes}, torch::kFloat32)
                  .to(device);
    auto target_pi = torch::from_blob(const_cast<float*>(pi.data()),
                                      {B, module->P}, torch::kFloat32)
                         .to(device);
    auto target_z =
        torch::from_blob(const_cast<float*>(z.data()), {B}, torch::kFloat32)
            .to(device);
    auto [log_policy, v] = module->forward(in);
    return {-(target_pi * log_policy).sum(1), (target_z - v).pow(2)};
  }
};

/*
 * Gathers the evaluation requests of several threads into one batch.
 *
 * A thread calls evaluate(); the server thread waits until every registered
 * client has a request waiting, or 'max_batch' positions are queued, or the
 * first request has waited 'max_wait' (some clients are busy elsewhere),
 * then runs one forward pass for all of them and wakes the callers up.
 */
class BatchServer
{
public:
  BatchServer(
      TorchModel& model, int64_t max_batch = 1024,
      std::chrono::microseconds max_wait = std::chrono::microseconds(2000))
      : model(model),
        positions(model.cfg.board_size * model.cfg.board_size),
        max_batch(max_batch),
        max_wait(max_wait),
        worker([this] { loop(); })
  {
  }

  ~BatchServer()
  {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
    }
    cv.notify_all();
    worker.join();
  }

  BatchServer(const BatchServer&) = delete;
  BatchServer& operator=(const BatchServer&) = delete;

  // A client is a thread that may send requests (see TorchEvaluator)
  void add_client()
  {
    std::lock_guard<std::mutex> lock(mutex);
    ++clients;
  }
  void remove_client()
  {
    {
      std::lock_guard<std::mutex> lock(mutex);
      --clients;
    }
    cv.notify_all();  // the others may all be waiting now
  }

  // Blocks until the 'count' positions have been evaluated
  void evaluate(const float* planes, int64_t count, float* policy, float* value)
  {
    Request req{planes, count, policy, value, {}};
    auto done = req.done.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (queue.empty()) first_arrival = std::chrono::steady_clock::now();
      queue.push_back(&req);
      queued += count;
    }
    cv.notify_all();
    done.get();  // rethrows an error of the forward pass
  }

  // Statistics: forward passes and positions evaluated
  uint64_t batches() const
  {
    return n_batches;
  }
  uint64_t evaluated() const
  {
    return n_positions;
  }

private:
  struct Request
  {
    const float* planes;
    int64_t count;
    float* policy;
    float* value;
    std::promise<void> done;
  };

  TorchModel& model;
  const int64_t positions;  // n*n
  const int64_t max_batch;
  const std::chrono::microseconds max_wait;
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<Request*> queue;
  int64_t queued{0};
  int clients{0};
  bool stop{false};
  std::chrono::steady_clock::time_point first_arrival;
  std::atomic<uint64_t> n_batches{0}, n_positions{0};
  std::vector<float> in, out_policy, out_value;
  std::thread worker;  // last: started once everything else is initialised

  bool ready() const
  {
    return !queue.empty() &&
           (static_cast<int>(queue.size()) >= clients || queued >= max_batch ||
            std::chrono::steady_clock::now() >= first_arrival + max_wait);
  }

  void loop()
  {
    const int64_t plane_size = positions * input_planes;
    while (true)
    {
      std::vector<Request*> batch;
      {
        std::unique_lock<std::mutex> lock(mutex);
        while (!stop && !ready())
        {
          if (queue.empty())
            cv.wait(lock);
          else
            cv.wait_until(lock, first_arrival + max_wait);
        }
        if (stop && queue.empty()) return;
        // Whole requests, up to max_batch positions (at least one request)
        int64_t total = 0;
        while (!queue.empty() &&
               (batch.empty() || total + queue.front()->count <= max_batch))
        {
          total += queue.front()->count;
          batch.push_back(queue.front());
          queue.pop_front();
        }
        queued -= total;
        if (!queue.empty()) first_arrival = std::chrono::steady_clock::now();
      }

      int64_t total = 0;
      for (auto* r : batch) total += r->count;
      try
      {
        in.resize(total * plane_size);
        out_policy.resize(total * positions);
        out_value.resize(total);
        int64_t k = 0;
        for (auto* r : batch)
        {
          std::copy(r->planes, r->planes + r->count * plane_size,
                    in.begin() + k * plane_size);
          k += r->count;
        }
        model.forward(in.data(), total, out_policy.data(), out_value.data());
        k = 0;
        for (auto* r : batch)
        {
          std::copy(out_policy.begin() + k * positions,
                    out_policy.begin() + (k + r->count) * positions, r->policy);
          std::copy(out_value.begin() + k, out_value.begin() + k + r->count,
                    r->value);
          k += r->count;
          r->done.set_value();
        }
        n_batches += 1;
        n_positions += total;
      }
      catch (...)
      {
        for (auto* r : batch) r->done.set_exception(std::current_exception());
      }
    }
  }
};

/*
 * Evaluator for one search thread: encodes the positions and sends them to
 * the BatchServer (registered as a client while it exists).
 */
struct TorchEvaluator : az::Evaluator
{
  explicit TorchEvaluator(BatchServer& server, uint board_size)
      : server(server), n(board_size)
  {
    server.add_client();
  }
  ~TorchEvaluator() override
  {
    server.remove_client();
  }
  TorchEvaluator(const TorchEvaluator&) = delete;
  TorchEvaluator& operator=(const TorchEvaluator&) = delete;

  az::Evaluation evaluate(const HexBoard& board, uint to_move) override
  {
    std::vector<az::Evaluation> results;
    evaluate_batch({{&board, to_move}}, results);
    return std::move(results[0]);
  }

  void evaluate_batch(const std::vector<az::EvalRequest>& requests,
                      std::vector<az::Evaluation>& results) override
  {
    const size_t B = requests.size(), P = n * n;
    planes.resize(B * P * input_planes);
    policy.resize(B * P);
    value.resize(B);
    for (size_t i = 0; i < B; ++i)
      az::encode(*requests[i].board, requests[i].to_move,
                 planes.data() + i * P * input_planes);
    server.evaluate(planes.data(), static_cast<int64_t>(B), policy.data(),
                    value.data());
    results.resize(B);
    for (size_t i = 0; i < B; ++i)
    {
      results[i].policy.assign(policy.begin() + i * P,
                               policy.begin() + (i + 1) * P);
      results[i].value = value[i];
    }
  }

  BatchServer& server;
  uint n;
  std::vector<float> planes, policy, value;
};

}  // namespace hextorch

#endif  // HEX_TORCH_NETWORK_H
