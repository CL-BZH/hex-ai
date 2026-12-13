#ifndef HEX_THREADS_H
#define HEX_THREADS_H

/*
 * Threads and locks used by the engines.
 *
 * Normally these are std::mutex, std::lock_guard and std::thread. With
 * HEX_SINGLE_THREAD (the WebAssembly build of Web/, whose C++ library has no
 * threads), the locks do nothing and run_parallel() runs the tasks one after
 * the other in the calling thread.
 */

#include <functional>
#include <vector>

#ifdef HEX_SINGLE_THREAD

namespace hex_mt
{
struct mutex
{
  void lock()
  {
  }
  void unlock()
  {
  }
  bool try_lock()
  {
    return true;
  }
};

template <class Mutex>
struct lock_guard
{
  explicit lock_guard(Mutex&)
  {
  }
};
}  // namespace hex_mt

#else

#include <mutex>
#include <thread>

namespace hex_mt
{
using std::lock_guard;
using std::mutex;
}  // namespace hex_mt

#endif

namespace hex_mt
{
// Runs task(0), ..., task(n - 1): task(0) in the calling thread and the
// others in new threads, which are joined before returning (all in the
// calling thread when n == 1 or without threads)
inline void run_parallel(unsigned n, const std::function<void(unsigned)>& task)
{
#ifndef HEX_SINGLE_THREAD
  if (n > 1)
  {
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < n; ++t) pool.emplace_back(task, t);
    task(0);
    for (auto& thread : pool) thread.join();
    return;
  }
#endif
  for (unsigned t = 0; t < n; ++t) task(t);
}
}  // namespace hex_mt

#endif  // HEX_THREADS_H
