#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace subspot {

// More threads than this only adds scheduling overhead for a CPU-bound simulation.
inline constexpr std::size_t kMaxThreads = 256;

// Threads to use for `work_items` units of work: at least 1, at most one per unit and kMaxThreads.
inline std::size_t thread_count(std::size_t requested, std::size_t work_items) {
  const std::size_t most = std::max<std::size_t>(1, std::min(work_items, kMaxThreads));
  return std::clamp<std::size_t>(requested, 1, most);
}

// Runs work(t) for t in [0, threads) on separate threads and joins them all. If starting a thread
// throws, the ones already running are joined before the exception propagates, because
// destroying a joinable std::thread calls std::terminate.
template <class Work>
void run_on_threads(std::size_t threads, Work work) {
  std::vector<std::thread> workers;
  workers.reserve(threads);
  try {
    for (std::size_t t = 0; t < threads; ++t) {
      workers.emplace_back(work, t);
    }
  } catch (...) {
    for (auto& worker : workers) worker.join();
    throw;
  }
  for (auto& worker : workers) worker.join();
}

}  // namespace subspot
