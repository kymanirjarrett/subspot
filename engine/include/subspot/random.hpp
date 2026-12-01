#pragma once

#include <cstdint>
#include <random>

namespace subspot {

// SplitMix64: turns (seed, thread index) into well-separated RNG seeds.
std::uint64_t split_mix(std::uint64_t x);

// Uniform double in [0, 1) from the top 53 bits. Unlike std::uniform_real_distribution, the
// result is specified bit for bit, so it is the same on every standard library.
inline double uniform01(std::mt19937_64& rng) {
  return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// Knuth's multiplication method. std::poisson_distribution's algorithm is implementation-defined,
// so the same seed gives different goals on libstdc++ and libc++; this gives identical draws.
// shortcut: cost grows linearly with lambda and exp(-lambda) underflows past ~700, fine for
// football goal rates (well under 10); switch to a rejection sampler if rates ever get large.
int poisson_knuth(double lambda, std::mt19937_64& rng);

}  // namespace subspot
