#include "subspot/random.hpp"

#include <cmath>

namespace subspot {

std::uint64_t split_mix(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

int poisson_knuth(double lambda, std::mt19937_64& rng) {
  // Multiply uniforms until the product drops below e^-lambda; the number of factors minus one
  // is Poisson(lambda).
  const double limit = std::exp(-lambda);
  int k = 0;
  double product = uniform01(rng);
  while (product > limit) {
    ++k;
    product *= uniform01(rng);
  }
  return k;
}

}  // namespace subspot
