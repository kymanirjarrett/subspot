#include <gtest/gtest.h>

#include <array>
#include <random>

#include "subspot/random.hpp"

using subspot::poisson_knuth;

// CI builds this with g++ (libstdc++) and clang++, so a hard-coded sequence that passes on both
// proves a seed gives the same goals everywhere. std::poisson_distribution could not pass this.
TEST(PoissonKnuth, FixedSeedGivesKnownSequence) {
  constexpr std::array<int, 20> kExpected = {2, 1, 0, 2, 2, 2, 0, 3, 2, 1,
                                             2, 1, 2, 0, 2, 0, 1, 2, 0, 0};
  std::mt19937_64 rng(2024);
  for (const int expected : kExpected) {
    EXPECT_EQ(poisson_knuth(1.5, rng), expected);
  }
}

TEST(PoissonKnuth, MeanAndVarianceMatchLambda) {
  std::mt19937_64 rng(1);
  constexpr int kDraws = 200'000;
  constexpr double kLambda = 2.3;
  double sum = 0.0;
  double sum_sq = 0.0;
  for (int i = 0; i < kDraws; ++i) {
    const double k = poisson_knuth(kLambda, rng);
    sum += k;
    sum_sq += k * k;
  }
  const double mean = sum / kDraws;
  // Poisson mean and variance both equal lambda; standard error of the mean is ~0.0034.
  EXPECT_NEAR(mean, kLambda, 0.02);
  EXPECT_NEAR(sum_sq / kDraws - mean * mean, kLambda, 0.05);
}
