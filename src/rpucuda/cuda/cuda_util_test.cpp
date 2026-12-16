/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_util.h"
#include "gtest/gtest.h"
#include <vector>

namespace {

using namespace RPU;

std::vector<float> sampleUniform(CudaContext &context) {
  CudaArray<float> values(&context, 32);
  context.randUniform(values.getData(), values.getSize());
  return values.cpu();
}

TEST(CudaContextTest, CopiedGeneratorsUseDistinctReproducibleSeeds) {
  CudaContext original;
  original.setRandomSeed(123);

  setCudaManualSeed(42);
  CudaContext first(original);
  CudaContext second(original);
  const auto first_draws = sampleUniform(first);
  const auto second_draws = sampleUniform(second);
  EXPECT_NE(first_draws, second_draws);

  setCudaManualSeed(42);
  CudaContext replay_first(original);
  CudaContext replay_second(original);
  EXPECT_EQ(first_draws, sampleUniform(replay_first));
  EXPECT_EQ(second_draws, sampleUniform(replay_second));
}

} // namespace

int main(int argc, char **argv) {
  RPU::resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
