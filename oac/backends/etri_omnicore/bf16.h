#pragma once

#include <aie_api/aie.hpp>

// The core holds one token and streams consecutive rows of W[out, in].
template <int K>
static inline bfloat16 dot(const bfloat16 *restrict x,
                           const bfloat16 *restrict w) {
  constexpr int lanes = 32;
  auto sum = aie::zeros<accfloat, lanes>();
  for (int k = 0; k < K; k += lanes)
    sum = aie::mac(sum, aie::load_v<lanes>(x + k), aie::load_v<lanes>(w + k));
  return static_cast<bfloat16>(aie::reduce_add(sum.to_vector<float>()));
}

static inline void normalize(const bfloat16 *restrict x,
                             const bfloat16 *restrict weight,
                             bfloat16 *restrict out) {
  constexpr int width = 2048;
  constexpr int lanes = 32;
  auto sums = aie::zeros<accfloat, lanes>();
  for (int i = 0; i < width; i += lanes)
    sums = aie::mac_square(sums, aie::load_v<lanes>(x + i));

  const float mean = aie::reduce_add(sums.to_vector<float>()) / width;
  const auto scale = aie::broadcast<bfloat16, lanes>(aie::invsqrt(mean + 1e-5f));
  for (int i = 0; i < width; i += lanes) {
    auto row = aie::mul(aie::load_v<lanes>(x + i), scale).to_vector<bfloat16>();
    auto y = aie::mul(row, aie::load_v<lanes>(weight + i));
    aie::store_v(out + i, y.to_vector<bfloat16>());
  }
}

template <int Width>
static inline void activate(const bfloat16 *restrict gate,
                            const bfloat16 *restrict up,
                            bfloat16 *restrict out) {
  constexpr int lanes = 16;
  const auto half = aie::broadcast<bfloat16, lanes>(0.5f);
  const auto one = aie::broadcast<bfloat16, lanes>(1.0f);
  for (int i = 0; i < Width; i += lanes) {
    auto g = aie::load_v<lanes>(gate + i);
    auto t = aie::tanh<bfloat16>(aie::mul(g, half).to_vector<float>());
    auto sigmoid = aie::mul(half, aie::add(one, t)).to_vector<bfloat16>();
    auto silu = aie::mul(g, sigmoid).to_vector<bfloat16>();
    auto y = aie::mul(silu, aie::load_v<lanes>(up + i));
    aie::store_v(out + i, y.to_vector<bfloat16>());
  }
}
