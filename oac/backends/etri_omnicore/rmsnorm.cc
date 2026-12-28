#include <aie_api/aie.hpp>

// EXAONE normalizes the projected row before the host adds the residual.
extern "C" void rmsnorm(const bfloat16 *restrict x,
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
