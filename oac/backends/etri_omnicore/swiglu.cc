#include <aie_api/aie.hpp>

// Inputs are already projected. Two tiles make one 4096-element FFN row.
extern "C" void swiglu(const bfloat16 *restrict gate,
                       const bfloat16 *restrict up,
                       bfloat16 *restrict out) {
  constexpr int lanes = 16;
  const auto half = aie::broadcast<bfloat16, lanes>(0.5f);
  const auto one = aie::broadcast<bfloat16, lanes>(1.0f);
  for (int i = 0; i < 2048; i += lanes) {
    auto g = aie::load_v<lanes>(gate + i);
    auto t = aie::tanh<bfloat16>(aie::mul(g, half).to_vector<float>());
    auto sigmoid = aie::mul(half, aie::add(one, t)).to_vector<bfloat16>();
    auto silu = aie::mul(g, sigmoid).to_vector<bfloat16>();
    auto y = aie::mul(silu, aie::load_v<lanes>(up + i));
    aie::store_v(out + i, y.to_vector<bfloat16>());
  }
}
