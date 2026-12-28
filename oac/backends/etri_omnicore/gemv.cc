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

extern "C" void gemv_2048(const bfloat16 *x, const bfloat16 *w,
                          bfloat16 *out, int row) {
  out[row] = dot<2048>(x, w);
}

extern "C" void gemv_4096(const bfloat16 *x, const bfloat16 *w,
                          bfloat16 *out, int row) {
  out[row] = dot<4096>(x, w);
}
