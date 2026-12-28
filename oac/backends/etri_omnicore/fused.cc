#include "bf16.h"

// Each of the four workers in a column keeps one token's residual
// and final RMSNorm weights across both exchanges with other columns.
struct State {
  bfloat16 hidden[2048];
  bfloat16 scale[2048];
  bfloat16 temp[2048];
};
static_assert(sizeof(State) == 6144 * sizeof(bfloat16));

static inline void residual_add(const bfloat16 *a, const bfloat16 *b,
                                bfloat16 *out, int width) {
  // Match PyTorch BF16 addition, then restore the projection rounding mode.
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  for (int i = 0; i < width; i += 32)
    aie::store_v(out + i, aie::add(aie::load_v<32>(a + i),
                                   aie::load_v<32>(b + i)));
}

extern "C" void prepare(const bfloat16 *input, const bfloat16 *weights,
                        State *s) {
  normalize(input, weights, s->temp);
  residual_add(s->temp, input + 2048, s->hidden, 2048);
  for (int i = 0; i < 2048; i += 32)
    aie::store_v(s->scale + i, aie::load_v<32>(weights + 2048 + i));
}

extern "C" void gate_up(State *s, const bfloat16 *pair, int row) {
  s->temp[row] = dot<2048>(s->hidden, pair);
  s->temp[256 + row] = dot<2048>(s->hidden, pair + 2048);
}

extern "C" void activate_block(const State *s, bfloat16 *out) {
  activate<256>(s->temp, s->temp + 256, out);
}

extern "C" void project_down(const bfloat16 *x, const bfloat16 *weight,
                             bfloat16 *out, int row) {
  out[row] = dot<4096>(x, weight);
}

extern "C" void finish(const bfloat16 *down, State *s, bfloat16 *out, int col) {
  normalize(down, s->scale, s->temp);
  residual_add(s->temp + 256 * col, s->hidden + 256 * col, out, 256);
}
