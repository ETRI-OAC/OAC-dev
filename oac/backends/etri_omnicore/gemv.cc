#include "bf16.h"

extern "C" void gemv_2048(const bfloat16 *x, const bfloat16 *w,
                          bfloat16 *out, int row) {
  out[row] = dot<2048>(x, w);
}

extern "C" void gemv_4096(const bfloat16 *x, const bfloat16 *w,
                          bfloat16 *out, int row) {
  out[row] = dot<4096>(x, w);
}
