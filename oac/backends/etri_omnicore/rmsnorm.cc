#include "bf16.h"

// EXAONE normalizes the projected row before the host adds the residual.
extern "C" void rmsnorm(const bfloat16 *restrict x,
                        const bfloat16 *restrict weight,
                        bfloat16 *restrict out) {
  normalize(x, weight, out);
}
