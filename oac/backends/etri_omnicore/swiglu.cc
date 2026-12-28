#include "bf16.h"

// Inputs are already projected. Two tiles make one 4096-element FFN row.
extern "C" void swiglu(const bfloat16 *restrict gate,
                       const bfloat16 *restrict up,
                       bfloat16 *restrict out) {
  activate<2048>(gate, up, out);
}
