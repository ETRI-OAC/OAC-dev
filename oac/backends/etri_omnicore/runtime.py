"""BF16 PyTorch to XRT bridge for ETRI-OmniCore XDNA2 kernels."""

from pathlib import Path
from threading import Lock

import torch
from aie import iron
from aie.utils import has_xrt
from aie.utils.npukernel import NPUKernel
from ml_dtypes import bfloat16

from .design import PROJECTIONS, WIDTHS
from .fused import (
    COLUMNS,
    DOWN_ROWS,
    DOWN_START,
    GATE_ROWS,
    HIDDEN,
    INPUT_SIZE,
    INTERMEDIATE,
    OUTPUT_SIZE,
    SCRATCH_SIZE,
    TOKENS,
    WEIGHT_ROWS,
    WEIGHT_SIZE,
)


class XDNABackend:
    """Synchronous inference with persistent input and output buffers per operator."""

    def __init__(self, directory: Path, *, ffn: bool = False, fused: bool = False):
        if not has_xrt or iron.get_current_device().resolve().name != "npu2":
            raise RuntimeError("ETRI-OmniCore requires PyXRT and an XDNA2 NPU")
        self.kernels = {}
        self.buffers = {}
        self.ffn = ffn or fused
        self.fused = fused
        self._lock = Lock()
        sizes = {op: (width, width, width) for op, width in WIDTHS.items()}
        if fused:
            from aie.utils import DefaultNPURuntime

            self._runtime = DefaultNPURuntime
            self._fused_handle = None
            sizes = {"fused": (INPUT_SIZE, SCRATCH_SIZE, OUTPUT_SIZE)}
        elif ffn:
            # Only x and y are shared. Each projection owns its weight BO.
            sizes.update(PROJECTIONS)
        self.calls = dict.fromkeys(sizes, 0)
        self.submit_wait_ns = dict.fromkeys(sizes, 0)
        for op, widths in sizes.items():
            binary = directory / op / "design.xclbin"
            insts = directory / op / "insts.bin"
            for artifact in (binary, insts):
                if not artifact.is_file() or not artifact.stat().st_size:
                    flag = " --fused" if fused else " --ffn" if ffn else ""
                    cmd = "python -m oac.exaone4 build" + flag
                    raise FileNotFoundError(
                        f"Missing {artifact}. Run {cmd} -o {directory}"
                    )
            self.kernels[op] = NPUKernel(binary.resolve(), insts.resolve())
            self.buffers[op] = [
                iron.zeros((width,), dtype=bfloat16, device="npu") for width in widths
            ]

    def _run(self, op: str, x: torch.Tensor, rhs) -> torch.Tensor:
        projection = op in PROJECTIONS
        width, n = PROJECTIONS[op] if projection else (WIDTHS[op], WIDTHS[op])
        if torch.is_grad_enabled():
            raise RuntimeError("Use torch.inference_mode() for XDNA2 inference")
        inputs = (x,) if projection else (x, rhs)
        if any(t.device.type != "cpu" or t.dtype != torch.bfloat16 for t in inputs):
            raise ValueError("Expected CPU bfloat16 tensors")
        if not x.ndim or x.size(-1) != width:
            raise ValueError(f"{op} expects rows of width {width}")
        expected = (width,) if op == "rmsnorm" else x.shape
        if not projection and rhs.shape != expected:
            raise ValueError(f"{op} expects a second input of shape {tuple(expected)}")

        rows = x.reshape(-1, width)
        out = x.new_empty((rows.size(0), n))
        with self._lock:
            if projection:
                a, c = self.buffers[op]
                b = rhs
            else:
                a, b, c = self.buffers[op]
            if op == "rmsnorm":
                # A learned scale is shared across all tokens of this layer.
                b.torch_view().copy_(rhs)
            elif op == "swiglu":
                other = rhs.reshape(-1, width)
            for index, row in enumerate(rows):
                a.torch_view().copy_(row)
                if op == "swiglu":
                    b.torch_view().copy_(other[index])
                self._dispatch(op, a, b, c)
                out[index].copy_(c.to_torch())
        return out.reshape(*x.shape[:-1], n)

    def _dispatch(self, op, *buffers):
        if op == "fused":
            # Keep the context and instruction BO across layers and turns.
            # IRON removes the kernel attribute when it evicts a context.
            if not hasattr(self._fused_handle, "kernel"):
                self._fused_handle = self._runtime.load(self.kernels[op])
            result = self._runtime.run(self._fused_handle, list(buffers))
        else:
            _, result = self.kernels[op](*buffers)
        if not result.is_success():
            raise RuntimeError(f"XRT command failed for {op}: {result.ret}")
        self.calls[op] += 1
        # IRON measures host time between XRT kernel submission and wait().
        self.submit_wait_ns[op] += result.npu_time

    def rmsnorm(self, x, weight):
        return self._run("rmsnorm", x, weight)

    def swiglu(self, gate, up):
        return self._run("swiglu", gate, up)

    def post_attention(self, attention, residual, weights):
        """One submission per four independent rows, including residuals."""
        if torch.is_grad_enabled():
            raise RuntimeError("Use torch.inference_mode() for XDNA2 inference")
        if (
            attention.shape != residual.shape
            or not attention.ndim
            or attention.size(-1) != HIDDEN
            or any(
                t.dtype != torch.bfloat16 or t.device.type != "cpu"
                for t in (attention, residual)
            )
        ):
            raise ValueError("Expected matching CPU bfloat16 rows of width 2048")
        rows = attention.reshape(-1, HIDDEN)
        skip = residual.reshape_as(rows)
        out = attention.new_empty(rows.shape)
        with self._lock:
            x, scratch, y = self.buffers["fused"]
            for i in range(0, len(rows), TOKENS):
                count = min(TOKENS, len(rows) - i)
                data = x.torch_view().view(TOKENS, 2 * HIDDEN)
                data[:count, :HIDDEN].copy_(rows[i : i + count])
                data[:count, HIDDEN:].copy_(skip[i : i + count])
                if count < TOKENS:
                    data[count:].zero_()
                self._dispatch("fused", x, weights, scratch, y)
                out[i : i + count].copy_(y.to_torch().view(TOKENS, HIDDEN)[:count])
        return out.view_as(attention)


@torch.no_grad()
def pack_layer(block):
    """Pack one layer in the exact per-column order consumed by fused.cc."""
    gate, up, down = block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj
    norm1 = block.post_attention_layernorm.weight
    norm2 = block.post_feedforward_layernorm.weight
    if any(m.bias is not None for m in (gate, up, down)):
        raise ValueError("Fused projections must be bias-free")
    for weight, shape in (
        (gate.weight, (INTERMEDIATE, HIDDEN)),
        (up.weight, (INTERMEDIATE, HIDDEN)),
        (down.weight, (HIDDEN, INTERMEDIATE)),
        (norm1, (HIDDEN,)),
        (norm2, (HIDDEN,)),
    ):
        if (
            weight.shape != shape
            or weight.dtype != torch.bfloat16
            or weight.device.type != "cpu"
        ):
            raise ValueError(f"Expected a CPU bfloat16 weight of shape {shape}")

    buffer = iron.zeros((WEIGHT_SIZE,), dtype=bfloat16, device="npu")
    packed = buffer.torch_view().view(COLUMNS, WEIGHT_ROWS, INTERMEDIATE)
    packed[:, 0, :HIDDEN].copy_(norm1)
    packed[:, 0, HIDDEN:].copy_(norm2)
    packed[:, 1:DOWN_START, :HIDDEN].copy_(
        gate.weight.reshape(COLUMNS, GATE_ROWS, HIDDEN)
    )
    packed[:, 1:DOWN_START, HIDDEN:].copy_(
        up.weight.reshape(COLUMNS, GATE_ROWS, HIDDEN)
    )
    packed[:, DOWN_START:].copy_(down.weight.reshape(COLUMNS, DOWN_ROWS, INTERMEDIATE))
    buffer.to("npu")
    return buffer


class XDNALinear(torch.nn.Module):
    """Stage one row-major W[out, in] once per offload context."""

    def __init__(self, original, backend):
        super().__init__()
        self.backend = backend
        self.weight = original.weight
        n, k = self.weight.shape
        self.op = f"gemv_{k}"
        if (
            not backend.ffn
            or PROJECTIONS.get(self.op) != (k, n)
            or original.bias is not None
        ):
            raise ValueError("Expected a bias-free EXAONE FFN projection with --ffn")
        if self.weight.device.type != "cpu" or self.weight.dtype != torch.bfloat16:
            raise ValueError("Expected a CPU bfloat16 weight matrix")
        self.buffer = iron.zeros((k * n,), dtype=bfloat16, device="npu")
        self.buffer.torch_view().copy_(self.weight.detach().flatten())
        self.buffer.to("npu")

    def forward(self, x):
        return self.backend._run(self.op, x, self.buffer)
