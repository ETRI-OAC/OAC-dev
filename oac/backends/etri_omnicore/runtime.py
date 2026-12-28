"""BF16 PyTorch to XRT bridge for ETRI-OmniCore XDNA2 kernels."""

from pathlib import Path
from threading import Lock

import torch
from aie import iron
from aie.utils import has_xrt
from aie.utils.npukernel import NPUKernel
from ml_dtypes import bfloat16

from .design import PROJECTIONS, WIDTHS


class XDNABackend:
    """Synchronous inference with persistent input and output buffers per operator."""

    def __init__(self, directory: Path, *, ffn: bool = False):
        if not has_xrt or iron.get_current_device().resolve().name != "npu2":
            raise RuntimeError("ETRI-OmniCore requires PyXRT and an XDNA2 NPU")
        self.kernels = {}
        self.buffers = {}
        self.ffn = ffn
        self._lock = Lock()
        sizes = {op: (width, width, width) for op, width in WIDTHS.items()}
        if ffn:
            # Only x and y are shared. Each projection owns its weight BO.
            sizes.update(PROJECTIONS)
        self.calls = dict.fromkeys(sizes, 0)
        self.submit_wait_ns = dict.fromkeys(sizes, 0)
        for op, widths in sizes.items():
            binary = directory / op / "design.xclbin"
            insts = directory / op / "insts.bin"
            for artifact in (binary, insts):
                if not artifact.is_file() or not artifact.stat().st_size:
                    cmd = "python -m oac.exaone4 build" + (" --ffn" if ffn else "")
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
