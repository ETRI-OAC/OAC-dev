"""BF16 PyTorch to XRT bridge for ETRI-OmniCore XDNA2 kernels."""

from pathlib import Path
from threading import Lock

import torch
from aie import iron
from aie.utils import has_xrt
from aie.utils.npukernel import NPUKernel
from ml_dtypes import bfloat16

from .design import WIDTHS


class XDNABackend:
    """Synchronous inference with persistent input and output buffers per operator."""

    def __init__(self, directory: Path):
        if not has_xrt or iron.get_current_device().resolve().name != "npu2":
            raise RuntimeError("ETRI-OmniCore requires PyXRT and an XDNA2 NPU")
        self.kernels = {}
        self.buffers = {}
        self.calls = dict.fromkeys(WIDTHS, 0)
        self._lock = Lock()
        for op, width in WIDTHS.items():
            binary = directory / op / "design.xclbin"
            insts = directory / op / "insts.bin"
            for artifact in (binary, insts):
                if not artifact.is_file() or not artifact.stat().st_size:
                    raise FileNotFoundError(f"Build EXAONE first. Missing {artifact}")
            self.kernels[op] = NPUKernel(binary.resolve(), insts.resolve())
            self.buffers[op] = [
                iron.zeros((width,), dtype=bfloat16, device="npu") for _ in range(3)
            ]

    def _run(self, op: str, x: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        width = WIDTHS[op]
        if torch.is_grad_enabled():
            raise RuntimeError("Use torch.inference_mode() for XDNA2 inference")
        if any(t.device.type != "cpu" or t.dtype != torch.bfloat16 for t in (x, rhs)):
            raise ValueError("Expected CPU bfloat16 tensors")
        if not x.ndim or x.size(-1) != width:
            raise ValueError(f"{op} expects rows of width {width}")
        expected = (width,) if op == "rmsnorm" else x.shape
        if rhs.shape != expected:
            raise ValueError(f"{op} expects a second input of shape {tuple(expected)}")

        rows = x.reshape(-1, width)
        other = rhs.reshape(-1, width)
        out = torch.empty_like(rows, memory_format=torch.contiguous_format)
        with self._lock:
            a, b, c = self.buffers[op]
            if op == "rmsnorm":
                # A learned scale is shared across all tokens of this layer.
                b.torch_view().copy_(rhs)
            for index, row in enumerate(rows):
                a.torch_view().copy_(row)
                if op == "swiglu":
                    b.torch_view().copy_(other[index])
                self.kernels[op](a, b, c)
                out[index].copy_(c.to_torch())
                self.calls[op] += 1
        return out.reshape_as(x)

    def rmsnorm(self, x, weight):
        return self._run("rmsnorm", x, weight)

    def swiglu(self, gate, up):
        return self._run("swiglu", gate, up)
