"""Compile one row per dispatch. Each core consumes two BF16 input streams."""

from pathlib import Path

import numpy as np
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2Col1
from ml_dtypes import bfloat16

from ...compiler import compile_design

WIDTHS = {"rmsnorm": 2048, "swiglu": 4096}


def generate_mlir(op: str) -> str:
    tile = np.ndarray[(2048,), np.dtype[bfloat16]]
    row = np.ndarray[(WIDTHS[op],), np.dtype[bfloat16]]
    lhs = ObjectFifo(tile, name="lhs")
    rhs = ObjectFifo(tile, name="rhs")
    result = ObjectFifo(tile, name="result")
    kernel = Kernel(op, f"{op}.o", [tile, tile, tile])

    def compute(a, b, c, fn):
        fn(a.acquire(1), b.acquire(1), c.acquire(1))
        a.release(1)
        b.release(1)
        c.release(1)

    worker = Worker(compute, [lhs.cons(), rhs.cons(), result.prod(), kernel])
    rt = Runtime()
    with rt.sequence(row, row, row) as (a, b, c):
        rt.start(worker)
        rt.fill(lhs.prod(), a)
        rt.fill(rhs.prod(), b)
        rt.drain(result.cons(), c, wait=True)
    return str(Program(NPU2Col1(), rt).resolve_program())


def build(output: Path, *, xclbin: bool) -> None:
    for op in WIDTHS:
        compile_design(
            generate_mlir(op),
            output / op,
            xclbin=xclbin,
            aie2p_source=Path(__file__).with_name(f"{op}.cc"),
        )
