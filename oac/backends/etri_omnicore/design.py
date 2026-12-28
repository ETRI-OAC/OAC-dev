"""Build standalone BF16 operators or the persistent EXAONE dataflow."""

from pathlib import Path

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, NPU2Col1, Tile
from ml_dtypes import bfloat16

from ...compiler import compile_design
from .fused import fused_mlir

WIDTHS = {"rmsnorm": 2048, "swiglu": 4096}
PROJECTIONS = {"gemv_2048": (2048, 4096), "gemv_4096": (4096, 2048)}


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


def projection_mlir(op: str) -> str:
    """Eight columns compute independent contiguous slices of W @ x."""
    k, n = PROJECTIONS[op]
    columns = 8
    rows = n // columns
    vector = np.ndarray[(k,), np.dtype[bfloat16]]
    weights = np.ndarray[(n * k,), np.dtype[bfloat16]]
    result = np.ndarray[(n,), np.dtype[bfloat16]]
    block = np.ndarray[(rows,), np.dtype[bfloat16]]
    dot = Kernel(op, "gemv.o", [vector, vector, block, np.int32])

    def compute(xs, ws, ys, fn):
        x = xs.acquire(1)
        y = ys.acquire(1)
        for index in range_(rows):
            fn(x, ws.acquire(1), y, index)
            ws.release(1)
        xs.release(1)
        ys.release(1)

    def slice_for(col, size):
        return TensorAccessPattern(
            (columns * size,),
            offset=col * size,
            sizes=[1, 1, 1, size],
            strides=[0, 0, 0, 1],
        )

    streams = []
    workers = []
    for col in range(columns):
        xs = ObjectFifo(vector, name=f"x{col}", depth=1)
        ws = ObjectFifo(vector, name=f"w{col}", depth=2)
        ys = ObjectFifo(block, name=f"y{col}", depth=1)
        workers.append(
            Worker(compute, [xs.cons(), ws.cons(), ys.prod(), dot], tile=Tile(col, 2))
        )
        streams.append((xs, ws, ys))
    rt = Runtime()
    with rt.sequence(vector, weights, result) as (x, w, y):
        rt.start(*workers)
        group = rt.task_group()
        for col, (xs, ws, ys) in enumerate(streams):
            shim = Tile(col, 0)
            rt.fill(xs.prod(), x, tile=shim, task_group=group)
            rt.fill(
                ws.prod(), w, tap=slice_for(col, rows * k), tile=shim, task_group=group
            )
            rt.drain(
                ys.cons(),
                y,
                tap=slice_for(col, rows),
                tile=shim,
                task_group=group,
                wait=True,
            )
        rt.finish_task_group(group)
    return str(Program(NPU2(), rt).resolve_program())


def build(
    output: Path, *, xclbin: bool, ffn: bool = False, fused: bool = False
) -> None:
    if fused:
        compile_design(
            fused_mlir(),
            output / "fused",
            xclbin=xclbin,
            aie2p_source=Path(__file__).with_name("fused.cc"),
        )
        return
    for op in WIDTHS:
        compile_design(
            generate_mlir(op),
            output / op,
            xclbin=xclbin,
            aie2p_source=Path(__file__).with_name(f"{op}.cc"),
        )
    if ffn:
        for op in PROJECTIONS:
            compile_design(
                projection_mlir(op),
                output / op,
                xclbin=xclbin,
                aie2p_source=Path(__file__).with_name("gemv.cc"),
            )
