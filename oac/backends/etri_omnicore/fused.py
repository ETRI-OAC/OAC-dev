"""Single-command XDNA2 dataflow for up to four EXAONE post-attention rows."""

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

COLUMNS = 8
TOKENS = 4
HIDDEN = 2048
INTERMEDIATE = 4096
GATE_ROWS = INTERMEDIATE // COLUMNS
DOWN_ROWS = HIDDEN // COLUMNS
# Header containing both norm weights, then gate/up pairs, then down rows.
DOWN_START = 1 + GATE_ROWS
WEIGHT_ROWS = DOWN_START + DOWN_ROWS
WEIGHT_SIZE = COLUMNS * WEIGHT_ROWS * INTERMEDIATE
INPUT_SIZE = TOKENS * INTERMEDIATE
SCRATCH_SIZE = 2 * INPUT_SIZE
OUTPUT_SIZE = TOKENS * HIDDEN


def _vector(width):
    return np.ndarray[(width,), np.dtype[bfloat16]]


def _slice(total, offset, size):
    return TensorAccessPattern(
        (total,), offset=offset, sizes=[1, 1, 1, size], strides=[0, 0, 0, 1]
    )


def _scatter(total, offset, stride, rows):
    # A memtile joins one block per token. Scatter each group of four
    # blocks into the corresponding token rows in the destination.
    return TensorAccessPattern(
        (total,),
        offset=offset,
        sizes=[1, rows // DOWN_ROWS, TOKENS, DOWN_ROWS],
        strides=[0, DOWN_ROWS, stride, 1],
    )


def fused_mlir():
    vector = _vector(INTERMEDIATE)
    block = _vector(DOWN_ROWS)
    state = _vector(3 * HIDDEN)
    prepare = Kernel("prepare", "fused.o", [vector, vector, state])
    pair = Kernel("gate_up", "fused.o", [state, vector, np.int32])
    activate = Kernel("activate_block", "fused.o", [state, block])
    down = Kernel("project_down", "fused.o", [vector, vector, block, np.int32])
    finish = Kernel("finish", "fused.o", [vector, state, block, np.int32])

    def compute(xs, ws, ys, local, init, dot_pair, act, project, post, col):
        init(xs.acquire(1), ws.acquire(1), local)
        xs.release(1)
        ws.release(1)
        for _ in range_(GATE_ROWS // DOWN_ROWS):
            for row in range_(DOWN_ROWS):
                dot_pair(local, ws.acquire(1), row)
                ws.release(1)
            act(local, ys.acquire(1))
            ys.release(1)

        hidden = xs.acquire(1)
        output = ys.acquire(1)
        for row in range_(DOWN_ROWS):
            project(hidden, ws.acquire(1), output, row)
            ws.release(1)
        xs.release(1)
        ys.release(1)

        post(xs.acquire(1), local, ys.acquire(1), col)
        xs.release(1)
        ys.release(1)

    streams = []
    workers = []
    for col in range(COLUMNS):
        mem = Tile(col, 1)
        xs = ObjectFifo(_vector(INPUT_SIZE), name=f"x{col}", depth=1)
        ws = ObjectFifo(vector, name=f"w{col}", depth=2)
        ys = ObjectFifo(_vector(TOKENS * DOWN_ROWS), name=f"y{col}", depth=1)
        inputs = xs.cons().split(
            [i * INTERMEDIATE for i in range(TOKENS)],
            obj_types=[vector] * TOKENS,
            names=[f"in{col}_{i}" for i in range(TOKENS)],
            tile=mem,
        )
        outputs = ys.prod().join(
            [i * DOWN_ROWS for i in range(TOKENS)],
            obj_types=[block] * TOKENS,
            names=[f"out{col}_{i}" for i in range(TOKENS)],
            tile=mem,
        )
        # Broadcast each weight row to all four cores in this column.
        for i in range(TOKENS):
            local = Buffer(type=state, name=f"state{col}_{i}")
            workers.append(
                Worker(
                    compute,
                    [
                        inputs[i].cons(),
                        ws.cons(),
                        outputs[i].prod(),
                        local,
                        prepare,
                        pair,
                        activate,
                        down,
                        finish,
                        col,
                    ],
                    tile=Tile(col, 2 + i),
                )
            )
        streams.append((xs.prod(), ws.prod(), ys.cons(), Tile(col, 0)))

    rt = Runtime()
    with rt.sequence(
        _vector(INPUT_SIZE),
        _vector(WEIGHT_SIZE),
        _vector(SCRATCH_SIZE),
        _vector(OUTPUT_SIZE),
    ) as (x, w, scratch, y):
        rt.start(*workers)
        # Drain every column before any reads of the assembled vector.
        # All three phases execute inside the same NPU instruction sequence.
        group = rt.task_group()
        for col, (xs, ws, ys, shim) in enumerate(streams):
            base = col * WEIGHT_ROWS * INTERMEDIATE
            rt.fill(xs, x, tile=shim, task_group=group)
            rt.fill(
                ws,
                w,
                tap=_slice(WEIGHT_SIZE, base, DOWN_START * INTERMEDIATE),
                tile=shim,
                task_group=group,
            )
            rt.drain(
                ys,
                scratch,
                tap=_scatter(SCRATCH_SIZE, col * GATE_ROWS, INTERMEDIATE, GATE_ROWS),
                tile=shim,
                task_group=group,
                wait=True,
            )
        rt.finish_task_group(group)

        group = rt.task_group()
        for col, (xs, ws, ys, shim) in enumerate(streams):
            base = (col * WEIGHT_ROWS + DOWN_START) * INTERMEDIATE
            rt.fill(
                xs,
                scratch,
                tap=_slice(SCRATCH_SIZE, 0, INPUT_SIZE),
                tile=shim,
                task_group=group,
            )
            rt.fill(
                ws,
                w,
                tap=_slice(WEIGHT_SIZE, base, DOWN_ROWS * INTERMEDIATE),
                tile=shim,
                task_group=group,
            )
            rt.drain(
                ys,
                scratch,
                tap=_scatter(
                    SCRATCH_SIZE, INPUT_SIZE + col * DOWN_ROWS, INTERMEDIATE, DOWN_ROWS
                ),
                tile=shim,
                task_group=group,
                wait=True,
            )
        rt.finish_task_group(group)

        group = rt.task_group()
        for col, (xs, _, ys, shim) in enumerate(streams):
            # Only the first HIDDEN elements of this padded vector are used.
            rt.fill(
                xs,
                scratch,
                tap=_slice(SCRATCH_SIZE, INPUT_SIZE, INPUT_SIZE),
                tile=shim,
                task_group=group,
            )
            rt.drain(
                ys,
                y,
                tap=_scatter(OUTPUT_SIZE, col * DOWN_ROWS, HIDDEN, DOWN_ROWS),
                tile=shim,
                task_group=group,
                wait=True,
            )
        rt.finish_task_group(group)

    return str(Program(NPU2(), rt).resolve_program())
