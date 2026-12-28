"""A single-column DMA path with no compute kernel."""

import numpy as np
from aie.iron import ObjectFifo, Program, Runtime, str_to_dtype
from aie.iron.device import from_name


def generate_mlir(*, target: str, dtype: str, elements: int, tile_elements: int) -> str:
    if target not in ("npu1", "npu2"):
        raise ValueError("target must be npu1 or npu2")
    if any(type(n) is not int or n <= 0 for n in (elements, tile_elements)):
        raise ValueError("elements and tile_elements must be positive integers")
    if elements % tile_elements:
        raise ValueError("elements must be divisible by tile_elements")

    scalar = str_to_dtype(dtype)
    if tile_elements * np.dtype(scalar).itemsize % 4:
        raise ValueError("each DMA tile must contain a multiple of 4 bytes")
    tensor_type = np.ndarray[(elements,), np.dtype[scalar]]
    tile_type = np.ndarray[(tile_elements,), np.dtype[scalar]]

    inputs = ObjectFifo(tile_type, name="input")
    # Replace this memory-tile link with a Worker and an output FIFO for compute.
    outputs = inputs.cons().forward(name="output")

    runtime = Runtime()
    with runtime.sequence(tensor_type, tensor_type) as (src, dst):
        runtime.fill(inputs.prod(), src)
        runtime.drain(outputs.cons(), dst, wait=True)

    device = from_name(target, n_cols=1)
    return str(Program(device, runtime).resolve_program())
