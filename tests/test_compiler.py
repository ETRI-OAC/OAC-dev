import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aie.tools import MLIR_AIE_BIN_DIR

from oac.compiler import compile_design
from oac.design import generate_mlir


class CompilerTests(unittest.TestCase):
    def test_example(self):
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, "-m", "oac", "examples/passthrough.toml", "-o", tmp],
                check=True,
            )
            path = Path(tmp) / "design.mlir"
            subprocess.run(
                [Path(MLIR_AIE_BIN_DIR) / "aie-opt", path, "-o", os.devnull],
                check=True,
            )
            mlir = path.read_text()
            self.assertIn("aie.objectfifo.link", mlir)
            self.assertIn("aiex.dma_await_task", mlir)
            self.assertNotIn("aie.core", mlir)
            self.assertFalse((Path(tmp) / "design.xclbin").exists())

    def test_target_and_shapes(self):
        mlir = generate_mlir(
            target="npu1", dtype="bf16", elements=512, tile_elements=64
        )
        self.assertIn("aie.device(npu1_1col)", mlir)
        self.assertIn("memref<512xbf16>", mlir)
        self.assertIn("memref<64xbf16>", mlir)

    def test_invalid_transfer(self):
        for size, tile in [(0, 4), (16, 0), (10, 4), (16, 2), (16, True)]:
            with self.subTest(size=size, tile=tile), self.assertRaises(ValueError):
                generate_mlir(
                    target="npu2", dtype="i8", elements=size, tile_elements=tile
                )

    @unittest.skipUnless(os.getenv("OAC_TEST_NPU") == "1", "requires XRT and NPU2")
    def test_npu2_round_trip(self):
        import numpy as np
        from aie import iron
        from aie.utils.npukernel import NPUKernel

        values = np.random.default_rng(0).integers(
            -(2**31), 2**31, 4096, dtype=np.int32
        )
        mlir = generate_mlir(
            target="npu2", dtype="i32", elements=values.size, tile_elements=256
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            compile_design(mlir, output, xclbin=True)
            run = NPUKernel(output / "design.xclbin", output / "insts.bin")
            src = iron.tensor(values, dtype=np.int32, device="npu")
            dst = iron.zeros(values.shape, dtype=np.int32, device="npu")
            run(src, dst)
            np.testing.assert_array_equal(dst.numpy(), values)
