"""Emit a verified IRON design and optionally package it for XRT."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from aie.tools import MLIR_AIE_BIN_DIR


def compile_design(
    mlir: str, output: Path, *, xclbin: bool = False, aie2p_source: Path | None = None
) -> None:
    if xclbin and not shutil.which("xclbinutil"):
        raise RuntimeError("xclbinutil not found. Source the XRT setup script first.")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        (work / "design.mlir").write_text(mlir, encoding="utf-8")
        artifacts = ["design.mlir"]
        if xclbin:
            flags = []
            if aie2p_source:
                from aie.utils.compile.utils import compile_cxx_core_function
                from aie.utils.config import peano_install_dir

                compile_cxx_core_function(
                    str(aie2p_source), "aie2p", str(work / f"{aie2p_source.stem}.o")
                )
                flags.append(f"--peano={peano_install_dir()}")
            subprocess.run(
                [
                    Path(MLIR_AIE_BIN_DIR) / "aiecc",
                    "--no-compile-host",
                    "--no-xchesscc",
                    "--no-xbridge",
                    *flags,
                    "--aie-generate-xclbin",
                    "--xclbin-name=design.xclbin",
                    "--aie-generate-npu-insts",
                    "--npu-insts-name=insts.bin",
                    "design.mlir",
                ],
                cwd=work,
                check=True,
            )
            artifacts.extend(["design.xclbin", "insts.bin"])

        # Some aiecc versions return success even when packaging did not run.
        for name in artifacts:
            path = work / name
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"missing or empty artifact: {name}")
        for name in artifacts:
            (work / name).replace(output / name)
