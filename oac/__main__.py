import argparse
import subprocess
import tomllib
from pathlib import Path

from .compiler import compile_design
from .design import generate_mlir


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m oac",
        description="Compile a DMA passthrough with MLIR-AIE",
        epilog="For the EXAONE 4.0 backend, run python -m oac.exaone4 --help",
    )
    parser.add_argument("config", type=Path, help="design parameters in TOML")
    parser.add_argument("--emit", choices=("mlir", "xclbin"), default="mlir")
    parser.add_argument(
        "-o", "--output", type=Path, help="output directory (build/<emit>)"
    )
    args = parser.parse_args()
    output = args.output or Path("build") / args.emit
    try:
        with args.config.open("rb") as file:
            config = tomllib.load(file)
        mlir = generate_mlir(**config)
        compile_design(mlir, output, xclbin=args.emit == "xclbin")
    except (
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))
    print(f"Output directory: {output}")


if __name__ == "__main__":
    main()
