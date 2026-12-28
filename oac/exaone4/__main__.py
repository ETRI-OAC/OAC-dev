"""Build EXAONE operators or run a local Transformers checkpoint."""

import argparse
import os
import subprocess
from pathlib import Path

from ..backends.etri_omnicore.design import build

DEFAULT_DIR = Path("build/exaone4")


def main():
    cli = argparse.ArgumentParser(prog="python -m oac.exaone4")
    commands = cli.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("build", help="compile the selected XDNA2 kernels")
    compiler.add_argument("--emit", choices=["mlir", "xclbin"], default="xclbin")
    compiler.add_argument("-o", "--output", type=Path, default=DEFAULT_DIR)
    runner = commands.add_parser("run", help="run a local EXAONE 4.0 1.2B checkpoint")
    for command in (compiler, runner):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument(
            "--ffn",
            action="store_true",
            help="include gate, up and down projections on XDNA2",
        )
        mode.add_argument(
            "--fused",
            action="store_true",
            help="run both norms, residuals and the entire FFN in one persistent XDNA2 kernel",
        )
    runner.add_argument(
        "--model",
        type=Path,
        default=os.getenv("EXAONE4_MODEL"),
        help="local checkpoint (default: EXAONE4_MODEL)",
    )
    runner.add_argument("--prompt", help="answer once instead of starting a chat")
    runner.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print per-turn TPS and execution details to stderr",
    )
    runner.add_argument(
        "--backend", choices=["etri-omnicore", "torch"], default="etri-omnicore"
    )
    runner.add_argument(
        "--layers", default="0", help="comma-separated layer IDs or all"
    )
    runner.add_argument("--max-new-tokens", type=int, default=256)
    runner.add_argument(
        "--compare", action="store_true", help="compare first-step logits with PyTorch"
    )
    runner.add_argument(
        "--verify-npu",
        action="store_true",
        help="check this PID's XRT hardware completions",
    )
    runner.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_DIR,
        help="compiled artifact directory",
    )
    args = cli.parse_args()
    try:
        if args.command == "build":
            build(
                args.output,
                xclbin=args.emit == "xclbin",
                ffn=args.ffn,
                fused=args.fused,
            )
        elif args.backend == "torch" and (
            args.compare or args.verify_npu or args.ffn or args.fused
        ):
            cli.error(
                "--compare, --ffn, --fused and --verify-npu require --backend etri-omnicore"
            )
        else:
            if not args.model:
                cli.error("provide --model or set EXAONE4_MODEL")
            if args.max_new_tokens < 1:
                cli.error("--max-new-tokens must be positive")
            from .chat import run

            run(args)
    except KeyboardInterrupt:
        print()
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
