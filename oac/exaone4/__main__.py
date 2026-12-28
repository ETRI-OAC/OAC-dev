"""Build EXAONE operators or run a local Transformers checkpoint."""

import argparse
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from ..backends.etri_omnicore.design import build
from ..backends.etri_omnicore.verify import snapshot, verify

DEFAULT_DIR = Path("build/exaone4")


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..backends.etri_omnicore.runtime import XDNABackend
    from .model import offload

    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    backend = (
        XDNABackend(args.output, ffn=args.ffn)
        if args.backend == "etri-omnicore"
        else None
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    layers = (
        list(range(len(model.model.layers)))
        if args.layers == "all"
        else [int(i) for i in args.layers.split(",")]
    )
    stats = {"backend": args.backend, "prompt_tokens": tokens.size(1)}
    with torch.inference_mode():
        if args.compare:
            ref = model(tokens, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        if args.verify_npu:
            before = snapshot()
        setup_start = perf_counter()
        with offload(model, backend, layers) if backend else nullcontext():
            start = perf_counter()
            if backend:
                stats["offload_setup_ms"] = round((start - setup_start) * 1000, 2)
            result = model.generate(
                tokens,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=args.compare,
            )
            stats["generate_ms"] = round((perf_counter() - start) * 1000, 2)
        if args.verify_npu:
            stats["xrt_smi"] = verify(before, snapshot(), sum(backend.calls.values()))
        if args.compare:
            actual = result.logits[0][0].float()
            if not torch.isfinite(actual).all():
                raise RuntimeError("Non-finite logits from the XDNA2 path")
            stats.update(
                cosine=torch.cosine_similarity(ref, actual, dim=0).item(),
                relative_l2=((actual - ref).norm() / ref.norm()).item(),
                torch_top1=ref.argmax().item(),
                xdna_top1=actual.argmax().item(),
            )
    if backend:
        if not all(backend.calls.values()):
            raise RuntimeError(
                f"Some NPU operators were not dispatched: {backend.calls}"
            )
        stats.update(
            execution="cpu+xdna2",
            ffn_projections="xdna2" if args.ffn else "cpu",
            layers=layers,
            npu_calls=backend.calls,
            xrt_submit_wait_ms={
                op: round(ns / 1e6, 3) for op, ns in backend.submit_wait_ns.items()
            },
        )
    print(json.dumps(stats))
    print(
        tokenizer.decode(
            result.sequences[0, tokens.size(1) :], skip_special_tokens=True
        )
    )


def main():
    cli = argparse.ArgumentParser(prog="python -m oac.exaone4")
    commands = cli.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("build", help="compile the selected XDNA2 kernels")
    compiler.add_argument("--emit", choices=["mlir", "xclbin"], default="xclbin")
    compiler.add_argument("-o", "--output", type=Path, default=DEFAULT_DIR)
    runner = commands.add_parser("run", help="run a local EXAONE 4.0 1.2B checkpoint")
    for command in (compiler, runner):
        command.add_argument(
            "--ffn",
            action="store_true",
            help="include gate, up and down projections on XDNA2",
        )
    runner.add_argument("--model", type=Path, required=True)
    runner.add_argument("--prompt", required=True)
    runner.add_argument(
        "--backend", choices=["etri-omnicore", "torch"], default="etri-omnicore"
    )
    runner.add_argument(
        "--layers", default="0", help="comma-separated layer IDs or all"
    )
    runner.add_argument("--max-new-tokens", type=int, default=16)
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
            build(args.output, xclbin=args.emit == "xclbin", ffn=args.ffn)
        elif args.backend == "torch" and (args.compare or args.verify_npu or args.ffn):
            cli.error(
                "--compare, --ffn and --verify-npu require --backend etri-omnicore"
            )
        else:
            run(args)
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
