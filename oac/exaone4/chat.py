"""Streaming EXAONE chat with per-turn generation and device measurements."""

import json
import sys
from contextlib import nullcontext
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from ..backends.etri_omnicore.runtime import XDNABackend
from ..backends.etri_omnicore.verify import snapshot, verify
from .model import prepare_offload


class TokenTimer:
    """Time token availability before the text streamer buffers incomplete words."""

    def __init__(self, stream=None):
        self.stream = stream
        self.prompt = True
        self.first = self.last = None

    def put(self, ids):
        # Greedy generate() sends the prompt first, then one token per callback.
        if self.prompt:
            self.prompt = False
        else:
            self.last = perf_counter()
            if self.first is None:
                self.first = self.last
        if self.stream:
            self.stream.put(ids)

    def end(self):
        if self.stream:
            self.stream.end()

    def metrics(self, count, start, end):
        elapsed = end - start
        decode = self.last - self.first if self.first is not None else 0
        return {
            "generated_tokens": count,
            "generate_ms": round(elapsed * 1000, 2),
            "ttft_ms": round((self.first - start) * 1000, 2)
            if self.first is not None
            else None,
            "tps": round(count / elapsed, 2) if elapsed > 0 else None,
            "decode_tps": round((count - 1) / decode, 2)
            if count > 1 and decode > 0
            else None,
        }


class Session:
    def __init__(self, args):
        self.args = args
        self.backend = (
            XDNABackend(args.output, ffn=args.ffn, fused=args.fused)
            if args.backend == "etri-omnicore"
            else None
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        ).eval()
        self.activate = nullcontext
        if self.backend:
            self.layers = (
                list(range(len(self.model.model.layers)))
                if args.layers == "all"
                else [int(i) for i in args.layers.split(",")]
            )
            start = perf_counter()
            self.activate = prepare_offload(self.model, self.backend, self.layers)
            self.setup_ms = round((perf_counter() - start) * 1000, 2)

    def reply(self, messages):
        args, backend = self.args, self.backend
        tokens = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        stats = {"backend": args.backend, "prompt_tokens": tokens.size(1)}
        if args.compare:
            ref = (
                self.model(tokens, logits_to_keep=1, use_cache=False)
                .logits[0, -1]
                .float()
            )
        if backend:
            calls = backend.calls.copy()
            waits = backend.submit_wait_ns.copy()
        if args.verify_npu:
            before = snapshot()

        stream = None
        if args.prompt is None:
            stream = TextStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
        timer = TokenTimer(stream)
        with self.activate():
            start = perf_counter()
            result = self.model.generate(
                tokens,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=args.compare,
                streamer=timer,
            )
            end = perf_counter()
        ids = result.sequences[0, tokens.size(1) :]
        stats.update(timer.metrics(ids.numel(), start, end))
        if backend:
            counts = {op: total - calls[op] for op, total in backend.calls.items()}
            if not all(counts.values()):
                raise RuntimeError(f"Some NPU operators were not dispatched: {counts}")
            if args.verify_npu:
                stats["xrt_smi"] = verify(before, snapshot(), sum(counts.values()))
            stats.update(
                execution="cpu+xdna2",
                ffn_projections="xdna2" if backend.ffn else "cpu",
                fused=backend.fused,
                layers=self.layers,
                npu_calls=counts,
                offload_setup_ms=self.setup_ms,
                xrt_submit_wait_ms={
                    op: round((ns - waits[op]) / 1e6, 3)
                    for op, ns in backend.submit_wait_ns.items()
                },
            )
            self.setup_ms = 0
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
        answer = self.tokenizer.decode(ids, skip_special_tokens=True)
        if stream is None:
            print(answer, flush=True)
        if args.verbose:
            print(json.dumps(stats), file=sys.stderr, flush=True)
        return answer


def chat(reply):
    messages = []
    while True:
        try:
            prompt = input("나> ").strip()
        except EOFError:
            print()
            return
        if prompt in ("/exit", "/quit"):
            return
        if prompt == "/reset":
            messages.clear()
            continue
        if not prompt:
            continue
        messages.append({"role": "user", "content": prompt})
        print("EXAONE> ", end="", flush=True)
        answer = reply(messages)
        messages.append({"role": "assistant", "content": answer})


@torch.inference_mode()
def run(args):
    session = Session(args)
    if args.prompt is None:
        chat(session.reply)
    else:
        session.reply([{"role": "user", "content": args.prompt}])
