import importlib.util
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oac.backends.etri_omnicore.design import build, generate_mlir, projection_mlir
from oac.backends.etri_omnicore.fused import fused_mlir
from oac.backends.etri_omnicore.verify import process_counts, snapshot, verify


class VerificationTests(unittest.TestCase):
    def test_count_only_current_pid_across_contexts(self):
        def report(contexts):
            partitions = [{"hw_contexts": contexts}] if contexts else ""
            return {"devices": [{"aie_partitions": {"partitions": partitions}}]}

        def context(pid, count):
            return {
                "pid": str(pid),
                "command_submissions": str(count),
                "command_completions": str(count),
                "errors": "0",
            }

        empty = process_counts(report([]), 44)
        self.assertEqual(empty, {"submitted": 0, "completed": 0, "errors": 0})
        before = process_counts(report([context(44, 2)]), 44)
        after = process_counts(
            report([context(44, 5), context(45, 3), context(44, 1)]), 44
        )
        self.assertEqual(verify(before, after, 4)["completed"], 4)
        with self.assertRaises(RuntimeError):
            verify(empty, empty, 0)
        with self.assertRaises(RuntimeError):
            verify(before, after, 5)
        with self.assertRaises(RuntimeError):
            verify(before, dict(after, errors=1), 4)


HAS_TORCH = importlib.util.find_spec("torch") is not None


class ExaoneDesignTests(unittest.TestCase):
    def test_fused_dataflow(self):
        ir = fused_mlir()
        self.assertEqual(ir.count("aie.core("), 32)
        self.assertEqual(ir.count("aie.runtime_sequence"), 1)
        self.assertEqual(ir.count("aie.objectfifo @w"), 8)
        for fn in ("prepare", "gate_up", "activate_block", "project_down", "finish"):
            self.assertEqual(ir.count(f"func.call @{fn}("), 32)
        self.assertIn("memref<25198592xbf16>", ir)

    def test_projection_layout(self):
        for k, n in [(2048, 4096), (4096, 2048)]:
            with self.subTest(k=k):
                ir = projection_mlir(f"gemv_{k}")
                self.assertEqual(ir.count(f"func.call @gemv_{k}("), 8)
                self.assertIn(f"memref<{k * n}xbf16>", ir)
                self.assertIn(f"memref<{n // 8}xbf16>", ir)

    def test_bf16_core_and_dma_widths(self):
        for op, width in [("rmsnorm", 2048), ("swiglu", 4096)]:
            with self.subTest(op=op):
                ir = generate_mlir(op)
                self.assertIn("aie.device(npu2_1col)", ir)
                self.assertIn(f"func.call @{op}", ir)
                self.assertIn(f'link_with = "{op}.o"', ir)
                self.assertIn(f"memref<{width}xbf16>", ir)
                self.assertIn("aie.objectfifo<memref<2048xbf16>>", ir)


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class ExaoneAdapterTests(unittest.TestCase):
    def test_selection_and_restoration_on_error(self):
        from types import SimpleNamespace

        from torch import nn

        from oac.exaone4.model import offload

        def block():
            return SimpleNamespace(
                post_attention_layernorm=nn.LayerNorm(2048),
                post_feedforward_layernorm=nn.LayerNorm(2048),
                mlp=SimpleNamespace(
                    gate_proj=nn.Identity(),
                    up_proj=nn.Identity(),
                    down_proj=nn.Identity(),
                ),
            )

        layers = [block(), block()]
        config = SimpleNamespace(
            model_type="exaone4",
            hidden_size=2048,
            intermediate_size=4096,
            rms_norm_eps=1e-5,
            hidden_act="silu",
        )
        model = SimpleNamespace(
            config=config, training=False, model=SimpleNamespace(layers=layers)
        )
        originals = [vars(layer).copy() for layer in layers]
        with (
            self.assertRaisesRegex(RuntimeError, "interrupt"),
            offload(model, SimpleNamespace(ffn=False, fused=False), [1]),
        ):
            self.assertEqual(vars(layers[0]), originals[0])
            for name, module in originals[1].items():
                self.assertIsNot(getattr(layers[1], name), module)
            raise RuntimeError("interrupt")
        for indices in [[], [1, 1], [-1], [0, 2]]:
            with self.assertRaises(ValueError), offload(model, object(), indices):
                self.fail("invalid layer selection")
        self.assertEqual([vars(layer) for layer in layers], originals)


@unittest.skipUnless(
    os.getenv("OAC_TEST_NPU") == "1" and HAS_TORCH,
    "requires EXAONE dependencies and NPU2",
)
class ExaoneNPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from oac.backends.etri_omnicore.runtime import XDNABackend

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        build(Path(tmp.name), xclbin=True, ffn=True)
        cls.backend = XDNABackend(Path(tmp.name), ffn=True)
        build(Path(tmp.name), xclbin=True, fused=True)
        cls.fused = XDNABackend(Path(tmp.name), fused=True)

    def test_fused_matches_separate_kernels(self):
        from types import SimpleNamespace

        import torch

        from oac.backends.etri_omnicore.runtime import XDNALinear, pack_layer

        def projection(k, n):
            return torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)

        def scale():
            return SimpleNamespace(weight=torch.randn(2048, dtype=torch.bfloat16))

        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            mlp = SimpleNamespace(
                gate_proj=projection(2048, 4096),
                up_proj=projection(2048, 4096),
                down_proj=projection(4096, 2048),
            )
            block = SimpleNamespace(
                post_attention_layernorm=scale(),
                post_feedforward_layernorm=scale(),
                mlp=mlp,
            )
            packed = pack_layer(block)
            gate = XDNALinear(mlp.gate_proj, self.backend)
            up = XDNALinear(mlp.up_proj, self.backend)
            down = XDNALinear(mlp.down_proj, self.backend)
            before = snapshot()
            handle = None
            for rows in (7, 1, 4):
                x = torch.randn(1, rows, 2048, dtype=torch.bfloat16)
                skip = torch.randn_like(x)
                z = skip + self.backend.rmsnorm(
                    x, block.post_attention_layernorm.weight
                )
                d = down(self.backend.swiglu(gate(z), up(z)))
                expected = z + self.backend.rmsnorm(
                    d, block.post_feedforward_layernorm.weight
                )
                actual = self.fused.post_attention(x, skip, packed)
                self.assertTrue(torch.equal(expected, actual))
                if handle is not None:
                    self.assertIs(self.fused._fused_handle, handle)
                handle = self.fused._fused_handle
            verify(before, snapshot(), 6 * 12 + 4)
            with self.assertRaises(ValueError):
                self.fused.post_attention(x, skip.float(), packed)
            with self.assertRaises(ValueError):
                self.fused.post_attention(x, skip[:, 0], packed)

    def test_projections(self):
        import torch

        from oac.backends.etri_omnicore.runtime import XDNALinear

        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            before = snapshot()
            for k, n in [(2048, 4096), (4096, 2048)]:
                layer = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
                projection = XDNALinear(layer, self.backend)
                for rows in (3, 1):
                    x = torch.randn(1, rows, k, dtype=torch.bfloat16)
                    expected = layer(x).float()
                    actual = projection(x).float()
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertLess((actual - expected).norm() / expected.norm(), 0.01)
            verify(before, snapshot(), 8)

    def test_kernels(self):
        import torch

        generator = torch.Generator().manual_seed(4)

        def sample(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

        with torch.inference_mode():
            before = snapshot()
            x = sample(2, 3, 2048)
            x[0, 0].zero_()
            weight = sample(2048)
            normalized = x.float() * torch.rsqrt(
                x.float().square().mean(-1, True) + 1e-5
            )
            expected = normalized.bfloat16() * weight
            actual = self.backend.rmsnorm(x, weight)
            self.assertEqual(actual.shape, x.shape)
            self.assertTrue(torch.equal(actual[0, 0], expected[0, 0]))
            self.assertLess(
                (actual - expected).float().norm() / expected.float().norm(), 0.015
            )

            gate = sample(2, 4096)
            up = sample(2, 4096)
            expected = torch.nn.functional.silu(gate) * up
            actual = self.backend.swiglu(gate, up)
            self.assertLess(
                (actual - expected).float().norm() / expected.float().norm(), 0.02
            )
            with self.assertRaises(ValueError):
                self.backend.swiglu(gate, up[0])
            with self.assertRaises(ValueError):
                self.backend.rmsnorm(x.float(), weight)
            verify(before, snapshot(), 8)

    @unittest.skipUnless(
        os.getenv("EXAONE4_MODEL"), "set EXAONE4_MODEL to a local checkpoint"
    )
    def test_checkpoint(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from oac.exaone4.model import offload

        path = os.environ["EXAONE4_MODEL"]
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        ).eval()
        tokens = tokenizer("대한민국의 수도는", return_tensors="pt").input_ids
        before = self.backend.calls.copy()
        hw = snapshot()
        with torch.inference_mode():
            ref = model(tokens, use_cache=False, logits_to_keep=1).logits.float()
            with offload(model, self.backend, layers=[0]):
                out = model(tokens, use_cache=False, logits_to_keep=1).logits.float()
        self.assertGreater(torch.cosine_similarity(ref, out, dim=-1).item(), 0.998)
        self.assertEqual(
            self.backend.calls["rmsnorm"] - before["rmsnorm"], 2 * tokens.numel()
        )
        self.assertEqual(
            self.backend.calls["swiglu"] - before["swiglu"], tokens.numel()
        )
        self.assertEqual(
            self.backend.calls["gemv_2048"] - before["gemv_2048"], 2 * tokens.numel()
        )
        self.assertEqual(
            self.backend.calls["gemv_4096"] - before["gemv_4096"], tokens.numel()
        )
        verify(hw, snapshot(), 6 * tokens.numel())

        from oac.exaone4.model import prepare_offload

        with torch.inference_mode():
            original = list(model.model.layers)
            activate = prepare_offload(model, self.fused, range(len(original)))
            hw = snapshot()
            with activate():
                fused = model(tokens, use_cache=False, logits_to_keep=1).logits.float()
            self.assertEqual(list(model.model.layers), original)
            self.assertGreater(
                torch.cosine_similarity(ref, fused, dim=-1).item(), 0.995
            )
            self.assertEqual(fused.argmax().item(), ref.argmax().item())
            verify(hw, snapshot(), len(original) * ((tokens.numel() + 3) // 4))
