import importlib.util
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oac.backends.etri_omnicore.design import build, generate_mlir

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ExaoneDesignTests(unittest.TestCase):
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
            offload(model, object(), [1]),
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
        build(Path(tmp.name), xclbin=True)
        cls.backend = XDNABackend(Path(tmp.name))

    def test_kernels(self):
        import torch

        generator = torch.Generator().manual_seed(4)

        def sample(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

        with torch.inference_mode():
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
