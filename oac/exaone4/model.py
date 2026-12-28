"""Layer selection and module adapters for Transformers EXAONE 4.0."""

from contextlib import ExitStack, contextmanager

from torch import nn

from ..backends.etri_omnicore.design import WIDTHS
from ..backends.etri_omnicore.runtime import XDNABackend, XDNALinear


class _RMSNorm(nn.Module):
    def __init__(self, original, backend):
        super().__init__()
        self.weight = original.weight
        self.backend = backend

    def forward(self, hidden_states):
        return self.backend.rmsnorm(hidden_states, self.weight)


class _MLP(nn.Module):
    def __init__(self, original, backend):
        super().__init__()
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(original, name)
            setattr(self, name, XDNALinear(layer, backend) if backend.ffn else layer)
        self.backend = backend

    def forward(self, x):
        hidden = self.backend.swiglu(self.gate_proj(x), self.up_proj(x))
        return self.down_proj(hidden)


@contextmanager
def offload(model, backend: XDNABackend, layers=(0,)):
    """Replace post-norms, SwiGLU and optionally all three FFN projections."""
    config = model.config
    if (
        config.model_type != "exaone4"
        or config.hidden_size != WIDTHS["rmsnorm"]
        or config.intermediate_size != WIDTHS["swiglu"]
        or config.rms_norm_eps != 1e-5
        or config.hidden_act != "silu"
    ):
        raise ValueError("Expected EXAONE 4.0 1.2B with SiLU and RMSNorm eps=1e-5")
    if model.training:
        raise ValueError("Call model.eval() before offloading")
    blocks = model.model.layers
    indices = tuple(layers)
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(blocks) for i in indices)
    ):
        raise ValueError(
            f"Select distinct layer indices from 0 through {len(blocks) - 1}"
        )

    with ExitStack() as restore:
        for i in indices:
            block = blocks[i]
            for name, wrapper in (
                ("post_attention_layernorm", _RMSNorm),
                ("post_feedforward_layernorm", _RMSNorm),
                ("mlp", _MLP),
            ):
                original = getattr(block, name)
                restore.callback(setattr, block, name, original)
                setattr(block, name, wrapper(original, backend).eval())
        yield model
