"""Layer selection and module adapters for Transformers EXAONE 4.0."""

from contextlib import ExitStack, contextmanager

from torch import nn

from ..backends.etri_omnicore.design import WIDTHS
from ..backends.etri_omnicore.runtime import XDNABackend, XDNALinear, pack_layer


class _FusedLayer(nn.Module):
    """Keep Transformers attention and KV cache, fuse the rest of the layer."""

    def __init__(self, original, backend):
        super().__init__()
        self.self_attn = original.self_attn
        self.backend = backend
        self.packed = pack_layer(original)

    def forward(self, hidden_states, **kwargs):
        attention, _ = self.self_attn(hidden_states=hidden_states, **kwargs)
        return self.backend.post_attention(attention, hidden_states, self.packed)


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


def prepare_offload(model, backend: XDNABackend, layers=(0,)):
    """Stage the weights once. Leave the original CPU model available between turns."""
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

    replacements = []
    for i in indices:
        block = blocks[i]
        if backend.fused:
            replacements.append((blocks, str(i), _FusedLayer(block, backend).eval()))
            continue
        for name, wrapper in (
            ("post_attention_layernorm", _RMSNorm),
            ("post_feedforward_layernorm", _RMSNorm),
            ("mlp", _MLP),
        ):
            original = getattr(block, name)
            replacements.append((block, name, wrapper(original, backend).eval()))

    @contextmanager
    def activate():
        with ExitStack() as restore:
            for block, name, module in replacements:
                restore.callback(setattr, block, name, getattr(block, name))
                setattr(block, name, module)
            yield model

    return activate


def offload(model, backend: XDNABackend, layers=(0,)):
    """Temporarily replace selected layers for one inference context."""
    return prepare_offload(model, backend, layers)()
