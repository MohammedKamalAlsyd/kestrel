"""Feed-forward network blocks and registry for Kestrel."""

from kestrel.models.ffn.dense import SwiGLUFFN
from kestrel.models.ffn.moe import MoESwiGLUFFN

FFN_REGISTRY = {
    "swiglu": SwiGLUFFN,
    "moe_swiglu": MoESwiGLUFFN,
}

__all__ = [
    "FFN_REGISTRY",
    "MoESwiGLUFFN",
    "SwiGLUFFN",
]
