"""
Multimodal processing components for cross-modal audio generation.
"""

from .encoder import MultimodalEncoder
from .attention import CrossModalAttention

__all__ = ["MultimodalEncoder", "CrossModalAttention"]

