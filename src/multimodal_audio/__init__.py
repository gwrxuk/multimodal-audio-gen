"""
Multimodal Generative-AI Models for Audio
==========================================

A research framework for multimodal audio generation developed at
Télécom Paris, Institut Polytechnique de Paris.

Part of the ADASP/Audio research group and S2A team.
"""

__version__ = "0.1.0"
__author__ = "ADASP/Audio Research Group"

from .models import AudioDiffusion, TextToAudio, AudioStyleTransfer
from .processors import AudioProcessor, SpectrogramConverter
from .multimodal import MultimodalEncoder, CrossModalAttention

__all__ = [
    "AudioDiffusion",
    "TextToAudio", 
    "AudioStyleTransfer",
    "AudioProcessor",
    "SpectrogramConverter",
    "MultimodalEncoder",
    "CrossModalAttention",
]

