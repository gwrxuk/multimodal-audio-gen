"""
Text-to-Audio Generation Model.

Combines language models with audio diffusion for
text-conditioned audio synthesis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Any, Union
from dataclasses import dataclass

from .diffusion import AudioDiffusion


@dataclass
class TextToAudioConfig:
    """Configuration for Text-to-Audio model."""
    sample_rate: int = 22050
    audio_length: float = 10.0
    latent_dim: int = 64
    model_channels: int = 128
    num_diffusion_steps: int = 1000
    text_encoder_name: str = "t5-base"
    text_embed_dim: int = 768
    cross_attention_dim: int = 512
    num_inference_steps: int = 50
    guidance_scale: float = 3.5


class TextEncoder(nn.Module):
    """
    Text encoder using pre-trained language models.
    
    Supports various backbone models for text understanding,
    projecting text embeddings to the audio latent space.
    """
    
    def __init__(
        self,
        model_name: str = "t5-base",
        embed_dim: int = 768,
        output_dim: int = 512,
        max_length: int = 256
    ):
        super().__init__()
        self.model_name = model_name
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        self.max_length = max_length
        
        # Projection layers
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, output_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        # Learnable query tokens for pooling
        self.num_queries = 8
        self.query_tokens = nn.Parameter(torch.randn(1, self.num_queries, embed_dim) * 0.02)
        
        # Cross-attention for query-based pooling
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        self._tokenizer = None
        self._model = None
    
    def _load_backbone(self):
        """Lazy loading of the text encoder backbone."""
        if self._model is None:
            try:
                from transformers import AutoTokenizer, AutoModel
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)
                self._model.eval()
                for param in self._model.parameters():
                    param.requires_grad = False
            except ImportError:
                print("Warning: transformers not available, using random embeddings")
                self._model = "mock"
    
    def forward(
        self,
        text: Optional[Union[str, List[str]]] = None,
        text_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode text to conditioning embeddings.
        
        Args:
            text: Input text string(s)
            text_embeddings: Pre-computed text embeddings
            
        Returns:
            Conditioning tensor of shape (batch, output_dim)
        """
        if text_embeddings is not None:
            # Use provided embeddings
            hidden_states = text_embeddings
        elif text is not None:
            self._load_backbone()
            
            if isinstance(text, str):
                text = [text]
            
            if self._model == "mock":
                # Return random embeddings for testing
                batch_size = len(text)
                hidden_states = torch.randn(batch_size, self.max_length, self.embed_dim)
            else:
                # Tokenize and encode
                inputs = self._tokenizer(
                    text,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )
                
                with torch.no_grad():
                    outputs = self._model(**inputs)
                    hidden_states = outputs.last_hidden_state
        else:
            raise ValueError("Either text or text_embeddings must be provided")
        
        # Query-based pooling
        batch_size = hidden_states.shape[0]
        queries = self.query_tokens.expand(batch_size, -1, -1)
        
        pooled, _ = self.cross_attn(queries, hidden_states, hidden_states)
        
        # Global pooling and projection
        pooled = pooled.mean(dim=1)  # (batch, embed_dim)
        output = self.proj(pooled)  # (batch, output_dim)
        
        return output


class TemporalTransformer(nn.Module):
    """Transformer for temporal modeling in audio generation."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=dim * ff_mult,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return self.norm(x)


class TextToAudio(nn.Module):
    """
    Text-to-Audio Generation Model.
    
    Generates audio from text descriptions using a combination of:
    - Pre-trained text encoders for semantic understanding
    - Latent diffusion for high-quality audio synthesis
    - Cross-modal attention for text-audio alignment
    
    Supports various audio types: music, speech, environmental sounds.
    """
    
    def __init__(self, config: Optional[TextToAudioConfig] = None):
        super().__init__()
        self.config = config or TextToAudioConfig()
        
        # Text encoder
        self.text_encoder = TextEncoder(
            model_name=self.config.text_encoder_name,
            embed_dim=self.config.text_embed_dim,
            output_dim=self.config.cross_attention_dim
        )
        
        # Audio diffusion backbone
        self.audio_diffusion = AudioDiffusion(
            sample_rate=self.config.sample_rate,
            latent_dim=self.config.latent_dim,
            model_channels=self.config.model_channels,
            num_diffusion_steps=self.config.num_diffusion_steps,
            cond_dim=self.config.cross_attention_dim
        )
        
        # Duration predictor
        self.duration_predictor = nn.Sequential(
            nn.Linear(self.config.cross_attention_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Softplus()  # Ensure positive duration
        )
    
    def encode_text(
        self,
        text: Union[str, List[str]],
        return_dict: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode text to conditioning embeddings."""
        embeddings = self.text_encoder(text=text)
        
        if return_dict:
            # Predict duration from text
            predicted_duration = self.duration_predictor(embeddings)
            return {
                "embeddings": embeddings,
                "predicted_duration": predicted_duration
            }
        return embeddings
    
    def forward(
        self,
        audio: torch.Tensor,
        text: Optional[Union[str, List[str]]] = None,
        text_embeddings: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            audio: Input audio tensor (batch, 1, samples)
            text: Input text descriptions
            text_embeddings: Pre-computed text embeddings
            
        Returns:
            Dictionary containing loss and intermediate outputs
        """
        # Encode text
        if text_embeddings is None:
            if text is None:
                raise ValueError("Either text or text_embeddings must be provided")
            text_embeddings = self.text_encoder(text=text)
        
        # Forward through diffusion
        output = self.audio_diffusion(audio, cond=text_embeddings)
        
        return output
    
    @torch.no_grad()
    def generate(
        self,
        text: Union[str, List[str]],
        duration: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        device: str = "cuda"
    ) -> torch.Tensor:
        """
        Generate audio from text description.
        
        Args:
            text: Text description of the desired audio
            duration: Audio duration in seconds (auto-predicted if None)
            guidance_scale: Classifier-free guidance scale
            num_inference_steps: Number of diffusion steps
            seed: Random seed for reproducibility
            device: Device to generate on
            
        Returns:
            Generated audio tensor (batch, 1, samples)
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        guidance_scale = guidance_scale or self.config.guidance_scale
        
        # Encode text
        if isinstance(text, str):
            text = [text]
        batch_size = len(text)
        
        text_output = self.encode_text(text, return_dict=True)
        text_embeddings = text_output["embeddings"].to(device)
        
        # Determine duration
        if duration is None:
            duration = text_output["predicted_duration"].mean().item()
            duration = max(1.0, min(duration, self.config.audio_length))
        
        # Generate audio
        audio = self.audio_diffusion.sample(
            batch_size=batch_size,
            duration=duration,
            cond=text_embeddings,
            guidance_scale=guidance_scale,
            device=device
        )
        
        return audio
    
    def save_pretrained(self, save_path: str):
        """Save model to disk."""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save config
        import json
        config_dict = {k: v for k, v in self.config.__dict__.items()}
        with open(os.path.join(save_path, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)
        
        # Save weights
        torch.save(self.state_dict(), os.path.join(save_path, "model.pt"))
    
    @classmethod
    def from_pretrained(cls, load_path: str, device: str = "cpu") -> "TextToAudio":
        """Load model from disk."""
        import os
        import json
        
        # Load config
        with open(os.path.join(load_path, "config.json"), "r") as f:
            config_dict = json.load(f)
        config = TextToAudioConfig(**config_dict)
        
        # Create model and load weights
        model = cls(config)
        model.load_state_dict(torch.load(os.path.join(load_path, "model.pt"), map_location=device))
        
        return model


class AudioCaptioner(nn.Module):
    """
    Audio-to-Text captioning model.
    
    Generates natural language descriptions of audio content,
    useful for audio understanding and retrieval.
    """
    
    def __init__(
        self,
        audio_encoder_dim: int = 512,
        text_decoder_name: str = "gpt2",
        max_caption_length: int = 128
    ):
        super().__init__()
        self.audio_encoder_dim = audio_encoder_dim
        self.max_caption_length = max_caption_length
        
        # Audio encoder
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=4, padding=3),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=4, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, audio_encoder_dim, kernel_size=3, stride=2, padding=1),
        )
        
        # Temporal pooling
        self.temporal_pool = nn.AdaptiveAvgPool1d(16)
        
        # Project to decoder dimension
        self.decoder_proj = nn.Linear(audio_encoder_dim, 768)  # GPT-2 hidden size
    
    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Encode audio to feature sequence."""
        features = self.audio_encoder(audio)
        features = self.temporal_pool(features)
        features = features.transpose(1, 2)  # (batch, seq, channels)
        features = self.decoder_proj(features)
        return features
    
    def forward(
        self,
        audio: torch.Tensor,
        captions: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """Training forward pass."""
        audio_features = self.encode_audio(audio)
        
        # In practice, this would feed into a text decoder
        # For now, return encoded features
        return {"audio_features": audio_features}


if __name__ == "__main__":
    # Test Text-to-Audio
    model = TextToAudio()
    
    # Test encoding
    text = ["A dog barking in the distance", "Soft piano music playing"]
    embeddings = model.encode_text(text)
    print(f"Text embeddings shape: {embeddings.shape}")
    
    # Test training forward
    audio = torch.randn(2, 1, 22050 * 4)
    output = model(audio, text=text)
    print(f"Training loss: {output['loss'].item():.4f}")
    
    # Test generation (CPU)
    generated = model.generate("Birds singing in a forest", duration=2.0, device="cpu")
    print(f"Generated audio shape: {generated.shape}")

