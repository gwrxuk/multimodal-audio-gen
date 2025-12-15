"""
Multimodal Encoder for Audio-Text-Image Understanding.

Unified encoder architecture for processing and aligning
representations across audio, text, and visual modalities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass


@dataclass
class MultimodalConfig:
    """Configuration for multimodal encoder."""
    audio_dim: int = 512
    text_dim: int = 768
    image_dim: int = 512
    shared_dim: int = 512
    num_projection_layers: int = 2
    dropout: float = 0.1
    temperature: float = 0.07


class ModalityEncoder(nn.Module):
    """Base encoder for individual modalities."""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            current_dim = output_dim
        
        # Final projection without activation
        layers.append(nn.Linear(current_dim, output_dim))
        layers.append(nn.LayerNorm(output_dim))
        
        self.projection = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class AudioEncoder(nn.Module):
    """
    Audio encoder with convolutional feature extraction.
    
    Processes raw audio or spectrogram inputs into
    fixed-dimensional embeddings.
    """
    
    def __init__(
        self,
        input_type: str = "waveform",
        sample_rate: int = 22050,
        output_dim: int = 512,
        hidden_dim: int = 256
    ):
        super().__init__()
        self.input_type = input_type
        self.sample_rate = sample_rate
        self.output_dim = output_dim
        
        if input_type == "waveform":
            # Raw waveform encoder
            self.encoder = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=10, stride=5, padding=2),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Conv1d(64, 128, kernel_size=8, stride=4, padding=2),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Conv1d(256, hidden_dim, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
        else:
            # Spectrogram encoder
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            hidden_dim = 256 * 4 * 4
        
        # Temporal aggregation
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
        # Final projection
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode audio input.
        
        Args:
            x: Audio input (batch, 1, samples) for waveform or
               (batch, 1, freq, time) for spectrogram
        Returns:
            Audio embedding (batch, output_dim)
        """
        if self.input_type == "waveform":
            h = self.encoder(x)  # (batch, hidden_dim, time)
            h = self.temporal_pool(h).squeeze(-1)  # (batch, hidden_dim)
        else:
            h = self.encoder(x)  # (batch, 256, 4, 4)
            h = h.view(h.size(0), -1)  # (batch, 256*4*4)
        
        return self.projection(h)


class TextEncoderWrapper(nn.Module):
    """
    Wrapper for pre-trained text encoders.
    
    Supports various backbone models and projects
    to shared multimodal space.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        output_dim: int = 512,
        freeze_backbone: bool = True
    ):
        super().__init__()
        self.model_name = model_name
        self.output_dim = output_dim
        self.freeze_backbone = freeze_backbone
        
        # Will be initialized lazily
        self._encoder = None
        self._tokenizer = None
        
        # Projection layer (initialized after backbone loads)
        self.projection = None
    
    def _load_backbone(self):
        """Lazy load the text encoder."""
        if self._encoder is not None:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
            input_dim = self._encoder.get_sentence_embedding_dimension()
            
            if self.freeze_backbone:
                for param in self._encoder.parameters():
                    param.requires_grad = False
            
        except ImportError:
            # Fallback to simple embedding
            print("Warning: sentence-transformers not available, using random projection")
            input_dim = 768
            self._encoder = "mock"
        
        self.projection = ModalityEncoder(input_dim, self.output_dim)
    
    def forward(
        self,
        text: Optional[Union[str, List[str]]] = None,
        embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode text input.
        
        Args:
            text: Text string(s) to encode
            embeddings: Pre-computed text embeddings
        Returns:
            Text embedding (batch, output_dim)
        """
        self._load_backbone()
        
        if embeddings is not None:
            return self.projection(embeddings)
        
        if text is None:
            raise ValueError("Either text or embeddings must be provided")
        
        if isinstance(text, str):
            text = [text]
        
        if self._encoder == "mock":
            # Return random embeddings for testing
            batch_size = len(text)
            embeddings = torch.randn(batch_size, 768)
        else:
            embeddings = self._encoder.encode(
                text,
                convert_to_tensor=True,
                show_progress_bar=False
            )
        
        return self.projection(embeddings)


class ImageEncoderWrapper(nn.Module):
    """
    Wrapper for pre-trained image encoders (CLIP, etc.).
    
    Extracts visual features and projects to shared space.
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        output_dim: int = 512,
        freeze_backbone: bool = True
    ):
        super().__init__()
        self.model_name = model_name
        self.output_dim = output_dim
        self.freeze_backbone = freeze_backbone
        
        self._encoder = None
        self._processor = None
        self.projection = None
    
    def _load_backbone(self):
        """Lazy load the image encoder."""
        if self._encoder is not None:
            return
        
        try:
            from transformers import CLIPVisionModel, CLIPImageProcessor
            self._encoder = CLIPVisionModel.from_pretrained(self.model_name)
            self._processor = CLIPImageProcessor.from_pretrained(self.model_name)
            input_dim = self._encoder.config.hidden_size
            
            if self.freeze_backbone:
                for param in self._encoder.parameters():
                    param.requires_grad = False
        except ImportError:
            print("Warning: transformers not available, using mock encoder")
            input_dim = 768
            self._encoder = "mock"
        
        self.projection = ModalityEncoder(input_dim, self.output_dim)
    
    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode image input.
        
        Args:
            images: Image tensor (batch, 3, H, W)
            embeddings: Pre-computed image embeddings
        Returns:
            Image embedding (batch, output_dim)
        """
        self._load_backbone()
        
        if embeddings is not None:
            return self.projection(embeddings)
        
        if images is None:
            raise ValueError("Either images or embeddings must be provided")
        
        if self._encoder == "mock":
            batch_size = images.shape[0]
            embeddings = torch.randn(batch_size, 768, device=images.device)
        else:
            outputs = self._encoder(pixel_values=images)
            embeddings = outputs.pooler_output
        
        return self.projection(embeddings)


class MultimodalEncoder(nn.Module):
    """
    Unified Multimodal Encoder.
    
    Encodes audio, text, and image inputs into a shared
    embedding space for cross-modal understanding and retrieval.
    
    Supports:
    - Audio-text alignment (audio captioning, text-to-audio)
    - Audio-image alignment (soundscape visualization)
    - Cross-modal retrieval
    - Joint multimodal representations
    """
    
    def __init__(self, config: Optional[MultimodalConfig] = None):
        super().__init__()
        self.config = config or MultimodalConfig()
        
        # Modality-specific encoders
        self.audio_encoder = AudioEncoder(
            input_type="waveform",
            output_dim=self.config.shared_dim
        )
        
        self.text_encoder = TextEncoderWrapper(
            output_dim=self.config.shared_dim
        )
        
        self.image_encoder = ImageEncoderWrapper(
            output_dim=self.config.shared_dim
        )
        
        # Temperature parameter for contrastive learning
        self.logit_scale = nn.Parameter(
            torch.ones([]) * torch.log(torch.tensor(1 / self.config.temperature))
        )
    
    def encode_audio(
        self,
        audio: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """Encode audio to shared space."""
        embeddings = self.audio_encoder(audio)
        if normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings
    
    def encode_text(
        self,
        text: Union[str, List[str]],
        normalize: bool = True
    ) -> torch.Tensor:
        """Encode text to shared space."""
        embeddings = self.text_encoder(text=text)
        if normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings
    
    def encode_image(
        self,
        images: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """Encode images to shared space."""
        embeddings = self.image_encoder(images=images)
        if normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings
    
    def compute_similarity(
        self,
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute similarity matrix between two sets of embeddings."""
        logit_scale = self.logit_scale.exp()
        similarity = logit_scale * torch.matmul(embeddings_a, embeddings_b.T)
        return similarity
    
    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        text: Optional[Union[str, List[str]]] = None,
        images: Optional[torch.Tensor] = None,
        return_loss: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for multimodal encoding.
        
        Args:
            audio: Audio tensor
            text: Text string(s)
            images: Image tensor
            return_loss: Whether to compute contrastive loss
            
        Returns:
            Dictionary containing embeddings and optionally loss
        """
        outputs = {}
        
        # Encode available modalities
        if audio is not None:
            outputs["audio_embeddings"] = self.encode_audio(audio)
        
        if text is not None:
            outputs["text_embeddings"] = self.encode_text(text)
        
        if images is not None:
            outputs["image_embeddings"] = self.encode_image(images)
        
        # Compute contrastive loss if requested
        if return_loss:
            loss = 0.0
            num_pairs = 0
            
            # Audio-text loss
            if "audio_embeddings" in outputs and "text_embeddings" in outputs:
                audio_emb = outputs["audio_embeddings"]
                text_emb = outputs["text_embeddings"]
                similarity = self.compute_similarity(audio_emb, text_emb)
                
                labels = torch.arange(similarity.size(0), device=similarity.device)
                loss_at = F.cross_entropy(similarity, labels)
                loss_ta = F.cross_entropy(similarity.T, labels)
                loss = loss + (loss_at + loss_ta) / 2
                num_pairs += 1
            
            # Audio-image loss
            if "audio_embeddings" in outputs and "image_embeddings" in outputs:
                audio_emb = outputs["audio_embeddings"]
                image_emb = outputs["image_embeddings"]
                similarity = self.compute_similarity(audio_emb, image_emb)
                
                labels = torch.arange(similarity.size(0), device=similarity.device)
                loss_ai = F.cross_entropy(similarity, labels)
                loss_ia = F.cross_entropy(similarity.T, labels)
                loss = loss + (loss_ai + loss_ia) / 2
                num_pairs += 1
            
            if num_pairs > 0:
                outputs["loss"] = loss / num_pairs
        
        return outputs
    
    @torch.no_grad()
    def retrieve(
        self,
        query: Union[torch.Tensor, str, List[str]],
        query_modality: str,
        candidates: torch.Tensor,
        candidate_modality: str,
        top_k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve most similar items from candidates.
        
        Args:
            query: Query input
            query_modality: Type of query ("audio", "text", "image")
            candidates: Candidate embeddings or inputs
            candidate_modality: Type of candidates
            top_k: Number of results to return
            
        Returns:
            Tuple of (indices, scores) for top-k matches
        """
        # Encode query
        if query_modality == "audio":
            query_emb = self.encode_audio(query)
        elif query_modality == "text":
            query_emb = self.encode_text(query)
        elif query_modality == "image":
            query_emb = self.encode_image(query)
        else:
            raise ValueError(f"Unknown query modality: {query_modality}")
        
        # Encode candidates if not already embeddings
        if candidates.dim() == 2 and candidates.shape[-1] == self.config.shared_dim:
            candidate_emb = candidates
        else:
            if candidate_modality == "audio":
                candidate_emb = self.encode_audio(candidates)
            elif candidate_modality == "text":
                candidate_emb = self.encode_text(candidates)
            elif candidate_modality == "image":
                candidate_emb = self.encode_image(candidates)
            else:
                raise ValueError(f"Unknown candidate modality: {candidate_modality}")
        
        # Compute similarity
        similarity = self.compute_similarity(query_emb, candidate_emb)
        
        # Get top-k
        scores, indices = similarity.topk(top_k, dim=-1)
        
        return indices, scores


if __name__ == "__main__":
    # Test multimodal encoder
    config = MultimodalConfig()
    encoder = MultimodalEncoder(config)
    
    # Create dummy inputs
    audio = torch.randn(4, 1, 22050 * 2)  # 2 seconds
    text = ["A dog barking", "Music playing", "Rain falling", "People talking"]
    images = torch.randn(4, 3, 224, 224)
    
    # Test encoding
    audio_emb = encoder.encode_audio(audio)
    print(f"Audio embedding shape: {audio_emb.shape}")
    
    text_emb = encoder.encode_text(text)
    print(f"Text embedding shape: {text_emb.shape}")
    
    # Test full forward with loss
    outputs = encoder(audio=audio, text=text, return_loss=True)
    print(f"Contrastive loss: {outputs['loss'].item():.4f}")
    
    # Test similarity
    similarity = encoder.compute_similarity(audio_emb, text_emb)
    print(f"Similarity matrix shape: {similarity.shape}")

