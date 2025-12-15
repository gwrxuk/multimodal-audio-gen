"""
Cross-Modal Attention Mechanisms.

Attention-based fusion and alignment between different modalities
for multimodal audio generation and understanding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for fusing information between modalities.
    
    Allows one modality to attend to another, enabling
    fine-grained cross-modal alignment and information transfer.
    """
    
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()
        value_dim = value_dim or key_dim
        output_dim = output_dim or query_dim
        
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"
        
        # Projections
        self.q_proj = nn.Linear(query_dim, output_dim, bias=bias)
        self.k_proj = nn.Linear(key_dim, output_dim, bias=bias)
        self.v_proj = nn.Linear(value_dim, output_dim, bias=bias)
        self.out_proj = nn.Linear(output_dim, output_dim, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
        
        # Layer norms for stability
        self.q_norm = nn.LayerNorm(output_dim)
        self.k_norm = nn.LayerNorm(output_dim)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply cross-modal attention.
        
        Args:
            query: Query tensor (batch, query_len, query_dim)
            key: Key tensor (batch, key_len, key_dim)
            value: Value tensor (batch, key_len, value_dim), defaults to key
            attention_mask: Optional mask (batch, query_len, key_len)
            return_attention: Whether to return attention weights
            
        Returns:
            Tuple of (output, attention_weights)
        """
        if value is None:
            value = key
        
        batch_size, query_len, _ = query.shape
        key_len = key.shape[1]
        
        # Project to queries, keys, values
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # Normalize
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply mask if provided
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(
                attention_mask.unsqueeze(1) == 0,
                float('-inf')
            )
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, query_len, -1)
        output = self.out_proj(output)
        
        if return_attention:
            return output, attn_weights
        return output, None


class GatedCrossModalFusion(nn.Module):
    """
    Gated cross-modal fusion mechanism.
    
    Uses learned gates to control information flow
    between modalities, allowing adaptive fusion.
    """
    
    def __init__(
        self,
        dim_a: int,
        dim_b: int,
        hidden_dim: Optional[int] = None,
        output_dim: Optional[int] = None
    ):
        super().__init__()
        hidden_dim = hidden_dim or max(dim_a, dim_b)
        output_dim = output_dim or hidden_dim
        
        # Project both modalities to same dimension
        self.proj_a = nn.Linear(dim_a, hidden_dim)
        self.proj_b = nn.Linear(dim_b, hidden_dim)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Output projection
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
    
    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse two modalities with gating.
        
        Args:
            x_a: First modality (batch, dim_a) or (batch, seq, dim_a)
            x_b: Second modality (batch, dim_b) or (batch, seq, dim_b)
            
        Returns:
            Fused representation
        """
        # Project to common space
        h_a = self.proj_a(x_a)
        h_b = self.proj_b(x_b)
        
        # Compute gate
        combined = torch.cat([h_a, h_b], dim=-1)
        gate = self.gate(combined)
        
        # Gated combination
        fused = gate * h_a + (1 - gate) * h_b
        
        return self.output(fused)


class MultiheadCrossAttentionBlock(nn.Module):
    """
    Complete cross-attention block with residual and FFN.
    
    Standard transformer-style block for cross-modal attention
    with pre-norm and feed-forward network.
    """
    
    def __init__(
        self,
        dim: int,
        context_dim: int,
        num_heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Cross attention
        self.cross_attn = CrossModalAttention(
            query_dim=dim,
            key_dim=context_dim,
            output_dim=dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply cross-attention block.
        
        Args:
            x: Input tensor (batch, seq_len, dim)
            context: Context from other modality (batch, context_len, context_dim)
            attention_mask: Optional attention mask
            
        Returns:
            Output tensor (batch, seq_len, dim)
        """
        # Cross attention with residual
        h, _ = self.cross_attn(
            self.norm1(x),
            context,
            attention_mask=attention_mask
        )
        x = x + h
        
        # FFN with residual
        x = x + self.ffn(self.norm2(x))
        
        return x


class AudioTextAligner(nn.Module):
    """
    Audio-Text Alignment Module.
    
    Aligns audio and text representations using cross-modal
    attention, useful for:
    - Audio captioning
    - Text-to-audio generation
    - Audio-text retrieval
    """
    
    def __init__(
        self,
        audio_dim: int = 512,
        text_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Project audio and text to common dimension
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        # Audio attending to text
        self.audio_to_text_layers = nn.ModuleList([
            MultiheadCrossAttentionBlock(
                dim=hidden_dim,
                context_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Text attending to audio
        self.text_to_audio_layers = nn.ModuleList([
            MultiheadCrossAttentionBlock(
                dim=hidden_dim,
                context_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Final fusion
        self.fusion = GatedCrossModalFusion(
            dim_a=hidden_dim,
            dim_b=hidden_dim,
            output_dim=hidden_dim
        )
    
    def forward(
        self,
        audio_features: torch.Tensor,
        text_features: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Align audio and text features.
        
        Args:
            audio_features: Audio features (batch, audio_len, audio_dim)
            text_features: Text features (batch, text_len, text_dim)
            audio_mask: Optional audio attention mask
            text_mask: Optional text attention mask
            
        Returns:
            Dictionary with aligned features
        """
        # Project to common dimension
        audio = self.audio_proj(audio_features)
        text = self.text_proj(text_features)
        
        # Audio attending to text
        audio_aligned = audio
        for layer in self.audio_to_text_layers:
            audio_aligned = layer(audio_aligned, text, text_mask)
        
        # Text attending to audio
        text_aligned = text
        for layer in self.text_to_audio_layers:
            text_aligned = layer(text_aligned, audio, audio_mask)
        
        # Pool sequences
        audio_pooled = audio_aligned.mean(dim=1)
        text_pooled = text_aligned.mean(dim=1)
        
        # Fuse modalities
        fused = self.fusion(audio_pooled, text_pooled)
        
        return {
            "audio_aligned": audio_aligned,
            "text_aligned": text_aligned,
            "audio_pooled": audio_pooled,
            "text_pooled": text_pooled,
            "fused": fused
        }


class ModalityTokens(nn.Module):
    """
    Learnable modality-specific tokens.
    
    Adds learnable tokens that capture modality-specific
    information and can be used for cross-modal communication.
    """
    
    def __init__(
        self,
        dim: int,
        num_tokens: int = 8,
        num_modalities: int = 2
    ):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        
        # Learnable tokens for each modality
        self.tokens = nn.ParameterList([
            nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
            for _ in range(num_modalities)
        ])
        
        # Position encoding for tokens
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_tokens, dim) * 0.02
        )
    
    def get_tokens(self, modality_idx: int, batch_size: int) -> torch.Tensor:
        """Get tokens for a specific modality."""
        tokens = self.tokens[modality_idx] + self.pos_embed
        return tokens.expand(batch_size, -1, -1)


if __name__ == "__main__":
    # Test cross-modal attention
    cross_attn = CrossModalAttention(
        query_dim=512,
        key_dim=768,
        num_heads=8
    )
    
    query = torch.randn(2, 100, 512)  # Audio features
    key = torch.randn(2, 50, 768)  # Text features
    
    output, attn = cross_attn(query, key, return_attention=True)
    print(f"Cross attention output shape: {output.shape}")
    print(f"Attention weights shape: {attn.shape}")
    
    # Test gated fusion
    fusion = GatedCrossModalFusion(512, 768, output_dim=512)
    audio = torch.randn(2, 512)
    text = torch.randn(2, 768)
    fused = fusion(audio, text)
    print(f"Gated fusion output shape: {fused.shape}")
    
    # Test audio-text aligner
    aligner = AudioTextAligner()
    audio_seq = torch.randn(2, 100, 512)
    text_seq = torch.randn(2, 50, 768)
    
    aligned = aligner(audio_seq, text_seq)
    print(f"Audio aligned shape: {aligned['audio_aligned'].shape}")
    print(f"Text aligned shape: {aligned['text_aligned'].shape}")
    print(f"Fused shape: {aligned['fused'].shape}")

