"""
Audio Style Transfer Model.

Transfer stylistic characteristics between audio samples,
enabling creative audio manipulation and generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class StyleTransferConfig:
    """Configuration for Audio Style Transfer."""
    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    style_dim: int = 256
    content_dim: int = 512
    num_style_layers: int = 3


class SpectrogramEncoder(nn.Module):
    """Encode audio spectrograms to latent representations."""
    
    def __init__(
        self,
        input_channels: int = 1,
        hidden_dims: List[int] = [32, 64, 128, 256],
        output_dim: int = 512
    ):
        super().__init__()
        
        layers = []
        in_ch = input_channels
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Conv2d(in_ch, hidden_dim, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.LeakyReLU(0.2),
            ])
            in_ch = hidden_dim
        
        self.conv_layers = nn.Sequential(*layers)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(hidden_dims[-1] * 4 * 4, output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Spectrogram (batch, 1, freq, time)
        Returns:
            Encoded features (batch, output_dim)
        """
        h = self.conv_layers(x)
        h = self.adaptive_pool(h)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class StyleEncoder(nn.Module):
    """
    Extract style information from audio.
    
    Uses Gram matrix statistics and global features
    to capture stylistic characteristics.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        style_dim: int = 256,
        num_layers: int = 3
    ):
        super().__init__()
        self.style_dim = style_dim
        
        # Multi-scale feature extraction
        self.layers = nn.ModuleList()
        dims = [input_channels] + [64 * (2 ** i) for i in range(num_layers)]
        
        for i in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(dims[i + 1]),
                nn.LeakyReLU(0.2),
            ))
        
        # Style projection
        self.gram_proj = nn.Linear(sum([d ** 2 for d in dims[1:]]), style_dim * 4)
        self.style_proj = nn.Sequential(
            nn.Linear(style_dim * 4, style_dim * 2),
            nn.ReLU(),
            nn.Linear(style_dim * 2, style_dim),
        )
    
    def compute_gram_matrix(self, features: torch.Tensor) -> torch.Tensor:
        """Compute Gram matrix for style representation."""
        b, c, h, w = features.shape
        features = features.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        gram = gram / (c * h * w)
        return gram.view(b, -1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract style features from spectrogram.
        
        Args:
            x: Spectrogram (batch, 1, freq, time)
        Returns:
            Style vector (batch, style_dim)
        """
        gram_features = []
        h = x
        
        for layer in self.layers:
            h = layer(h)
            gram = self.compute_gram_matrix(h)
            gram_features.append(gram)
        
        # Concatenate all gram matrices
        combined = torch.cat(gram_features, dim=-1)
        
        # Project to style space
        style = self.gram_proj(combined)
        style = self.style_proj(style)
        
        return style


class ContentEncoder(nn.Module):
    """
    Extract content information from audio.
    
    Focuses on temporal structure and phonetic content
    while being invariant to style.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        content_dim: int = 512,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        # Temporal convolutions
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(input_channels, hidden_dim // 4, kernel_size=(7, 1), padding=(3, 0)),
            nn.InstanceNorm2d(hidden_dim // 4),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 4, hidden_dim // 2, kernel_size=(5, 1), padding=(2, 0)),
            nn.InstanceNorm2d(hidden_dim // 2),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=(3, 1), padding=(1, 0)),
            nn.InstanceNorm2d(hidden_dim),
            nn.ReLU(),
        )
        
        # Frequency pooling
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        
        # Content projection (sequence to sequence)
        self.content_proj = nn.Sequential(
            nn.Conv1d(hidden_dim, content_dim, kernel_size=1),
            nn.InstanceNorm1d(content_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract content features from spectrogram.
        
        Args:
            x: Spectrogram (batch, 1, freq, time)
        Returns:
            Content features (batch, content_dim, time)
        """
        h = self.temporal_conv(x)  # (batch, hidden_dim, freq, time)
        h = self.freq_pool(h)  # (batch, hidden_dim, 1, time)
        h = h.squeeze(2)  # (batch, hidden_dim, time)
        content = self.content_proj(h)  # (batch, content_dim, time)
        
        return content


class AdaIN(nn.Module):
    """Adaptive Instance Normalization for style injection."""
    
    def __init__(self, content_dim: int, style_dim: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(content_dim, affine=False)
        self.style_scale = nn.Linear(style_dim, content_dim)
        self.style_bias = nn.Linear(style_dim, content_dim)
    
    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """
        Apply adaptive instance normalization.
        
        Args:
            content: Content features (batch, channels, time)
            style: Style vector (batch, style_dim)
        Returns:
            Stylized features (batch, channels, time)
        """
        normalized = self.norm(content)
        scale = self.style_scale(style).unsqueeze(-1)
        bias = self.style_bias(style).unsqueeze(-1)
        return normalized * scale + bias


class StyleInjector(nn.Module):
    """Inject style into content representation."""
    
    def __init__(
        self,
        content_dim: int = 512,
        style_dim: int = 256,
        num_layers: int = 4
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'adain': AdaIN(content_dim, style_dim),
                'conv': nn.Conv1d(content_dim, content_dim, kernel_size=3, padding=1),
                'norm': nn.InstanceNorm1d(content_dim),
                'activation': nn.ReLU(),
            }))
    
    def forward(
        self,
        content: torch.Tensor,
        style: torch.Tensor
    ) -> torch.Tensor:
        """
        Inject style into content.
        
        Args:
            content: Content features (batch, content_dim, time)
            style: Style vector (batch, style_dim)
        Returns:
            Stylized features (batch, content_dim, time)
        """
        h = content
        for layer in self.layers:
            h = layer['adain'](h, style)
            h = layer['conv'](h)
            h = layer['norm'](h)
            h = layer['activation'](h)
        return h


class SpectrogramDecoder(nn.Module):
    """Decode latent representation back to spectrogram."""
    
    def __init__(
        self,
        input_dim: int = 512,
        n_mels: int = 128
    ):
        super().__init__()
        
        # Initial projection
        self.initial = nn.Sequential(
            nn.ConvTranspose1d(input_dim, 512, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(512),
            nn.ReLU(),
        )
        
        # Upsampling to spectrogram
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(256),
            nn.ReLU(),
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(128),
            nn.ReLU(),
        )
        
        # Final projection to mel channels
        self.final = nn.Conv1d(128, n_mels, kernel_size=7, padding=3)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode to spectrogram.
        
        Args:
            x: Latent features (batch, input_dim, time)
        Returns:
            Spectrogram (batch, 1, n_mels, time*8)
        """
        h = self.initial(x)
        h = self.upsample(h)
        h = self.final(h)
        return h.unsqueeze(1)  # Add channel dimension


class AudioStyleTransfer(nn.Module):
    """
    Audio Style Transfer Model.
    
    Transfers stylistic characteristics (timbre, texture, dynamics)
    from a style audio to a content audio while preserving
    the temporal structure and content of the original.
    
    Applications:
    - Voice conversion
    - Music style transfer
    - Sound design
    - Audio effects
    """
    
    def __init__(self, config: Optional[StyleTransferConfig] = None):
        super().__init__()
        self.config = config or StyleTransferConfig()
        
        # Encoders
        self.style_encoder = StyleEncoder(
            style_dim=self.config.style_dim,
            num_layers=self.config.num_style_layers
        )
        self.content_encoder = ContentEncoder(
            content_dim=self.config.content_dim
        )
        
        # Style injection
        self.style_injector = StyleInjector(
            content_dim=self.config.content_dim,
            style_dim=self.config.style_dim
        )
        
        # Decoder
        self.decoder = SpectrogramDecoder(
            input_dim=self.config.content_dim,
            n_mels=self.config.n_mels
        )
        
        # Discriminator for adversarial training
        self.discriminator = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=1),
        )
    
    def encode_style(self, style_spec: torch.Tensor) -> torch.Tensor:
        """Extract style from spectrogram."""
        return self.style_encoder(style_spec)
    
    def encode_content(self, content_spec: torch.Tensor) -> torch.Tensor:
        """Extract content from spectrogram."""
        return self.content_encoder(content_spec)
    
    def transfer(
        self,
        content_spec: torch.Tensor,
        style_spec: torch.Tensor
    ) -> torch.Tensor:
        """
        Transfer style from style_spec to content_spec.
        
        Args:
            content_spec: Content spectrogram (batch, 1, freq, time)
            style_spec: Style spectrogram (batch, 1, freq, time)
        Returns:
            Stylized spectrogram (batch, 1, freq, time)
        """
        # Extract content and style
        content = self.encode_content(content_spec)
        style = self.encode_style(style_spec)
        
        # Inject style into content
        stylized = self.style_injector(content, style)
        
        # Decode to spectrogram
        output = self.decoder(stylized)
        
        return output
    
    def forward(
        self,
        content_spec: torch.Tensor,
        style_spec: torch.Tensor,
        real_stylized: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            content_spec: Content spectrogram
            style_spec: Style spectrogram
            real_stylized: Ground truth stylized spectrogram (if available)
        Returns:
            Dictionary containing losses and outputs
        """
        # Generate stylized output
        stylized = self.transfer(content_spec, style_spec)
        
        outputs = {"stylized": stylized}
        
        # Reconstruction loss
        if real_stylized is not None:
            recon_loss = F.l1_loss(stylized, real_stylized)
            outputs["recon_loss"] = recon_loss
        
        # Style consistency loss
        style_orig = self.encode_style(style_spec)
        style_gen = self.encode_style(stylized)
        style_loss = F.mse_loss(style_gen, style_orig)
        outputs["style_loss"] = style_loss
        
        # Content preservation loss
        content_orig = self.encode_content(content_spec)
        content_gen = self.encode_content(stylized)
        content_loss = F.mse_loss(content_gen, content_orig)
        outputs["content_loss"] = content_loss
        
        # Adversarial loss
        fake_pred = self.discriminator(stylized)
        adv_loss = F.binary_cross_entropy_with_logits(
            fake_pred, torch.ones_like(fake_pred)
        )
        outputs["adv_loss"] = adv_loss
        
        # Total loss
        total_loss = style_loss + content_loss + 0.1 * adv_loss
        if "recon_loss" in outputs:
            total_loss = total_loss + outputs["recon_loss"]
        outputs["total_loss"] = total_loss
        
        return outputs
    
    @torch.no_grad()
    def style_interpolate(
        self,
        content_spec: torch.Tensor,
        style_spec_a: torch.Tensor,
        style_spec_b: torch.Tensor,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """
        Interpolate between two styles.
        
        Args:
            content_spec: Content spectrogram
            style_spec_a: First style spectrogram
            style_spec_b: Second style spectrogram
            alpha: Interpolation weight (0=style_a, 1=style_b)
        Returns:
            Stylized spectrogram with interpolated style
        """
        content = self.encode_content(content_spec)
        style_a = self.encode_style(style_spec_a)
        style_b = self.encode_style(style_spec_b)
        
        # Linear interpolation in style space
        style_interp = (1 - alpha) * style_a + alpha * style_b
        
        stylized = self.style_injector(content, style_interp)
        output = self.decoder(stylized)
        
        return output


if __name__ == "__main__":
    # Test style transfer
    config = StyleTransferConfig()
    model = AudioStyleTransfer(config)
    
    # Create dummy spectrograms
    content = torch.randn(2, 1, 128, 256)  # Mel spectrogram
    style = torch.randn(2, 1, 128, 256)
    
    # Test transfer
    stylized = model.transfer(content, style)
    print(f"Stylized shape: {stylized.shape}")
    
    # Test training forward
    outputs = model(content, style)
    print(f"Style loss: {outputs['style_loss'].item():.4f}")
    print(f"Content loss: {outputs['content_loss'].item():.4f}")
    
    # Test style interpolation
    style_b = torch.randn(2, 1, 128, 256)
    interpolated = model.style_interpolate(content, style, style_b, alpha=0.5)
    print(f"Interpolated shape: {interpolated.shape}")

