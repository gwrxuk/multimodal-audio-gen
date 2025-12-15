"""
Audio Diffusion Models for generative audio synthesis.

Implements latent diffusion for high-quality audio generation,
following recent advances in diffusion-based audio synthesis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
from einops import rearrange, repeat


class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embeddings for diffusion timesteps."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding conditioning."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding
        h = h + self.time_mlp(F.silu(time_emb))[:, :, None]
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.shortcut(x)


class SelfAttention1D(nn.Module):
    """Self-attention for 1D audio sequences."""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.scale = (channels // num_heads) ** -0.5
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = rearrange(qkv, 'b (three h d) n -> three b h n d', three=3, h=self.num_heads)
        
        attn = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b (h d) n')
        
        return x + self.proj(out)


class UNet1D(nn.Module):
    """1D U-Net architecture for audio diffusion."""
    
    def __init__(
        self,
        in_channels: int = 1,
        model_channels: int = 128,
        out_channels: int = 1,
        num_res_blocks: int = 2,
        attention_levels: Tuple[int, ...] = (2, 3),
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
        cond_dim: Optional[int] = None
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        
        time_emb_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            SinusoidalPositionalEmbedding(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        
        # Conditioning projection
        self.cond_proj = None
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, time_emb_dim)
        
        # Input projection
        self.input_proj = nn.Conv1d(in_channels, model_channels, kernel_size=3, padding=1)
        
        # Downsampling path
        self.down_blocks = nn.ModuleList()
        channels = model_channels
        for level, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                block = ResidualBlock(channels, out_ch, time_emb_dim, dropout)
                self.down_blocks.append(block)
                if level in attention_levels:
                    self.down_blocks.append(SelfAttention1D(out_ch))
                channels = out_ch
            if level < len(channel_mult) - 1:
                self.down_blocks.append(nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1))
        
        # Middle blocks
        self.mid_block1 = ResidualBlock(channels, channels, time_emb_dim, dropout)
        self.mid_attn = SelfAttention1D(channels)
        self.mid_block2 = ResidualBlock(channels, channels, time_emb_dim, dropout)
        
        # Upsampling path
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out_ch = model_channels * mult
            for i in range(num_res_blocks + 1):
                block = ResidualBlock(channels + out_ch if i == 0 else channels, out_ch, time_emb_dim, dropout)
                self.up_blocks.append(block)
                if level in attention_levels:
                    self.up_blocks.append(SelfAttention1D(out_ch))
                channels = out_ch
            if level > 0:
                self.up_blocks.append(nn.ConvTranspose1d(channels, channels, kernel_size=4, stride=2, padding=1))
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, out_channels, kernel_size=3, padding=1),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Time embedding
        t_emb = self.time_embed(timesteps)
        
        # Add conditioning
        if cond is not None and self.cond_proj is not None:
            t_emb = t_emb + self.cond_proj(cond)
        
        # Input projection
        h = self.input_proj(x)
        
        # Store skip connections
        skips = [h]
        
        # Downsampling
        for block in self.down_blocks:
            if isinstance(block, ResidualBlock):
                h = block(h, t_emb)
            elif isinstance(block, SelfAttention1D):
                h = block(h)
            else:  # Downsample conv
                skips.append(h)
                h = block(h)
        
        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)
        
        # Upsampling
        for block in self.up_blocks:
            if isinstance(block, nn.ConvTranspose1d):
                h = block(h)
                if skips:
                    skip = skips.pop()
                    # Handle potential size mismatch
                    if h.shape[-1] != skip.shape[-1]:
                        h = F.pad(h, (0, skip.shape[-1] - h.shape[-1]))
                    h = torch.cat([h, skip], dim=1)
            elif isinstance(block, ResidualBlock):
                h = block(h, t_emb)
            elif isinstance(block, SelfAttention1D):
                h = block(h)
        
        return self.output_proj(h)


class AudioDiffusion(nn.Module):
    """
    Latent Diffusion Model for Audio Generation.
    
    Combines a U-Net denoiser with a variational autoencoder
    for high-quality audio synthesis in latent space.
    """
    
    def __init__(
        self,
        sample_rate: int = 22050,
        latent_dim: int = 64,
        model_channels: int = 128,
        num_diffusion_steps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        cond_dim: Optional[int] = 512
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.latent_dim = latent_dim
        self.num_diffusion_steps = num_diffusion_steps
        
        # Diffusion schedule
        self.register_buffer('betas', torch.linspace(beta_start, beta_end, num_diffusion_steps))
        alphas = 1.0 - self.betas
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))
        
        # Denoising network
        self.unet = UNet1D(
            in_channels=latent_dim,
            model_channels=model_channels,
            out_channels=latent_dim,
            cond_dim=cond_dim
        )
        
        # VAE for latent space (simplified)
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, latent_dim, kernel_size=3, stride=2, padding=1),
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio to latent space."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to audio."""
        return self.decoder(z)
    
    def forward_diffusion(
        self,
        x: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to input according to diffusion schedule."""
        noise = torch.randn_like(x)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        
        noisy_x = sqrt_alpha * x + sqrt_one_minus_alpha * noise
        return noisy_x, noise
    
    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Training forward pass with noise prediction loss."""
        # Encode to latent space
        z = self.encode(x)
        
        # Sample random timesteps
        t = torch.randint(0, self.num_diffusion_steps, (x.shape[0],), device=x.device)
        
        # Forward diffusion
        noisy_z, noise = self.forward_diffusion(z, t)
        
        # Predict noise
        noise_pred = self.unet(noisy_z, t.float(), cond)
        
        # Compute loss
        loss = F.mse_loss(noise_pred, noise)
        
        return {"loss": loss, "noise_pred": noise_pred, "noise": noise}
    
    @torch.no_grad()
    def sample(
        self,
        batch_size: int = 1,
        duration: float = 4.0,
        cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 3.0,
        device: str = "cuda"
    ) -> torch.Tensor:
        """Generate audio samples using DDPM sampling."""
        # Calculate latent sequence length
        audio_length = int(duration * self.sample_rate)
        latent_length = audio_length // 8  # Due to encoder downsampling
        
        # Start from noise
        z = torch.randn(batch_size, self.latent_dim, latent_length, device=device)
        
        # DDPM sampling loop
        for t in reversed(range(self.num_diffusion_steps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.float)
            
            # Predict noise
            noise_pred = self.unet(z, t_batch, cond)
            
            # Classifier-free guidance
            if cond is not None and guidance_scale > 1.0:
                uncond_noise = self.unet(z, t_batch, None)
                noise_pred = uncond_noise + guidance_scale * (noise_pred - uncond_noise)
            
            # DDPM update step
            alpha = 1 - self.betas[t]
            alpha_cumprod = self.alphas_cumprod[t]
            alpha_cumprod_prev = self.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)
            
            pred_x0 = (z - self.sqrt_one_minus_alphas_cumprod[t] * noise_pred) / self.sqrt_alphas_cumprod[t]
            
            coef1 = torch.sqrt(alpha_cumprod_prev) * self.betas[t] / (1 - alpha_cumprod)
            coef2 = torch.sqrt(alpha) * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod)
            
            z = coef1 * pred_x0 + coef2 * z
            
            if t > 0:
                noise = torch.randn_like(z)
                sigma = torch.sqrt(self.betas[t] * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod))
                z = z + sigma * noise
        
        # Decode to audio
        audio = self.decode(z)
        
        return audio


if __name__ == "__main__":
    # Test the model
    model = AudioDiffusion(cond_dim=512)
    x = torch.randn(2, 1, 22050 * 4)  # 4 seconds of audio
    cond = torch.randn(2, 512)  # Conditioning embedding
    
    # Training forward
    output = model(x, cond)
    print(f"Training loss: {output['loss'].item():.4f}")
    
    # Sampling (CPU for testing)
    samples = model.sample(batch_size=1, duration=2.0, device="cpu")
    print(f"Generated audio shape: {samples.shape}")

