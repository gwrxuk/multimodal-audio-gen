"""
Spectrogram Processing Utilities.

Convert between waveforms and various spectrogram representations
for audio analysis and generation tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union


class SpectrogramConverter(nn.Module):
    """
    Differentiable spectrogram conversion module.
    
    Supports conversion between waveforms and various spectrogram
    representations including STFT, Mel, and MFCC.
    """
    
    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        power: float = 2.0,
        normalized: bool = True,
        center: bool = True,
        pad_mode: str = "reflect"
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max or sample_rate // 2
        self.power = power
        self.normalized = normalized
        self.center = center
        self.pad_mode = pad_mode
        
        # Create Hann window
        self.register_buffer(
            'window',
            torch.hann_window(self.win_length)
        )
        
        # Create mel filterbank
        self.register_buffer(
            'mel_filterbank',
            self._create_mel_filterbank()
        )
        
        # Inverse mel filterbank (pseudo-inverse for reconstruction)
        mel_fb = self.mel_filterbank
        self.register_buffer(
            'inverse_mel_filterbank',
            mel_fb.T / (mel_fb.sum(dim=1, keepdim=True).T + 1e-8)
        )
    
    def _create_mel_filterbank(self) -> torch.Tensor:
        """Create mel filterbank matrix."""
        # Convert Hz to mel
        def hz_to_mel(hz):
            return 2595 * math.log10(1 + hz / 700)
        
        def mel_to_hz(mel):
            return 700 * (10 ** (mel / 2595) - 1)
        
        # Mel points
        mel_min = hz_to_mel(self.f_min)
        mel_max = hz_to_mel(self.f_max)
        mel_points = torch.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = torch.tensor([mel_to_hz(m) for m in mel_points])
        
        # Bin frequencies
        fft_bins = torch.linspace(0, self.sample_rate / 2, self.n_fft // 2 + 1)
        
        # Create filterbank
        filterbank = torch.zeros(self.n_mels, self.n_fft // 2 + 1)
        
        for i in range(self.n_mels):
            f_left = hz_points[i]
            f_center = hz_points[i + 1]
            f_right = hz_points[i + 2]
            
            # Left slope
            left_mask = (fft_bins >= f_left) & (fft_bins <= f_center)
            filterbank[i, left_mask] = (fft_bins[left_mask] - f_left) / (f_center - f_left + 1e-8)
            
            # Right slope
            right_mask = (fft_bins > f_center) & (fft_bins <= f_right)
            filterbank[i, right_mask] = (f_right - fft_bins[right_mask]) / (f_right - f_center + 1e-8)
        
        return filterbank
    
    def stft(
        self,
        waveform: torch.Tensor,
        return_complex: bool = True
    ) -> torch.Tensor:
        """
        Compute Short-Time Fourier Transform.
        
        Args:
            waveform: Audio waveform (batch, channels, samples) or (batch, samples)
            return_complex: Return complex tensor if True
            
        Returns:
            STFT tensor (batch, channels, freq_bins, time_frames)
        """
        # Handle dimensions
        squeeze_channel = False
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
            squeeze_channel = True
        
        batch, channels, samples = waveform.shape
        
        # Pad for centering
        if self.center:
            pad_amount = self.n_fft // 2
            waveform = F.pad(waveform, (pad_amount, pad_amount), mode=self.pad_mode)
        
        # Process each channel
        stft_out = []
        for c in range(channels):
            stft_c = torch.stft(
                waveform[:, c],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False,  # Already padded
                return_complex=return_complex,
                normalized=self.normalized
            )
            stft_out.append(stft_c)
        
        stft_out = torch.stack(stft_out, dim=1)
        
        if squeeze_channel:
            stft_out = stft_out.squeeze(1)
        
        return stft_out
    
    def istft(
        self,
        stft_matrix: torch.Tensor,
        length: Optional[int] = None
    ) -> torch.Tensor:
        """
        Compute Inverse Short-Time Fourier Transform.
        
        Args:
            stft_matrix: Complex STFT tensor
            length: Target output length
            
        Returns:
            Reconstructed waveform
        """
        squeeze_channel = False
        if stft_matrix.dim() == 3:
            stft_matrix = stft_matrix.unsqueeze(1)
            squeeze_channel = True
        
        batch, channels, freq_bins, time_frames = stft_matrix.shape
        
        # Process each channel
        waveforms = []
        for c in range(channels):
            waveform_c = torch.istft(
                stft_matrix[:, c],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=self.center,
                length=length,
                normalized=self.normalized
            )
            waveforms.append(waveform_c)
        
        waveform = torch.stack(waveforms, dim=1)
        
        if squeeze_channel:
            waveform = waveform.squeeze(1)
        
        return waveform
    
    def spectrogram(
        self,
        waveform: torch.Tensor,
        power: Optional[float] = None
    ) -> torch.Tensor:
        """
        Compute power spectrogram.
        
        Args:
            waveform: Audio waveform
            power: Exponent for spectrogram (default: self.power)
            
        Returns:
            Power spectrogram
        """
        power = power or self.power
        stft_out = self.stft(waveform, return_complex=True)
        spec = torch.abs(stft_out) ** power
        return spec
    
    def mel_spectrogram(
        self,
        waveform: torch.Tensor,
        power: Optional[float] = None
    ) -> torch.Tensor:
        """
        Compute mel spectrogram.
        
        Args:
            waveform: Audio waveform
            power: Exponent for spectrogram
            
        Returns:
            Mel spectrogram
        """
        spec = self.spectrogram(waveform, power)
        
        # Apply mel filterbank
        mel_spec = torch.matmul(self.mel_filterbank, spec)
        
        return mel_spec
    
    def inverse_mel_spectrogram(
        self,
        mel_spec: torch.Tensor
    ) -> torch.Tensor:
        """
        Approximate inverse of mel spectrogram.
        
        Note: This is not a perfect inverse due to information loss.
        For high-quality reconstruction, use a neural vocoder.
        
        Args:
            mel_spec: Mel spectrogram
            
        Returns:
            Approximate linear spectrogram
        """
        spec = torch.matmul(self.inverse_mel_filterbank, mel_spec)
        spec = torch.clamp(spec, min=0)
        return spec
    
    def amplitude_to_db(
        self,
        spectrogram: torch.Tensor,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: float = 80.0
    ) -> torch.Tensor:
        """Convert amplitude spectrogram to decibels."""
        spectrogram = torch.clamp(spectrogram, min=amin)
        db = 10.0 * torch.log10(spectrogram / ref)
        
        # Clamp to top_db
        db = torch.clamp(db, min=db.max() - top_db)
        
        return db
    
    def db_to_amplitude(
        self,
        db_spectrogram: torch.Tensor,
        ref: float = 1.0
    ) -> torch.Tensor:
        """Convert decibel spectrogram to amplitude."""
        return ref * (10.0 ** (db_spectrogram / 10.0))
    
    def forward(
        self,
        waveform: torch.Tensor,
        output_type: str = "mel"
    ) -> torch.Tensor:
        """
        Convert waveform to spectrogram.
        
        Args:
            waveform: Audio waveform
            output_type: Type of spectrogram ("stft", "spec", "mel", "mel_db")
            
        Returns:
            Spectrogram of specified type
        """
        if output_type == "stft":
            return self.stft(waveform, return_complex=True)
        elif output_type == "spec":
            return self.spectrogram(waveform)
        elif output_type == "mel":
            return self.mel_spectrogram(waveform)
        elif output_type == "mel_db":
            mel = self.mel_spectrogram(waveform)
            return self.amplitude_to_db(mel)
        else:
            raise ValueError(f"Unknown output type: {output_type}")


class GriffinLim(nn.Module):
    """
    Griffin-Lim algorithm for phase reconstruction.
    
    Iteratively estimates phase from magnitude spectrogram
    to reconstruct audio waveform.
    """
    
    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        n_iter: int = 32,
        momentum: float = 0.99
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_iter = n_iter
        self.momentum = momentum
        
        self.register_buffer('window', torch.hann_window(self.win_length))
    
    def forward(
        self,
        magnitude: torch.Tensor,
        length: Optional[int] = None
    ) -> torch.Tensor:
        """
        Reconstruct waveform from magnitude spectrogram.
        
        Args:
            magnitude: Magnitude spectrogram (batch, freq, time)
            length: Target output length
            
        Returns:
            Reconstructed waveform
        """
        # Initialize with random phase
        angles = torch.rand_like(magnitude) * 2 * math.pi - math.pi
        
        # Previous angle for momentum
        prev_angles = angles.clone()
        
        for _ in range(self.n_iter):
            # Create complex spectrogram
            complex_spec = magnitude * torch.exp(1j * angles)
            
            # Inverse STFT
            waveform = torch.istft(
                complex_spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                length=length
            )
            
            # Forward STFT
            stft_out = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                return_complex=True
            )
            
            # Update angles with momentum
            new_angles = torch.angle(stft_out)
            angles = new_angles + self.momentum * (new_angles - prev_angles)
            prev_angles = new_angles
        
        # Final reconstruction
        complex_spec = magnitude * torch.exp(1j * angles)
        waveform = torch.istft(
            complex_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=length
        )
        
        return waveform


if __name__ == "__main__":
    # Test spectrogram converter
    converter = SpectrogramConverter()
    
    # Create dummy audio
    waveform = torch.randn(2, 1, 22050 * 4)  # 4 seconds
    
    # Test different spectrogram types
    stft = converter(waveform, output_type="stft")
    print(f"STFT shape: {stft.shape}")
    
    spec = converter(waveform, output_type="spec")
    print(f"Spectrogram shape: {spec.shape}")
    
    mel = converter(waveform, output_type="mel")
    print(f"Mel spectrogram shape: {mel.shape}")
    
    mel_db = converter(waveform, output_type="mel_db")
    print(f"Mel dB shape: {mel_db.shape}")
    
    # Test STFT reconstruction
    reconstructed = converter.istft(stft, length=waveform.shape[-1])
    print(f"Reconstructed shape: {reconstructed.shape}")
    
    # Test Griffin-Lim
    gl = GriffinLim(n_iter=16)
    magnitude = torch.abs(stft.squeeze(1))
    gl_reconstructed = gl(magnitude, length=waveform.shape[-1])
    print(f"Griffin-Lim reconstructed shape: {gl_reconstructed.shape}")

