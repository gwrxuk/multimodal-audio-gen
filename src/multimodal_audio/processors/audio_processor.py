"""
Audio Processing Utilities.

Comprehensive audio processing pipeline for loading, preprocessing,
and augmenting audio data for deep learning models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union, List, Dict
from dataclasses import dataclass
import warnings


@dataclass
class AudioConfig:
    """Configuration for audio processing."""
    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    n_mels: int = 128
    f_min: float = 0.0
    f_max: Optional[float] = None
    power: float = 2.0
    normalized: bool = True
    center: bool = True
    pad_mode: str = "reflect"


class AudioProcessor:
    """
    Comprehensive audio processing pipeline.
    
    Handles loading, resampling, normalization, and various
    transformations commonly used in audio deep learning.
    """
    
    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
        self._librosa_available = None
        self._torchaudio_available = None
    
    @property
    def librosa_available(self) -> bool:
        if self._librosa_available is None:
            try:
                import librosa
                self._librosa_available = True
            except ImportError:
                self._librosa_available = False
        return self._librosa_available
    
    @property
    def torchaudio_available(self) -> bool:
        if self._torchaudio_available is None:
            try:
                import torchaudio
                self._torchaudio_available = True
            except ImportError:
                self._torchaudio_available = False
        return self._torchaudio_available
    
    def load_audio(
        self,
        path: str,
        target_sr: Optional[int] = None,
        mono: bool = True,
        duration: Optional[float] = None,
        offset: float = 0.0
    ) -> Tuple[torch.Tensor, int]:
        """
        Load audio from file.
        
        Args:
            path: Path to audio file
            target_sr: Target sample rate (resamples if different)
            mono: Convert to mono
            duration: Duration in seconds to load
            offset: Start time in seconds
            
        Returns:
            Tuple of (audio_tensor, sample_rate)
        """
        target_sr = target_sr or self.config.sample_rate
        
        if self.torchaudio_available:
            import torchaudio
            
            # Get file info
            info = torchaudio.info(path)
            sr = info.sample_rate
            
            # Calculate frame offset and num_frames
            frame_offset = int(offset * sr)
            num_frames = int(duration * sr) if duration else -1
            
            # Load audio
            waveform, sr = torchaudio.load(
                path,
                frame_offset=frame_offset,
                num_frames=num_frames
            )
            
            # Convert to mono
            if mono and waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Resample if needed
            if sr != target_sr:
                resampler = torchaudio.transforms.Resample(sr, target_sr)
                waveform = resampler(waveform)
            
            return waveform, target_sr
            
        elif self.librosa_available:
            import librosa
            
            audio, sr = librosa.load(
                path,
                sr=target_sr,
                mono=mono,
                offset=offset,
                duration=duration
            )
            
            waveform = torch.from_numpy(audio).float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            
            return waveform, sr
        
        else:
            raise ImportError("Neither torchaudio nor librosa is available")
    
    def save_audio(
        self,
        waveform: torch.Tensor,
        path: str,
        sample_rate: Optional[int] = None
    ):
        """Save audio to file."""
        sample_rate = sample_rate or self.config.sample_rate
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        if self.torchaudio_available:
            import torchaudio
            torchaudio.save(path, waveform, sample_rate)
        else:
            import soundfile as sf
            sf.write(path, waveform.squeeze().numpy(), sample_rate)
    
    def normalize(
        self,
        waveform: torch.Tensor,
        target_db: float = -20.0
    ) -> torch.Tensor:
        """Normalize audio to target loudness."""
        rms = torch.sqrt(torch.mean(waveform ** 2))
        if rms > 0:
            target_rms = 10 ** (target_db / 20)
            waveform = waveform * (target_rms / rms)
        return waveform
    
    def pad_or_trim(
        self,
        waveform: torch.Tensor,
        target_length: int,
        pad_value: float = 0.0
    ) -> torch.Tensor:
        """Pad or trim waveform to target length."""
        current_length = waveform.shape[-1]
        
        if current_length < target_length:
            # Pad
            pad_amount = target_length - current_length
            waveform = F.pad(waveform, (0, pad_amount), value=pad_value)
        elif current_length > target_length:
            # Trim (from center)
            start = (current_length - target_length) // 2
            waveform = waveform[..., start:start + target_length]
        
        return waveform
    
    def segment_audio(
        self,
        waveform: torch.Tensor,
        segment_length: int,
        hop_length: Optional[int] = None,
        drop_last: bool = False
    ) -> torch.Tensor:
        """Segment audio into fixed-length chunks."""
        hop_length = hop_length or segment_length
        
        # Ensure we have batch dimension
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        
        batch_size, channels, total_length = waveform.shape
        
        segments = []
        for start in range(0, total_length - segment_length + 1, hop_length):
            segment = waveform[..., start:start + segment_length]
            segments.append(segment)
        
        if not drop_last and (total_length - start - segment_length) > 0:
            # Pad and add last segment
            last_segment = self.pad_or_trim(
                waveform[..., -segment_length:], segment_length
            )
            segments.append(last_segment)
        
        return torch.cat(segments, dim=0)
    
    def random_crop(
        self,
        waveform: torch.Tensor,
        crop_length: int
    ) -> torch.Tensor:
        """Randomly crop a segment from the waveform."""
        total_length = waveform.shape[-1]
        
        if total_length <= crop_length:
            return self.pad_or_trim(waveform, crop_length)
        
        start = torch.randint(0, total_length - crop_length, (1,)).item()
        return waveform[..., start:start + crop_length]
    
    def augment(
        self,
        waveform: torch.Tensor,
        noise_level: float = 0.005,
        time_stretch_range: Tuple[float, float] = (0.9, 1.1),
        pitch_shift_range: Tuple[int, int] = (-2, 2)
    ) -> torch.Tensor:
        """Apply data augmentation to audio."""
        # Add noise
        if noise_level > 0:
            noise = torch.randn_like(waveform) * noise_level
            waveform = waveform + noise
        
        # Time stretching and pitch shifting require librosa
        if self.librosa_available:
            import librosa
            
            audio_np = waveform.squeeze().numpy()
            
            # Random time stretch
            stretch_rate = np.random.uniform(*time_stretch_range)
            audio_np = librosa.effects.time_stretch(audio_np, rate=stretch_rate)
            
            # Random pitch shift
            n_steps = np.random.randint(*pitch_shift_range)
            if n_steps != 0:
                audio_np = librosa.effects.pitch_shift(
                    audio_np,
                    sr=self.config.sample_rate,
                    n_steps=n_steps
                )
            
            waveform = torch.from_numpy(audio_np).float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        
        return waveform


class AudioFeatureExtractor:
    """Extract various audio features for analysis and modeling."""
    
    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
    
    def compute_rms(
        self,
        waveform: torch.Tensor,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> torch.Tensor:
        """Compute RMS energy."""
        # Unfold into frames
        waveform_padded = F.pad(waveform, (frame_length // 2, frame_length // 2))
        frames = waveform_padded.unfold(-1, frame_length, hop_length)
        rms = torch.sqrt(torch.mean(frames ** 2, dim=-1))
        return rms
    
    def compute_zcr(
        self,
        waveform: torch.Tensor,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> torch.Tensor:
        """Compute zero-crossing rate."""
        # Sign changes
        sign_changes = torch.abs(torch.diff(torch.sign(waveform), dim=-1))
        
        # Frame the sign changes
        sign_padded = F.pad(sign_changes, (frame_length // 2, frame_length // 2))
        frames = sign_padded.unfold(-1, frame_length, hop_length)
        zcr = torch.mean(frames, dim=-1) / 2
        
        return zcr
    
    def compute_spectral_centroid(
        self,
        spectrogram: torch.Tensor,
        sample_rate: Optional[int] = None
    ) -> torch.Tensor:
        """Compute spectral centroid from spectrogram."""
        sample_rate = sample_rate or self.config.sample_rate
        
        # Frequency bins
        n_freqs = spectrogram.shape[-2]
        freqs = torch.linspace(0, sample_rate / 2, n_freqs, device=spectrogram.device)
        
        # Weighted average
        centroid = torch.sum(freqs.view(-1, 1) * spectrogram, dim=-2)
        centroid = centroid / (torch.sum(spectrogram, dim=-2) + 1e-8)
        
        return centroid
    
    def compute_spectral_bandwidth(
        self,
        spectrogram: torch.Tensor,
        centroid: torch.Tensor,
        sample_rate: Optional[int] = None
    ) -> torch.Tensor:
        """Compute spectral bandwidth."""
        sample_rate = sample_rate or self.config.sample_rate
        
        n_freqs = spectrogram.shape[-2]
        freqs = torch.linspace(0, sample_rate / 2, n_freqs, device=spectrogram.device)
        
        # Compute bandwidth as weighted standard deviation
        deviation = torch.abs(freqs.view(-1, 1) - centroid.unsqueeze(-2))
        bandwidth = torch.sqrt(
            torch.sum(deviation ** 2 * spectrogram, dim=-2) /
            (torch.sum(spectrogram, dim=-2) + 1e-8)
        )
        
        return bandwidth


if __name__ == "__main__":
    # Test audio processor
    config = AudioConfig()
    processor = AudioProcessor(config)
    
    # Create dummy audio
    duration = 4.0
    waveform = torch.randn(1, int(config.sample_rate * duration))
    
    # Test normalization
    normalized = processor.normalize(waveform)
    print(f"Original RMS: {torch.sqrt(torch.mean(waveform**2)):.4f}")
    print(f"Normalized RMS: {torch.sqrt(torch.mean(normalized**2)):.4f}")
    
    # Test padding/trimming
    padded = processor.pad_or_trim(waveform, config.sample_rate * 8)
    print(f"Padded shape: {padded.shape}")
    
    # Test segmentation
    segments = processor.segment_audio(waveform, config.sample_rate * 2)
    print(f"Segments shape: {segments.shape}")
    
    # Test feature extraction
    extractor = AudioFeatureExtractor(config)
    rms = extractor.compute_rms(waveform)
    print(f"RMS shape: {rms.shape}")

