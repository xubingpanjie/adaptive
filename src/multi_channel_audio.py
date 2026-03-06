"""
Multi-Channel Audio Support
多声道音频支持

This module provides support for multi-channel audio processing.
本模块提供多声道音频处理支持。
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import config

from src.wiener_filter import WienerFilter
from src.spectral_subtraction import SpectralSubtraction
from src.wavelet_denoising import WaveletDenoising
from src.adaptive_filter import AdaptiveFilter


class MultiChannelDenoisingSystem:
    """Denoising system with multi-channel audio support."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE,
                 channels: int = 2):
        """Initialize multi-channel denoising system.
        
        Args:
            sample_rate: Audio sample rate in Hz
            channels: Number of audio channels (1=mono, 2=stereo)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        
        # Initialize denoisers for each channel (为每个声道初始化降噪器）
        self.denoisers = {
            'wiener': [WienerFilter(sample_rate=sample_rate) 
                        for _ in range(channels)],
            'spectral': [SpectralSubtraction(sample_rate=sample_rate) 
                          for _ in range(channels)],
            'wavelet': [WaveletDenoising(sample_rate=sample_rate) 
                         for _ in range(channels)],
            'adaptive': [AdaptiveFilter(sample_rate=sample_rate) 
                         for _ in range(channels)]
        }
    
    def process_multichannel(self, multichannel_signal: np.ndarray,
                           noise_type: str = 'white',
                           snr_db: float = 10.0,
                           algorithm: str = 'wiener') -> np.ndarray:
        """Process multi-channel audio with denoising.
        
        Args:
            multichannel_signal: Multi-channel audio signal
                                shape: (n_samples, n_channels)
            noise_type: Type of noise to add ('white', 'pink', 'environment')
            snr_db: Signal-to-noise ratio in dB
            algorithm: Denoising algorithm to use
                      ('wiener', 'spectral', 'wavelet', 'adaptive')
            
        Returns:
            Denoised multi-channel signal with same shape as input
        """
        # Validate input (验证输入）
        if len(multichannel_signal.shape) != 2:
            raise ValueError(f"Input must be 2D array with shape (n_samples, n_channels), "
                           f"got shape {multichannel_signal.shape}")
        
        if multichannel_signal.shape[1] != self.channels:
            raise ValueError(f"Input has {multichannel_signal.shape[1]} channels, "
                           f"expected {self.channels}")
        
        n_samples, n_channels = multichannel_signal.shape
        denoised_channels = []
        
        # Process each channel independently (独立处理每个声道）
        for ch in range(n_channels):
            channel_signal = multichannel_signal[:, ch]
            denoiser = self.denoisers[algorithm][ch]
            
            # Apply denoising (应用降噪）
            if algorithm == 'wiener':
                denoised = denoiser.apply_wiener_filter(channel_signal)
            elif algorithm == 'spectral':
                denoised = denoiser.spectral_subtraction_with_floor(channel_signal)
            elif algorithm == 'wavelet':
                denoised = denoiser.wavelet_denoise(channel_signal)
            elif algorithm == 'adaptive':
                # For adaptive filter, use noise as reference
                from src.noise_generator import NoiseGenerator
                noise_gen = NoiseGenerator(sample_rate=self.sample_rate)
                noise_signal, _ = noise_gen.add_noise(
                    channel_signal, noise_type=noise_type, snr_db=snr_db
                )
                denoised = denoiser.adaptive_noise_cancellation(
                    channel_signal, noise_signal
                )
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            
            denoised_channels.append(denoised)
        
        # Combine channels (组合声道）
        denoised = np.stack(denoised_channels, axis=1)
        
        return denoised
    
    def process_stereo(self, left_channel: np.ndarray,
                    right_channel: np.ndarray,
                    noise_type: str = 'white',
                    snr_db: float = 10.0,
                    algorithm: str = 'wiener') -> Tuple[np.ndarray, np.ndarray]:
        """Process stereo audio with separate left and right channels.
        
        Args:
            left_channel: Left channel audio signal
            right_channel: Right channel audio signal
            noise_type: Type of noise to add
            snr_db: Signal-to-noise ratio in dB
            algorithm: Denoising algorithm to use
            
        Returns:
            Tuple of (denoised_left, denoised_right)
        """
        # Validate input (验证输入）
        if len(left_channel) != len(right_channel):
            raise ValueError("Left and right channels must have same length")
        
        # Process each channel (处理每个声道）
        denoiser_left = self.denoisers[algorithm][0]
        denoiser_right = self.denoisers[algorithm][1]
        
        if algorithm == 'wiener':
            denoised_left = denoiser_left.apply_wiener_filter(left_channel)
            denoised_right = denoiser_right.apply_wiener_filter(right_channel)
        elif algorithm == 'spectral':
            denoised_left = denoiser_left.spectral_subtraction_with_floor(left_channel)
            denoised_right = denoiser_right.spectral_subtraction_with_floor(right_channel)
        elif algorithm == 'wavelet':
            denoised_left = denoiser_left.wavelet_denoise(left_channel)
            denoised_right = denoiser_right.wavelet_denoise(right_channel)
        elif algorithm == 'adaptive':
            from src.noise_generator import NoiseGenerator
            noise_gen = NoiseGenerator(sample_rate=self.sample_rate)
            
            noise_left, _ = noise_gen.add_noise(
                left_channel, noise_type=noise_type, snr_db=snr_db
            )
            noise_right, _ = noise_gen.add_noise(
                right_channel, noise_type=noise_type, snr_db=snr_db
            )
            
            denoised_left = denoiser_left.adaptive_noise_cancellation(
                left_channel, noise_left
            )
            denoised_right = denoiser_right.adaptive_noise_cancellation(
                right_channel, noise_right
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        return denoised_left, denoised_right
    
    def compare_channels(self, multichannel_signal: np.ndarray) -> Dict[str, np.ndarray]:
        """Compare characteristics of different channels.
        
        Args:
            multichannel_signal: Multi-channel audio signal
            
        Returns:
            Dictionary with channel statistics
        """
        n_samples, n_channels = multichannel_signal.shape
        
        channel_stats = {}
        
        for ch in range(n_channels):
            channel_signal = multichannel_signal[:, ch]
            
            stats = {
                'mean': np.mean(channel_signal),
                'std': np.std(channel_signal),
                'max': np.max(channel_signal),
                'min': np.min(channel_signal),
                'rms': np.sqrt(np.mean(channel_signal ** 2))
            }
            
            channel_stats[f'channel_{ch}'] = stats
        
        return channel_stats
    
    def mix_channels(self, channels: List[np.ndarray],
                  weights: Optional[List[float]] = None) -> np.ndarray:
        """Mix multiple channels with optional weights.
        
        Args:
            channels: List of channel signals
            weights: Optional weights for each channel (default: equal weights)
            
        Returns:
            Mixed audio signal
        """
        if weights is None:
            weights = [1.0 / len(channels)] * len(channels)
        
        # Validate weights (验证权重）
        if len(weights) != len(channels):
            raise ValueError("Number of weights must match number of channels")
        
        if abs(sum(weights) - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        
        # Mix channels (混合声道）
        mixed = np.zeros_like(channels[0])
        
        for ch, (channel_signal, weight) in enumerate(zip(channels, weights)):
            mixed += weight * channel_signal
        
        return mixed
    
    def separate_channels(self, multichannel_signal: np.ndarray,
                       method: str = 'mid_side') -> Dict[str, np.ndarray]:
        """Separate channels into different representations.
        
        Args:
            multichannel_signal: Multi-channel audio signal
            method: Separation method
                     ('mid_side', 'lr_balance', 'phase_inversion')
            
        Returns:
            Dictionary with separated channel representations
        """
        n_samples, n_channels = multichannel_signal.shape
        
        if n_channels != 2:
            raise ValueError("Channel separation requires stereo input (2 channels)")
        
        left = multichannel_signal[:, 0]
        right = multichannel_signal[:, 1]
        
        if method == 'mid_side':
            # Mid-Side encoding (Mid-Side编码）
            mid = (left + right) / 2
            side = (left - right) / 2
            
            return {'mid': mid, 'side': side}
        
        elif method == 'lr_balance':
            # L-R balance adjustment (L-R平衡调整）
            balance = (np.mean(np.abs(left)) - np.mean(np.abs(right))) / 2
            
            left_balanced = left - balance
            right_balanced = right + balance
            
            return {'left': left_balanced, 'right': right_balanced}
        
        elif method == 'phase_inversion':
            # Phase inversion for center channel extraction (相位反转用于中心声道提取）
            center = (left + right) / 2
            
            return {'center': center}
        
        else:
            raise ValueError(f"Unknown separation method: {method}")


class AudioFormatConverter:
    """Audio format conversion utilities."""
    
    @staticmethod
    def mono_to_stereo(mono_signal: np.ndarray) -> np.ndarray:
        """Convert mono signal to stereo.
        
        Args:
            mono_signal: Mono audio signal
            
        Returns:
            Stereo audio signal with same content in both channels
        """
        stereo = np.stack([mono_signal, mono_signal], axis=1)
        return stereo
    
    @staticmethod
    def stereo_to_mono(stereo_signal: np.ndarray,
                      method: str = 'average') -> np.ndarray:
        """Convert stereo signal to mono.
        
        Args:
            stereo_signal: Stereo audio signal with shape (n_samples, 2)
            method: Conversion method ('average', 'left', 'right', 'mid')
            
        Returns:
            Mono audio signal
        """
        if len(stereo_signal.shape) != 2 or stereo_signal.shape[1] != 2:
            raise ValueError("Input must be stereo signal with shape (n_samples, 2)")
        
        left = stereo_signal[:, 0]
        right = stereo_signal[:, 1]
        
        if method == 'average':
            # Average of both channels (两个声道的平均）
            mono = (left + right) / 2
        
        elif method == 'left':
            # Use only left channel (仅使用左声道）
            mono = left
        
        elif method == 'right':
            # Use only right channel (仅使用右声道）
            mono = right
        
        elif method == 'mid':
            # Use mid channel (使用中声道）
            mono = (left + right) / 2
        
        else:
            raise ValueError(f"Unknown conversion method: {method}")
        
        return mono
    
    @staticmethod
    def resample_audio(audio_signal: np.ndarray,
                     original_rate: int,
                     target_rate: int) -> np.ndarray:
        """Resample audio to different sample rate.
        
        Args:
            audio_signal: Input audio signal
            original_rate: Original sample rate
            target_rate: Target sample rate
            
        Returns:
            Resampled audio signal
        """
        try:
            import librosa
            resampled = librosa.resample(audio_signal, 
                                      orig_sr=original_rate,
                                      target_sr=target_rate)
            return resampled
        except ImportError:
            # Fallback to scipy if librosa not available (如果librosa不可用则使用scipy后备）
            from scipy import signal
            number_of_samples = round(len(audio_signal) * float(target_rate) / original_rate)
            resampled = signal.resample(audio_signal, number_of_samples)
            return resampled


# Example usage (使用示例）
if __name__ == '__main__':
    print("Multi-Channel Audio Support Module (多声道音频支持模块)")
    print("=" * 60)
    print()
    print("This module provides multi-channel audio processing capabilities.")
    print("本模块提供多声道音频处理能力。")
    print()
    print("Features (功能）:")
    print("  - Multi-channel denoising (多声道降噪）")
    print("  - Stereo processing (立体声处理）")
    print("  - Channel comparison (声道比较）")
    print("  - Channel mixing (声道混合）")
    print("  - Channel separation (声道分离）")
    print("  - Audio format conversion (音频格式转换）")
    print()
    print("Usage (用法）:")
    print("  from multi_channel_audio import MultiChannelDenoisingSystem")
    print("  system = MultiChannelDenoisingSystem(channels=2)")
    print("  denoised = system.process_multichannel(stereo_signal)")
    print("  left, right = system.process_stereo(left_channel, right_channel)")
    print()
    print("Note: Supports mono (1 channel) and stereo (2 channels) audio.")
    print("注意：支持单声道（1个声道）和立体声（2个声道）音频。")
    print("=" * 60)
