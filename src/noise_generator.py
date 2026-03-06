import numpy as np
from typing import Optional, Tuple, Dict
from functools import lru_cache
import config


class NoiseGenerator:
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.noise_types = config.NOISE_TYPES
        
        # Precompute pink noise filter coefficients (预计算粉红噪声滤波器系数）
        self._pink_noise_b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
        self._pink_noise_a = np.array([1, -2.494956002, 2.017265875, -0.522189400])
        
        # Cache for noise generation (噪声生成缓存）
        self._noise_cache: Dict[str, np.ndarray] = {}
        self._cache_max_size = 10

    def _get_cached_noise(self, noise_type: str, num_samples: int) -> Optional[np.ndarray]:
        """Get noise from cache if available."""
        cache_key = f"{noise_type}_{num_samples}"
        if cache_key in self._noise_cache:
            return self._noise_cache[cache_key].copy()
        return None

    def _cache_noise(self, noise_type: str, noise: np.ndarray) -> None:
        """Cache generated noise for future use."""
        cache_key = f"{noise_type}_{len(noise)}"
        if len(self._noise_cache) >= self._cache_max_size:
            self._noise_cache.pop(next(iter(self._noise_cache)))
        self._noise_cache[cache_key] = noise.copy()

    def generate_white_noise(self, duration: float, use_cache: bool = True) -> np.ndarray:
        """Generate white noise with optional caching.
        
        Args:
            duration: Duration in seconds
            use_cache: Whether to use cached noise
            
        Returns:
            White noise array
        """
        num_samples = int(duration * self.sample_rate)
        
        if use_cache:
            cached = self._get_cached_noise('white', num_samples)
            if cached is not None:
                return cached
        
        noise = np.random.randn(num_samples)
        
        if use_cache:
            self._cache_noise('white', noise)
        
        return noise

    def generate_pink_noise(self, duration: float, use_cache: bool = True) -> np.ndarray:
        """Generate pink noise using precomputed filter coefficients.
        
        Args:
            duration: Duration in seconds
            use_cache: Whether to use cached noise
            
        Returns:
            Pink noise array
        """
        num_samples = int(duration * self.sample_rate)
        
        if use_cache:
            cached = self._get_cached_noise('pink', num_samples)
            if cached is not None:
                return cached
        
        white_noise = np.random.randn(num_samples)
        
        from scipy import signal
        pink_noise = signal.lfilter(self._pink_noise_b, self._pink_noise_a, white_noise)
        
        if use_cache:
            self._cache_noise('pink', pink_noise)
        
        return pink_noise

    def generate_environmental_noise(self, duration: float, 
                                      complexity: float = 0.5,
                                      use_cache: bool = True) -> np.ndarray:
        """Generate environmental noise as mixture of white and pink noise.
        
        Args:
            duration: Duration in seconds
            complexity: Mixing factor (0=pure white, 1=pure pink)
            use_cache: Whether to use cached noise
            
        Returns:
            Environmental noise array
        """
        num_samples = int(duration * self.sample_rate)
        
        if use_cache:
            cached = self._get_cached_noise(f'env_{complexity:.2f}', num_samples)
            if cached is not None:
                return cached
        
        white = self.generate_white_noise(duration, use_cache=False)
        pink = self.generate_pink_noise(duration, use_cache=False)
        
        if len(pink) < num_samples:
            pink = np.pad(pink, (0, num_samples - len(pink)))
        
        env_noise = (1 - complexity) * white + complexity * pink
        
        if use_cache:
            self._cache_noise(f'env_{complexity:.2f}', env_noise)
        
        return env_noise

    def add_noise(self, clean_signal: np.ndarray, 
                  noise_type: str = 'white',
                  snr_db: float = config.DEFAULT_SNR,
                  noise_signal: Optional[np.ndarray] = None,
                  use_cache: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Add noise to clean signal with specified SNR.
        
        Args:
            clean_signal: Clean audio signal
            noise_type: Type of noise to add
            snr_db: Target signal-to-noise ratio in dB
            noise_signal: Optional pre-generated noise signal
            use_cache: Whether to use cached noise
            
        Returns:
            Tuple of (noisy_signal, scaled_noise)
        """
        if noise_type not in self.noise_types:
            raise ValueError(f"Unsupported noise type: {noise_type}. "
                           f"Available types: {list(self.noise_types.keys())}")
        
        is_multichannel = len(clean_signal.shape) > 1
        if is_multichannel:
            n_channels = clean_signal.shape[1]
            clean_mono = clean_signal[:, 0]
        else:
            clean_mono = clean_signal
        
        if noise_signal is None:
            duration = len(clean_mono) / self.sample_rate
            if noise_type == 'white':
                noise = self.generate_white_noise(duration, use_cache=use_cache)
            elif noise_type == 'pink':
                noise = self.generate_pink_noise(duration, use_cache=use_cache)
            elif noise_type == 'environment':
                noise = self.generate_environmental_noise(duration, use_cache=use_cache)
            else:
                raise ValueError(f"Unknown noise type: {noise_type}")
        else:
            noise = noise_signal
            if len(noise) < len(clean_mono):
                noise = np.pad(noise, (0, len(clean_mono) - len(noise)))
            elif len(noise) > len(clean_mono):
                noise = noise[:len(clean_mono)]
        
        signal_power = np.mean(clean_mono ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            raise ValueError("Noise power is zero")
        
        target_noise_power = signal_power / (10 ** (snr_db / 10))
        scaling_factor = np.sqrt(target_noise_power / noise_power)
        
        scaled_noise = noise * scaling_factor
        
        if is_multichannel:
            scaled_noise_multichannel = np.column_stack([scaled_noise] * n_channels)
            noisy_signal = clean_signal + scaled_noise_multichannel
        else:
            noisy_signal = clean_signal + scaled_noise
        
        actual_snr = 10 * np.log10(signal_power / np.mean(scaled_noise ** 2))
        
        return noisy_signal, scaled_noise

    def calculate_snr(self, signal: np.ndarray, noise: np.ndarray) -> float:
        """Calculate signal-to-noise ratio in dB.
        
        Args:
            signal: Signal array
            noise: Noise array
            
        Returns:
            SNR in dB
        """
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr_db = 10 * np.log10(signal_power / noise_power)
        return snr_db

    def generate_noise_profile(self, duration: float, 
                               noise_types: list = ['white', 'pink', 'environment'],
                               snr_levels: list = [0, 5, 10, 15, 20]) -> dict:
        """Generate noise profile for testing.
        
        Args:
            duration: Duration in seconds
            noise_types: List of noise types to include
            snr_levels: List of SNR levels to include
            
        Returns:
            Dictionary containing noise profile
        """
        profile = {}
        
        for noise_type in noise_types:
            profile[noise_type] = {}
            for snr in snr_levels:
                profile[noise_type][f'SNR_{snr}dB'] = {
                    'noise_type': noise_type,
                    'snr_db': snr,
                    'duration': duration
                }
        
        return profile

    def clear_cache(self) -> None:
        """Clear noise cache."""
        self._noise_cache.clear()
