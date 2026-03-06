import numpy as np
import pywt
from typing import Optional, Tuple, List
import config


class WaveletDenoising:
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        self.sample_rate = sample_rate
        self.config = config.WAVELET_DENOISING_CONFIG
        self.wavelet = self.config['wavelet']
        self.level = self.config['level']
        self.threshold_mode = self.config['threshold_mode']
        self.threshold_scale = self.config['threshold_scale']
    
    def _validate_signal(self, signal: np.ndarray, signal_name: str = "signal") -> None:
        """Validate input signal.
        
        Args:
            signal: Input signal to validate
            signal_name: Name of the signal for error messages
            
        Raises:
            ValueError: If signal is invalid
        """
        if not isinstance(signal, np.ndarray):
            raise ValueError(f"{signal_name} must be a numpy array")
        if signal.size == 0:
            raise ValueError(f"{signal_name} cannot be empty")
        if not np.isfinite(signal).all():
            raise ValueError(f"{signal_name} contains NaN or infinite values")
    
    def _adjust_output_length(self, output_signal: np.ndarray, 
                              target_length: int) -> np.ndarray:
        """Adjust output signal length to match target.
        
        Args:
            output_signal: Output signal to adjust
            target_length: Target length
            
        Returns:
            Adjusted signal with correct length
        """
        if len(output_signal) < target_length:
            return np.pad(output_signal, (0, target_length - len(output_signal)))
        elif len(output_signal) > target_length:
            return output_signal[:target_length]
        return output_signal
    
    def universal_threshold(self, coefficients: List[np.ndarray], 
                           sigma: Optional[float] = None) -> float:
        """Compute universal threshold for wavelet denoising.
        
        Args:
            coefficients: Wavelet coefficients
            sigma: Noise estimate (default: median-based estimation)
            
        Returns:
            Threshold value
        """
        if sigma is None:
            detail_coeffs = coefficients[1:]
            flattened = np.concatenate([c.flatten() for c in detail_coeffs])
            sigma = np.median(np.abs(flattened)) / 0.6745
        
        n = sum(c.size for c in coefficients[1:])
        threshold = sigma * np.sqrt(2 * np.log(n))
        
        return threshold
    
    def sure_threshold(self, coefficients: List[np.ndarray]) -> float:
        """Compute SURE threshold for wavelet denoising.
        
        Args:
            coefficients: Wavelet coefficients
            
        Returns:
            Threshold value
        """
        detail_coeffs = coefficients[1:]
        flattened = np.concatenate([c.flatten() for c in detail_coeffs])
        
        sigma = np.median(np.abs(flattened)) / 0.6745
        n = len(flattened)
        
        sorted_abs = np.sort(np.abs(flattened))
        risk = np.zeros(n)
        
        for i in range(n):
            threshold = sorted_abs[i]
            soft = np.minimum(sorted_abs, threshold)
            risk[i] = (n - 2 * np.sum(sorted_abs <= threshold) + 
                      np.sum(soft ** 2) + sigma ** 2 * (n - i))
        
        min_idx = np.argmin(risk)
        threshold = sorted_abs[min_idx]
        
        return threshold
    
    def bayes_threshold(self, coefficients: List[np.ndarray]) -> float:
        """Compute Bayes threshold for wavelet denoising.
        
        Args:
            coefficients: Wavelet coefficients
            
        Returns:
            Threshold value
        """
        detail_coeffs = coefficients[1:]
        flattened = np.concatenate([c.flatten() for c in detail_coeffs])
        
        sigma = np.median(np.abs(flattened)) / 0.6745
        threshold = sigma * np.sqrt(np.log(len(flattened)))
        
        return threshold
    
    def apply_threshold(self, coefficients: List[np.ndarray], 
                       threshold: float,
                       mode: str = 'soft') -> List[np.ndarray]:
        """Apply thresholding to wavelet coefficients.
        
        Args:
            coefficients: Wavelet coefficients
            threshold: Threshold value
            mode: Thresholding mode ('soft', 'hard', 'garrote')
            
        Returns:
            Thresholded coefficients
        """
        thresholded_coeffs = [coefficients[0]]
        
        for coeff in coefficients[1:]:
            if mode == 'soft':
                thresholded = np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
            elif mode == 'hard':
                thresholded = coeff * (np.abs(coeff) > threshold)
            elif mode == 'garrote':
                epsilon = 1e-10
                thresholded = coeff * (1 - (threshold / (np.abs(coeff) + epsilon)) ** 2)
            else:
                raise ValueError(f"Unknown threshold mode: {mode}")
            
            thresholded_coeffs.append(thresholded)
        
        return thresholded_coeffs
    
    def wavelet_denoise(self, signal: np.ndarray,
                       wavelet: Optional[str] = None,
                       level: Optional[int] = None,
                       threshold: Optional[float] = None,
                       threshold_mode: Optional[str] = None,
                       threshold_scale: Optional[float] = None) -> np.ndarray:
        """Apply wavelet denoising to signal.
        
        Args:
            signal: Input audio signal
            wavelet: Wavelet type (default: config value)
            level: Decomposition level (default: config value)
            threshold: Threshold value (default: auto-computed)
            threshold_mode: Thresholding mode (default: config value)
            threshold_scale: Threshold scaling factor (default: config value)
            
        Returns:
            Denoised signal
        """
        self._validate_signal(signal, "signal")
        
        if wavelet is None:
            wavelet = self.wavelet
        if level is None:
            level = self.level
        if threshold_mode is None:
            threshold_mode = self.threshold_mode
        if threshold_scale is None:
            threshold_scale = self.threshold_scale
        
        if level <= 0:
            raise ValueError(f"level must be positive, got {level}")
        if threshold_scale <= 0:
            raise ValueError(f"threshold_scale must be positive, got {threshold_scale}")
        if threshold_mode not in ['soft', 'hard', 'garrote']:
            raise ValueError(f"threshold_mode must be one of ['soft', 'hard', 'garrote'], got {threshold_mode}")
        
        max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
        if level > max_level:
            level = max_level
        
        coeffs = pywt.wavedec(signal, wavelet, level=level)
        
        # 使用通用阈值
        if threshold is None:
            threshold = self.universal_threshold(coeffs)
        
        threshold = threshold * threshold_scale
        
        thresholded_coeffs = self.apply_threshold(coeffs, threshold, threshold_mode)
        
        denoised_signal = pywt.waverec(thresholded_coeffs, wavelet)
        
        denoised_signal = self._adjust_output_length(denoised_signal, len(signal))
        
        return denoised_signal
    
    def adaptive_wavelet_denoise(self, signal: np.ndarray,
                                wavelet: Optional[str] = None,
                                level: Optional[int] = None,
                                threshold_mode: Optional[str] = None) -> np.ndarray:
        """Apply adaptive wavelet denoising with level-dependent thresholds.
        
        Args:
            signal: Input audio signal
            wavelet: Wavelet type (default: config value)
            level: Decomposition level (default: config value)
            threshold_mode: Thresholding mode (default: config value)
            
        Returns:
            Denoised signal
        """
        self._validate_signal(signal, "signal")
        
        if wavelet is None:
            wavelet = self.wavelet
        if level is None:
            level = self.level
        if threshold_mode is None:
            threshold_mode = self.threshold_mode
        
        if level <= 0:
            raise ValueError(f"level must be positive, got {level}")
        if threshold_mode not in ['soft', 'hard']:
            raise ValueError(f"threshold_mode must be one of ['soft', 'hard'], got {threshold_mode}")
        
        max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
        if level > max_level:
            level = max_level
        
        coeffs = pywt.wavedec(signal, wavelet, level=level)
        
        thresholded_coeffs = [coeffs[0]]
        
        for i, coeff in enumerate(coeffs[1:], 1):
            sigma = np.median(np.abs(coeff)) / 0.6745
            n = len(coeff)
            threshold = sigma * np.sqrt(2 * np.log(n))
            
            if threshold_mode == 'soft':
                thresholded = np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
            elif threshold_mode == 'hard':
                thresholded = coeff * (np.abs(coeff) > threshold)
            else:
                raise ValueError(f"Unknown threshold mode: {threshold_mode}")
            
            thresholded_coeffs.append(thresholded)
        
        denoised_signal = pywt.waverec(thresholded_coeffs, wavelet)
        
        denoised_signal = self._adjust_output_length(denoised_signal, len(signal))
        
        return denoised_signal
    
    def multilevel_wavelet_denoise(self, signal: np.ndarray,
                                  wavelet: Optional[str] = None,
                                  level: Optional[int] = None,
                                  threshold_mode: Optional[str] = None,
                                  threshold_scales: Optional[List[float]] = None) -> np.ndarray:
        """Apply multi-level wavelet denoising with different thresholds per level.
        
        Args:
            signal: Input audio signal
            wavelet: Wavelet type (default: config value)
            level: Decomposition level (default: config value)
            threshold_mode: Thresholding mode (default: config value)
            threshold_scales: List of threshold scales for each level
            
        Returns:
            Denoised signal
        """
        self._validate_signal(signal, "signal")
        
        if wavelet is None:
            wavelet = self.wavelet
        if level is None:
            level = self.level
        if threshold_mode is None:
            threshold_mode = self.threshold_mode
        if threshold_scales is None:
            threshold_scales = [1.0] * level
        
        if level <= 0:
            raise ValueError(f"level must be positive, got {level}")
        if threshold_mode not in ['soft', 'hard']:
            raise ValueError(f"threshold_mode must be one of ['soft', 'hard'], got {threshold_mode}")
        if any(scale <= 0 for scale in threshold_scales):
            raise ValueError(f"All threshold_scales must be positive, got {threshold_scales}")
        
        max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
        if level > max_level:
            level = max_level
        
        coeffs = pywt.wavedec(signal, wavelet, level=level)
        
        thresholded_coeffs = [coeffs[0]]
        
        for i, coeff in enumerate(coeffs[1:], 1):
            sigma = np.median(np.abs(coeff)) / 0.6745
            n = len(coeff)
            threshold = sigma * np.sqrt(2 * np.log(n))
            
            scale = threshold_scales[i-1] if i-1 < len(threshold_scales) else 1.0
            threshold = threshold * scale
            
            if threshold_mode == 'soft':
                thresholded = np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
            elif threshold_mode == 'hard':
                thresholded = coeff * (np.abs(coeff) > threshold)
            else:
                raise ValueError(f"Unknown threshold mode: {threshold_mode}")
            
            thresholded_coeffs.append(thresholded)
        
        denoised_signal = pywt.waverec(thresholded_coeffs, wavelet)
        
        denoised_signal = self._adjust_output_length(denoised_signal, len(signal))
        
        return denoised_signal
    
    def compute_snr_improvement(self, noisy_signal: np.ndarray,
                               clean_signal: np.ndarray,
                               denoised_signal: np.ndarray) -> Tuple[float, float]:
        """Compute SNR improvement after denoising.
        
        Args:
            noisy_signal: Noisy audio signal
            clean_signal: Clean reference signal
            denoised_signal: Denoised audio signal
            
        Returns:
            Tuple of (snr_improvement, snr_denoised)
        """
        def compute_snr(signal, noise):
            """Helper function to compute SNR."""
            signal_power = np.mean(signal ** 2)
            noise_power = np.mean(noise ** 2)
            if noise_power == 0:
                return float('inf')
            return 10 * np.log10(signal_power / noise_power)
        
        snr_noisy = compute_snr(clean_signal, noisy_signal - clean_signal)
        snr_denoised = compute_snr(clean_signal, denoised_signal - clean_signal)
        
        snr_improvement = snr_denoised - snr_noisy
        
        return snr_improvement, snr_denoised
    
    def get_available_wavelets(self) -> List[str]:
        """Get list of available wavelets.
        
        Returns:
            List of available wavelet names
        """
        return pywt.wavelist(kind='discrete')
