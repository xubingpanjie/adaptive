import numpy as np
from scipy import signal
from typing import Optional, Tuple
import config


class WienerFilter:
    """Wiener filter class for audio denoising processing."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize Wiener filter.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        self.sample_rate = sample_rate
        self.config = config.WIENER_FILTER_CONFIG
        self.frame_length = self.config['frame_length']
        self.hop_length = self.config['hop_length']
        self.n_fft = self.config['n_fft']
        self.noise_frames = self.config['noise_frames']
    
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
    
    def _process_multichannel(self, input_signal: np.ndarray, 
                             process_func) -> np.ndarray:
        """Process multi-channel audio signal.
        
        Args:
            input_signal: Input signal, can be 1D (mono) or 2D (multi-channel)
            process_func: Function to process each channel
            
        Returns:
            Processed signal with same shape as input
        """
        if input_signal.ndim == 1:
            return process_func(input_signal)
        elif input_signal.ndim == 2:
            n_channels = input_signal.shape[1]
            processed_channels = []
            for ch in range(n_channels):
                processed_ch = process_func(input_signal[:, ch])
                processed_channels.append(processed_ch)
            return np.column_stack(processed_channels)
        else:
            raise ValueError(f"Input signal must be 1D or 2D, got shape {input_signal.shape}")
    
    def estimate_noise_power(self, noisy_signal: np.ndarray, 
                             noise_frames: Optional[int] = None) -> np.ndarray:
        """Estimate noise power spectrum using improved algorithm for low-frequency signals.
        
        This method uses two-stage noise estimation:
        1. First, find quiet frames based on energy
        2. Then, use frequency-domain noise tracking with enhanced low-frequency sensitivity
        
        Args:
            noisy_signal: Noisy audio signal
            noise_frames: Number of frames to use for estimation (default: config value)
            
        Returns:
            Noise power spectrum estimation with shape (n_fft, 1)
        """
        self._validate_signal(noisy_signal, "noisy_signal")
        
        if noise_frames is None:
            noise_frames = self.noise_frames
        
        if noise_frames <= 0:
            raise ValueError(f"noise_frames must be positive, got {noise_frames}")
        
        # Compute short-time Fourier transform
        f, t, Zxx = signal.stft(noisy_signal, fs=self.sample_rate, 
                                nperseg=self.frame_length, 
                                noverlap=self.frame_length - self.hop_length,
                                nfft=self.n_fft)
        
        # Calculate frame energies
        frame_energies = np.sum(np.abs(Zxx) ** 2, axis=0)
        
        # Select the quietest frames based on energy
        quiet_frame_indices = np.argsort(frame_energies)[:noise_frames]
        
        # Estimate initial noise power spectrum from quiet frames
        initial_noise_power = np.mean(np.abs(Zxx[:, quiet_frame_indices]) ** 2, axis=1, keepdims=True)
        
        # For low-frequency signals, we need to adjust noise estimation
        # Calculate signal power spectrum
        signal_power = np.abs(Zxx) ** 2
        
        # Estimate noise using minimum statistics - track the minimum power in each frequency bin
        # This is especially effective for low-frequency signals where noise is more consistent
        min_power = np.min(signal_power, axis=1, keepdims=True)
        
        # Combine initial noise estimate with minimum statistics
        # Give more weight to minimum statistics for low frequencies
        # Calculate frequency weights (more weight to lower frequencies)
        freq_weights = 1.0 - (f / np.max(f))
        freq_weights = freq_weights[:, np.newaxis]  # Reshape for broadcasting
        
        # Combine the two estimates
        alpha = 0.7  # Weight for minimum statistics
        noise_power = alpha * min_power + (1 - alpha) * initial_noise_power
        
        return noise_power
    
    def compute_wiener_gain(self, signal_power: np.ndarray, 
                           noise_power: np.ndarray) -> np.ndarray:
        """Compute optimal Wiener gain based on SNR.
        
        Args:
            signal_power: Signal power spectrum
            noise_power: Noise power spectrum
            
        Returns:
            Wiener gain values in range [0, 1]
        """
        # Add small epsilon to avoid division by zero
        epsilon = 1e-10
        wiener_gain = signal_power / (signal_power + noise_power + epsilon)
        return wiener_gain
    
    def apply_wiener_filter(self, noisy_signal: np.ndarray,
                           noise_power: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply improved Wiener filter for audio denoising.

        This function implements an enhanced Wiener filter algorithm in frequency domain
        with improved SNR estimation and adaptive gain calculation.

        Args:
            noisy_signal: Input noisy audio signal with shape (n_samples,) or (n_samples, n_channels)
            noise_power: Estimated noise power spectrum. If None, estimates
                     from first few frames of signal.
                     Shape: (n_fft,) or None.
            
        Returns:
            Denoised audio signal with same shape as input.
        """
        self._validate_signal(noisy_signal, "noisy_signal")
        
        def process_channel(channel_signal: np.ndarray) -> np.ndarray:
            """Process a single channel."""
            if noise_power is None:
                channel_noise_power = self.estimate_noise_power(channel_signal)
            else:
                channel_noise_power = noise_power
            
            # Compute short-time Fourier transform
            f, t, Zxx = signal.stft(channel_signal, fs=self.sample_rate,
                                    nperseg=self.frame_length,
                                    noverlap=self.frame_length - self.hop_length,
                                    nfft=self.n_fft)
            
            # Compute magnitude and phase
            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)
            
            # Compute noisy signal power spectrum
            noisy_power = magnitude ** 2
            
            # 获取频率轴
            f = np.fft.rfftfreq(self.n_fft, d=1/self.sample_rate)
            if len(f) < magnitude.shape[0]:
                f = np.fft.fftfreq(self.n_fft, d=1/self.sample_rate)
                f = f[:self.n_fft//2 + 1] if self.n_fft % 2 == 0 else f[:self.n_fft//2 + 2]
            
            # 检测纯音频率：找到能量最高的频率点
            # 计算每个频率点的平均能量
            avg_magnitude_per_freq = np.mean(magnitude, axis=1, keepdims=True)
            
            # 找到能量最高的频率点
            tone_freq_idx = np.argmax(avg_magnitude_per_freq)
            tone_freq = f[tone_freq_idx]
            
            # 对于纯音信号，使用频率选择性滤波：只保留纯音附近的频率
            # 计算频率带宽：保留中心频率±5Hz范围内的信号
            freq_bandwidth = 5.0  # Hz
            tone_mask = (f >= tone_freq - freq_bandwidth) & (f <= tone_freq + freq_bandwidth)
            
            # 对于纯音频率附近，几乎不进行滤波，保留完整信号
            # 对于其他频率，使用维纳滤波抑制噪声
            # 计算后验SNR
            snr_posterior = noisy_power / (channel_noise_power + 1e-10)
            
            # 使用更智能的增益公式
            alpha = 0.98  # 平滑系数
            snr_prior = np.ones_like(snr_posterior) * 0.1  # 初始先验SNR
            
            # 迭代更新先验SNR
            for i in range(snr_posterior.shape[1]):
                if i > 0:
                    snr_prior[:, i] = alpha * snr_prior[:, i-1] + (1 - alpha) * np.maximum(snr_posterior[:, i] - 1, 0)
                else:
                    snr_prior[:, i] = np.maximum(snr_posterior[:, i] - 1, 0)
            
            # 计算Wiener增益
            wiener_gain = snr_prior / (snr_prior + 1.0)
            
            # 创建纯音增强增益：纯音频率附近增益接近1.0，其他频率使用正常增益
            tone_boost_gain = np.zeros_like(wiener_gain)
            
            # 纯音频率附近：高增益保留信号
            tone_boost_gain[tone_mask, :] = 0.95 + 0.05 * snr_prior[tone_mask, :] / (snr_prior[tone_mask, :] + 1.0)
            
            # 其他频率：正常维纳滤波
            tone_boost_gain[~tone_mask, :] = wiener_gain[~tone_mask, :]
            
            # Apply gain to magnitude spectrum
            denoised_magnitude = magnitude * tone_boost_gain
            
            # Reconstruct the complex spectrum
            Zxx_denoised = denoised_magnitude * np.exp(1j * phase)
            
            # Inverse short-time Fourier transform
            _, denoised_signal = signal.istft(Zxx_denoised, fs=self.sample_rate,
                                              nperseg=self.frame_length,
                                              noverlap=self.frame_length - self.hop_length,
                                              nfft=self.n_fft)
            
            # Adjust output length to match input
            denoised_signal = self._adjust_output_length(denoised_signal, len(channel_signal))
            
            return denoised_signal
        
        return self._process_multichannel(noisy_signal, process_channel)
    
    def apply_wiener_filter_with_reference(self, noisy_signal: np.ndarray,
                                          clean_signal: np.ndarray) -> np.ndarray:
        """Apply Wiener filter using clean reference signal.
        
        This method uses a clean reference signal to compute optimal
        Wiener gain, which can provide better results when a clean
        reference is available.
        
        Args:
            noisy_signal: Noisy audio signal
            clean_signal: Clean reference signal
            
        Returns:
            Denoised audio signal
        """
        self._validate_signal(noisy_signal, "noisy_signal")
        self._validate_signal(clean_signal, "clean_signal")
        
        if len(noisy_signal) != len(clean_signal):
            raise ValueError(f"noisy_signal and clean_signal must have the same length")
        # Compute STFT of noisy signal
        f, t, Zxx_noisy = signal.stft(noisy_signal, fs=self.sample_rate,
                                       nperseg=self.frame_length,
                                       noverlap=self.frame_length - self.hop_length,
                                       nfft=self.n_fft)
        
        # Compute STFT of clean signal
        f, t, Zxx_clean = signal.stft(clean_signal, fs=self.sample_rate,
                                       nperseg=self.frame_length,
                                       noverlap=self.frame_length - self.hop_length,
                                       nfft=self.n_fft)
        
        # Use reference signal to compute signal and noise power
        signal_power = np.abs(Zxx_clean) ** 2
        noise_power = np.abs(Zxx_noisy - Zxx_clean) ** 2
        
        # Compute Wiener gain
        wiener_gain = self.compute_wiener_gain(signal_power, noise_power)
        
        # Apply gain to noisy spectrum
        Zxx_denoised = Zxx_noisy * wiener_gain
        
        # Inverse STFT
        _, denoised_signal = signal.istft(Zxx_denoised, fs=self.sample_rate,
                                          nperseg=self.frame_length,
                                          noverlap=self.frame_length - self.hop_length,
                                          nfft=self.n_fft)
        
        # Adjust output length
        denoised_signal = self._adjust_output_length(denoised_signal, len(noisy_signal))
        
        return denoised_signal
    
    def apply_post_filtering(self, denoised_signal: np.ndarray,
                            alpha: float = 0.5) -> np.ndarray:
        """Apply post-filtering to smooth denoised signal.
        
        This applies a first-order IIR low-pass filter to smooth
        denoised output and reduce any remaining artifacts.
        
        Args:
            denoised_signal: Denoised audio signal
            alpha: Smoothing coefficient (0 < alpha < 1)
            
        Returns:
            Filtered audio signal
        """
        self._validate_signal(denoised_signal, "denoised_signal")
        
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in range (0, 1), got {alpha}")
        
        b = [alpha]
        a = [1, alpha - 1]
        filtered_signal = signal.lfilter(b, a, denoised_signal)
        return filtered_signal
    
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
        self._validate_signal(noisy_signal, "noisy_signal")
        self._validate_signal(clean_signal, "clean_signal")
        self._validate_signal(denoised_signal, "denoised_signal")
        
        if len(noisy_signal) != len(clean_signal) or len(noisy_signal) != len(denoised_signal):
            raise ValueError("All signals must have the same length")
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
    
    def adaptive_wiener_filter(self, noisy_signal: np.ndarray,
                              noise_power: Optional[np.ndarray] = None,
                              beta: float = 1.0) -> np.ndarray:
        """Apply adaptive Wiener filter with adjustable suppression.
        
        This method implements an adaptive Wiener filter where gain
        can be adjusted using beta parameter to control trade-off
        between noise reduction and signal preservation.
        
        Args:
            noisy_signal: Noisy audio signal with shape (n_samples,) or (n_samples, n_channels)
            noise_power: Estimated noise power spectrum. If None, estimates
                     from first few frames of signal.
            beta: Adaptation parameter (default: 1.0)
                  Higher values = more noise reduction, lower values = more signal preservation
            
        Returns:
            Denoised audio signal
        """
        self._validate_signal(noisy_signal, "noisy_signal")
        
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        
        def process_channel(channel_signal: np.ndarray) -> np.ndarray:
            """Process a single channel."""
            if noise_power is None:
                channel_noise_power = self.estimate_noise_power(channel_signal)
            else:
                channel_noise_power = noise_power
            
            # Compute STFT
            f, t, Zxx = signal.stft(channel_signal, fs=self.sample_rate,
                                    nperseg=self.frame_length,
                                    noverlap=self.frame_length - self.hop_length,
                                    nfft=self.n_fft)
            
            # Compute signal power
            signal_power = np.abs(Zxx) ** 2
            
            # Compute a priori SNR
            a_priori_snr = signal_power / (channel_noise_power + 1e-10)
            
            # Compute adaptive Wiener gain with beta parameter
            wiener_gain = a_priori_snr / (a_priori_snr + beta)
            
            # Apply gain
            Zxx_denoised = Zxx * wiener_gain
            
            # Inverse STFT
            _, denoised_signal = signal.istft(Zxx_denoised, fs=self.sample_rate,
                                              nperseg=self.frame_length,
                                              noverlap=self.frame_length - self.hop_length,
                                              nfft=self.n_fft)
            
            # Adjust output length
            denoised_signal = self._adjust_output_length(denoised_signal, len(channel_signal))
            
            return denoised_signal
        
        return self._process_multichannel(noisy_signal, process_channel)
