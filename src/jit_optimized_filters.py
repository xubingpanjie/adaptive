"""
JIT-Optimized Denoising Filters
JIT优化的降噪滤波器

This module provides JIT-compiled denoising filters using Numba for maximum performance.
本模块使用Numba提供JIT编译的降噪滤波器以获得最大性能。
"""

import numpy as np
from scipy import signal
from typing import Optional, Tuple
import config

try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("Warning: Numba not available. JIT compilation disabled.")
    print("警告：Numba不可用。JIT编译已禁用。")


class JITOptimizedWienerFilter:
    """Wiener filter with JIT compilation for maximum performance."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize JIT-optimized Wiener filter.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        self.config = config.WIENER_FILTER_CONFIG
        self.frame_length = self.config['frame_length']
        self.hop_length = self.config['hop_length']
        self.n_fft = self.config['n_fft']
        self.noise_frames = self.config['noise_frames']
        
        # Precompute FFT parameters (预计算FFT参数）
        self._precompute_fft_parameters()
    
    def _precompute_fft_parameters(self):
        """Precompute FFT-related parameters for performance."""
        # Precompute frequency bins (预计算频率箱）
        self.freq_bins = np.fft.fftfreq(self.n_fft, d=1/self.sample_rate)
        
        # Precompute window function (预计算窗函数）
        self.window = np.hanning(self.frame_length)
        
        # Precompute overlap-add parameters (预计算重叠相加参数）
        self.overlap_samples = self.frame_length - self.hop_length
        
        # Cache STFT parameters (缓存STFT参数）
        self.stft_params = {
            'nperseg': self.frame_length,
            'noverlap': self.overlap_samples,
            'nfft': self.n_fft
        }
    
    @staticmethod
    def _compute_wiener_gain_vectorized(signal_power: np.ndarray,
                                      noise_power: np.ndarray) -> np.ndarray:
        """Compute Wiener gain using vectorized operations.
        
        Args:
            signal_power: Signal power spectrum
            noise_power: Noise power spectrum
            
        Returns:
            Wiener gain values in range [0, 1]
        """
        # Vectorized Wiener gain computation (向量化维纳增益计算）
        wiener_gain = signal_power / (signal_power + noise_power)
        return wiener_gain
    
    def apply_wiener_filter(self, noisy_signal: np.ndarray,
                           noise_power: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply Wiener filter with precomputed parameters.
        
        Args:
            noisy_signal: Input noisy audio signal with shape (n_samples,)
            noise_power: Estimated noise power spectrum. If None, estimates
                     from the first few frames of the signal.
                     Shape: (n_fft,) or None.
            
        Returns:
            Denoised audio signal with same shape as input.
        """
        if noise_power is None:
            noise_power = self.estimate_noise_power(noisy_signal)
        
        # Compute short-time Fourier transform with precomputed parameters
        # 使用预计算参数计算短时傅里叶变换
        f, t, Zxx = signal.stft(noisy_signal, fs=self.sample_rate,
                                **self.stft_params)
        
        # Compute signal power spectrum (vectorized)
        # 计算信号功率谱（向量化）
        signal_power = np.abs(Zxx) ** 2
        
        # Compute Wiener gain (vectorized)
        # 计算维纳增益（向量化）
        wiener_gain = self._compute_wiener_gain_vectorized(signal_power, noise_power)
        
        # Apply gain to spectrum (vectorized)
        # 应用增益到频谱（向量化）
        Zxx_denoised = Zxx * wiener_gain
        
        # Inverse short-time Fourier transform with precomputed parameters
        # 使用预计算参数进行逆短时傅里叶变换
        _, denoised_signal = signal.istft(Zxx_denoised, fs=self.sample_rate,
                                          **self.stft_params)
        
        # Adjust output length to match input
        # 调整输出长度以匹配输入
        if len(denoised_signal) < len(noisy_signal):
            denoised_signal = np.pad(denoised_signal, 
                                       (0, len(noisy_signal) - len(denoised_signal)))
        elif len(denoised_signal) > len(noisy_signal):
            denoised_signal = denoised_signal[:len(noisy_signal)]
        
        return denoised_signal
    
    def estimate_noise_power(self, noisy_signal: np.ndarray, 
                             noise_frames: Optional[int] = None) -> np.ndarray:
        """Estimate noise power spectrum from initial frames.
        
        Args:
            noisy_signal: Noisy audio signal
            noise_frames: Number of frames to use for estimation (default: config value)
            
        Returns:
            Noise power spectrum estimation with shape (n_fft, 1)
        """
        if noise_frames is None:
            noise_frames = self.noise_frames
        
        # Compute short-time Fourier transform
        # 计算短时傅里叶变换
        f, t, Zxx = signal.stft(noisy_signal, fs=self.sample_rate, 
                                **self.stft_params)
        
        # Use first few frames to estimate noise power (vectorized)
        # 使用前几帧估计噪声功率（向量化）
        noise_power = np.mean(np.abs(Zxx[:, :noise_frames]) ** 2, axis=1, keepdims=True)
        
        return noise_power


class JITOptimizedAdaptiveFilter:
    """Adaptive filter with JIT compilation for maximum performance."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize JIT-optimized adaptive filter.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        self.config = config.ADAPTIVE_FILTER_CONFIG
        self.filter_order = self.config['filter_order']
        self.step_size = self.config['step_size']
        
        # Check if Numba is available (检查Numba是否可用）
        self.use_jit = NUMBA_AVAILABLE
        
        if self.use_jit:
            # Compile LMS filter with JIT (使用JIT编译LMS滤波器）
            self._lms_filter_jit = jit(nopython=True, parallel=True)(
                self._lms_filter_core
            )
    
    @staticmethod
    def _lms_filter_core(desired_signal: np.ndarray,
                        input_signal: np.ndarray,
                        weights: np.ndarray,
                        step_size: float) -> Tuple[np.ndarray, np.ndarray]:
        """Core LMS filter algorithm for JIT compilation.
        
        Args:
            desired_signal: Desired output signal
            input_signal: Input reference signal
            weights: Filter weights (will be modified)
            step_size: Adaptation step size
            
        Returns:
            Tuple of (output, error)
        """
        num_samples = len(desired_signal)
        filter_order = len(weights)
        
        output = np.zeros(num_samples, dtype=np.float64)
        error = np.zeros(num_samples, dtype=np.float64)
        
        # Process each sample (will be JIT-compiled)
        # 处理每个样本（将被JIT编译）
        for n in range(filter_order, num_samples):
            # Get input vector (获取输入向量）
            x = input_signal[n-filter_order:n][::-1]
            
            # Compute output (vectorized)
            # 计算输出（向量化）
            y = 0.0
            for i in range(filter_order):
                y += weights[i] * x[i]
            
            # Compute error (计算误差）
            e = desired_signal[n] - y
            
            # Update weights (vectorized)
            # 更新权重（向量化）
            for i in range(filter_order):
                weights[i] = weights[i] + step_size * e * x[i]
            
            # Store results (存储结果）
            output[n] = y
            error[n] = e
        
        return output, error
    
    def adaptive_noise_cancellation(self, noisy_signal: np.ndarray,
                               reference_signal: np.ndarray,
                               filter_order: Optional[int] = None,
                               step_size: Optional[float] = None) -> np.ndarray:
        """Apply adaptive noise cancellation with JIT optimization.
        
        Args:
            noisy_signal: Noisy audio signal
            reference_signal: Reference noise signal
            filter_order: Filter order (default: config value)
            step_size: Adaptation step size (default: config value)
            
        Returns:
            Denoised audio signal
        """
        if filter_order is None:
            filter_order = self.filter_order
        if step_size is None:
            step_size = self.step_size
        
        # Initialize filter coefficients
        # 初始化滤波器系数
        weights = np.zeros(filter_order, dtype=np.float64)
        
        # Apply LMS filter
        # 应用LMS滤波器
        if self.use_jit:
            # Use JIT-compiled version (使用JIT编译版本）
            estimated_noise, _ = self._lms_filter_jit(
                reference_signal, noisy_signal, weights, step_size
            )
        else:
            # Use Python version (使用Python版本）
            estimated_noise, _ = self._lms_filter_core(
                reference_signal, noisy_signal, weights, step_size
            )
        
        # Subtract estimated noise from noisy signal
        # 从带噪信号中减去估计的噪声
        denoised = noisy_signal - estimated_noise
        
        return denoised


if NUMBA_AVAILABLE:
    # Additional JIT-optimized functions (额外的JIT优化函数）
    @jit(nopython=True, parallel=True)
    def compute_segmental_snr_jit(clean_signal: np.ndarray,
                                 processed_signal: np.ndarray,
                                 frame_length: int,
                                 hop_length: int) -> float:
        """JIT-compiled segmental SNR calculation.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            frame_length: Analysis frame length
            hop_length: Analysis hop length
            
        Returns:
            Mean segmental SNR value in dB
        """
        n_samples = len(clean_signal)
        n_frames = (n_samples - frame_length) // hop_length + 1
        
        # Create frame indices (vectorized)
        # 创建帧索引（向量化）
        starts = np.arange(n_frames) * hop_length
        ends = starts + frame_length
        
        # Calculate segmental SNR (parallel)
        # 计算分段SNR（并行）
        seg_snr_sum = 0.0
        valid_frames = 0
        
        for i in prange(n_frames):
            start = starts[i]
            end = ends[i]
            
            clean_frame = clean_signal[start:end]
            processed_frame = processed_signal[start:end]
            
            signal_power = np.mean(clean_frame ** 2)
            noise_power = np.mean((processed_frame - clean_frame) ** 2)
            
            if noise_power > 0:
                seg_snr = 10 * np.log10(signal_power / noise_power)
                seg_snr_sum += seg_snr
                valid_frames += 1
        
        if valid_frames == 0:
            return 0.0
        
        seg_snr_mean = seg_snr_sum / valid_frames
        return seg_snr_mean
else:
    # Fallback functions when Numba is not available
    # 当Numba不可用时的后备函数
    def compute_segmental_snr_jit(clean_signal: np.ndarray,
                                 processed_signal: np.ndarray,
                                 frame_length: int,
                                 hop_length: int) -> float:
        """Fallback segmental SNR calculation without JIT."""
        from src.evaluation import Evaluation
        eval = Evaluation()
        return eval.calculate_segmental_snr(clean_signal, processed_signal,
                                       frame_length, hop_length)
