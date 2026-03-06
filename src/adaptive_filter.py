import numpy as np
from typing import Optional, Tuple
import config


class AdaptiveFilter:
    """Adaptive filter for audio denoising."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize adaptive filter.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        
        self.sample_rate = sample_rate
        self.config = config.ADAPTIVE_FILTER_CONFIG
        self.filter_order = self.config['filter_order']
        self.step_size = self.config['step_size']
        self.algorithm = self.config['algorithm']
    
    def _validate_signals(self, signal1: np.ndarray, signal2: np.ndarray,
                        name1: str = "signal1", name2: str = "signal2") -> None:
        """Validate input signals.
        
        Args:
            signal1: First signal to validate
            signal2: Second signal to validate
            name1: Name of first signal for error messages
            name2: Name of second signal for error messages
            
        Raises:
            ValueError: If signals are invalid
        """
        if not isinstance(signal1, np.ndarray):
            raise ValueError(f"{name1} must be a numpy array")
        if not isinstance(signal2, np.ndarray):
            raise ValueError(f"{name2} must be a numpy array")
        if signal1.size == 0:
            raise ValueError(f"{name1} cannot be empty")
        if signal2.size == 0:
            raise ValueError(f"{name2} cannot be empty")
        if len(signal1) != len(signal2):
            raise ValueError(f"{name1} and {name2} must have the same length")
        if not np.isfinite(signal1).all():
            raise ValueError(f"{name1} contains NaN or infinite values")
        if not np.isfinite(signal2).all():
            raise ValueError(f"{name2} contains NaN or infinite values")
    
    def _validate_filter_params(self, filter_order: Optional[int],
                             step_size: Optional[float]) -> Tuple[int, float]:
        """Validate and normalize filter parameters.
        
        Args:
            filter_order: Filter order
            step_size: Step size
            
        Returns:
            Tuple of (normalized_filter_order, normalized_step_size)
            
        Raises:
            ValueError: If parameters are invalid
        """
        if filter_order is None:
            filter_order = self.filter_order
        if step_size is None:
            step_size = self.step_size
        
        if filter_order <= 0:
            raise ValueError(f"Filter order must be positive, got {filter_order}")
        if step_size <= 0:
            raise ValueError(f"Step size must be positive, got {step_size}")
        
        return filter_order, step_size
    
    def _process_multichannel(self, input_signal: np.ndarray, 
                             reference_signal: np.ndarray,
                             process_func) -> np.ndarray:
        """Process multi-channel audio signals.
        
        Args:
            input_signal: Input signal, can be 1D (mono) or 2D (multi-channel)
            reference_signal: Reference signal, can be 1D (mono) or 2D (multi-channel)
            process_func: Function to process each channel
            
        Returns:
            Processed signal with same shape as input
        """
        if input_signal.ndim == 1 and reference_signal.ndim == 1:
            return process_func(input_signal, reference_signal)
        elif input_signal.ndim == 2 and reference_signal.ndim == 2:
            n_channels = input_signal.shape[1]
            processed_channels = []
            for ch in range(n_channels):
                processed_ch = process_func(input_signal[:, ch], reference_signal[:, ch])
                processed_channels.append(processed_ch)
            return np.column_stack(processed_channels)
        else:
            raise ValueError(f"Input signals must have same dimensions, got {input_signal.shape} and {reference_signal.shape}")
    
    def lms_filter(self, desired_signal: np.ndarray, 
                   reference_signal: np.ndarray,
                   filter_order: Optional[int] = None,
                   step_size: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """LMS adaptive filter.
        
        Args:
            desired_signal: Desired output signal
            reference_signal: Input reference signal
            filter_order: Filter order (default: config value)
            step_size: Adaptation step size (default: config value)
            
        Returns:
            Tuple of (output_signal, filter_coeffs)
        """
        self._validate_signals(desired_signal, reference_signal, "desired_signal", "reference_signal")
        filter_order, step_size = self._validate_filter_params(filter_order, step_size)
        
        n_samples = len(desired_signal)
        output_signal = np.zeros(n_samples)
        filter_coeffs = np.zeros(filter_order)
        
        for n in range(n_samples):
            # 处理边界情况，当n < filter_order时，使用零填充
            start = max(0, n - filter_order + 1)
            end = n + 1
            # 创建长度为filter_order的参考向量，前面补零
            x = np.zeros(filter_order)
            x[filter_order - (end - start):] = reference_signal[start:end][::-1]
            
            y = np.dot(filter_coeffs, x)
            output_signal[n] = y
            
            error = desired_signal[n] - y
            filter_coeffs = filter_coeffs + step_size * error * x
        
        return output_signal, filter_coeffs
    
    def adaptive_noise_cancellation(self, noisy_signal: np.ndarray,
                               noise_reference: np.ndarray,
                               algorithm: Optional[str] = None,
                               filter_order: Optional[int] = None,
                               step_size: Optional[float] = None) -> np.ndarray:
        """Apply adaptive noise cancellation.
        
        Args:
            noisy_signal: Noisy audio signal with shape (n_samples,) or (n_samples, n_channels)
            noise_reference: Reference noise signal with shape (n_samples,) or (n_samples, n_channels)
            algorithm: Algorithm type (default: config value)
            filter_order: Filter order (default: config value)
            step_size: Adaptation step size (default: config value)
            
        Returns:
            Denoised audio signal
        """
        if algorithm is None:
            algorithm = self.algorithm
        
        if algorithm == 'LMS':
            output_signal = self._process_multichannel(noisy_signal, noise_reference,
                    lambda ns, nr: self.lms_filter(ns, nr, filter_order, step_size)[0])
        elif algorithm == 'NLMS':
            output_signal = self._process_multichannel(noisy_signal, noise_reference,
                    lambda ns, nr: self.normalized_lms_filter(ns, nr, filter_order, step_size)[0])
        elif algorithm == 'RLS':
            output_signal = self._process_multichannel(noisy_signal, noise_reference,
                    lambda ns, nr: self.rls_filter(ns, nr, filter_order, step_size)[0])
        elif algorithm == 'Sign-LMS':
            output_signal = self._process_multichannel(noisy_signal, noise_reference,
                    lambda ns, nr: self.sign_lms_filter(ns, nr, filter_order, step_size)[0])
        elif algorithm == 'Leaky-LMS':
            output_signal = self._process_multichannel(noisy_signal, noise_reference,
                    lambda ns, nr: self.leaky_lms_filter(ns, nr, filter_order, step_size)[0])
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        denoised = noisy_signal - output_signal
        return denoised
    
    def normalized_lms_filter(self, desired_signal: np.ndarray, 
                             reference_signal: np.ndarray,
                             filter_order: Optional[int] = None,
                             step_size: Optional[float] = None,
                             epsilon: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        """Normalized LMS adaptive filter."""
        self._validate_signals(desired_signal, reference_signal, "desired_signal", "reference_signal")
        filter_order, step_size = self._validate_filter_params(filter_order, step_size)
        
        if epsilon <= 0:
            raise ValueError(f"Epsilon must be positive, got {epsilon}")
        
        n_samples = len(desired_signal)
        output_signal = np.zeros(n_samples)
        filter_coeffs = np.zeros(filter_order)
        
        for n in range(n_samples):
            # 处理边界情况，当n < filter_order时，使用零填充
            start = max(0, n - filter_order + 1)
            end = n + 1
            # 创建长度为filter_order的参考向量，前面补零
            x = np.zeros(filter_order)
            x[filter_order - (end - start):] = reference_signal[start:end][::-1]
            
            y = np.dot(filter_coeffs, x)
            output_signal[n] = y
            
            error = desired_signal[n] - y
            
            norm_factor = np.dot(x, x) + epsilon
            normalized_step = step_size / norm_factor
            
            filter_coeffs = filter_coeffs + normalized_step * error * x
        
        return output_signal, filter_coeffs
    
    def rls_filter(self, desired_signal: np.ndarray, 
                  reference_signal: np.ndarray,
                  filter_order: Optional[int] = None,
                  step_size: Optional[float] = None,
                  lambda_factor: float = 0.99,
                  delta: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
        """Recursive Least Squares (RLS) adaptive filter."""
        self._validate_signals(desired_signal, reference_signal, "desired_signal", "reference_signal")
        filter_order, step_size = self._validate_filter_params(filter_order, step_size)
        
        if lambda_factor <= 0 or lambda_factor >= 1:
            raise ValueError(f"Lambda factor must be in (0, 1), got {lambda_factor}")
        if delta <= 0:
            raise ValueError(f"Delta must be positive, got {delta}")
        
        n_samples = len(desired_signal)
        output_signal = np.zeros(n_samples)
        filter_coeffs = np.zeros(filter_order)
        P = delta * np.eye(filter_order)
        
        for n in range(n_samples):
            # 处理边界情况，当n < filter_order时，使用零填充
            start = max(0, n - filter_order + 1)
            end = n + 1
            # 创建长度为filter_order的参考向量，前面补零
            x = np.zeros(filter_order)
            x[filter_order - (end - start):] = reference_signal[start:end][::-1]
            
            y = np.dot(filter_coeffs, x)
            output_signal[n] = y
            
            error = desired_signal[n] - y
            
            Pi = np.dot(P, x)
            k = Pi / (lambda_factor + np.dot(x, Pi))
            
            filter_coeffs = filter_coeffs + k * error
            
            # 更新P矩阵
            P = (P - np.outer(k, np.dot(x, P))) / lambda_factor
        
        return output_signal, filter_coeffs
    
    def sign_lms_filter(self, desired_signal: np.ndarray,
                      reference_signal: np.ndarray,
                      filter_order: Optional[int] = None,
                      step_size: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Sign LMS adaptive filter."""
        self._validate_signals(desired_signal, reference_signal, "desired_signal", "reference_signal")
        filter_order, step_size = self._validate_filter_params(filter_order, step_size)
        
        n_samples = len(desired_signal)
        output_signal = np.zeros(n_samples)
        filter_coeffs = np.zeros(filter_order)
        
        for n in range(n_samples):
            # 处理边界情况，当n < filter_order时，使用零填充
            start = max(0, n - filter_order + 1)
            end = n + 1
            # 创建长度为filter_order的参考向量，前面补零
            x = np.zeros(filter_order)
            x[filter_order - (end - start):] = reference_signal[start:end][::-1]
            
            y = np.dot(filter_coeffs, x)
            output_signal[n] = y
            
            error = desired_signal[n] - y
            sign_error = np.sign(error)
            
            filter_coeffs = filter_coeffs + step_size * sign_error * x
        
        return output_signal, filter_coeffs
    
    def leaky_lms_filter(self, desired_signal: np.ndarray,
                        reference_signal: np.ndarray,
                        filter_order: Optional[int] = None,
                        step_size: Optional[float] = None,
                        leakage: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """Leaky LMS adaptive filter."""
        self._validate_signals(desired_signal, reference_signal, "desired_signal", "reference_signal")
        filter_order, step_size = self._validate_filter_params(filter_order, step_size)
        
        if leakage < 0 or leakage >= 1:
            raise ValueError(f"Leakage must be in (0, 1), got {leakage}")
        
        n_samples = len(desired_signal)
        output_signal = np.zeros(n_samples)
        filter_coeffs = np.zeros(filter_order)
        
        for n in range(n_samples):
            # 处理边界情况，当n < filter_order时，使用零填充
            start = max(0, n - filter_order + 1)
            end = n + 1
            # 创建长度为filter_order的参考向量，前面补零
            x = np.zeros(filter_order)
            x[filter_order - (end - start):] = reference_signal[start:end][::-1]
            
            y = np.dot(filter_coeffs, x)
            output_signal[n] = y
            
            error = desired_signal[n] - y
            
            filter_coeffs = filter_coeffs * (1 - leakage) + step_size * error * x
        
        return output_signal, filter_coeffs
