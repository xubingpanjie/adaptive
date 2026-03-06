import numpy as np
from scipy import signal
from typing import Dict, List, Tuple
import time
from functools import wraps
import config


class Evaluation:
    """Evaluation metrics calculator."""
    
    # Report formatting constants
    REPORT_TITLE = "Denoising Algorithm Comparison Report"
    REPORT_SEPARATOR = "=" * 50
    METRICS = ['SNR_noisy', 'SNR_denoised', 'SNR_improvement', 
               'MSE', 'RMSE', 'LSD', 'Correlation', 'SDR', 'PSNR', 'Segmental_SNR']
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE, 
                 enable_timing: bool = False):
        """Initialize evaluation metrics calculator.
        
        Args:
            sample_rate: Audio sample rate in Hz
            enable_timing: Enable timing measurements
        """
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        
        self.sample_rate = sample_rate
        self.metrics = config.EVALUATION_METRICS
        self.enable_timing = enable_timing
        
        # Performance tracking
        self._timing_stats: Dict[str, List[float]] = {}
    
    def _validate_signal(self, signal: np.ndarray, signal_name: str = "signal") -> None:
        """Validate input signal.
        
        Args:
            signal: Signal to validate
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
    
    def _validate_signals_match(self, signal1: np.ndarray, signal2: np.ndarray,
                             name1: str = "signal1", name2: str = "signal2") -> None:
        """Validate that two signals have the same length.
        
        Args:
            signal1: First signal
            signal2: Second signal
            name1: Name of first signal
            name2: Name of second signal
            
        Raises:
            ValueError: If signals have different lengths
        """
        if len(signal1) != len(signal2):
            raise ValueError(f"{name1} and {name2} must have the same length")

    def _record_timing(self, metric_name: str, execution_time: float) -> None:
        """Record timing statistics."""
        if self.enable_timing:
            if metric_name not in self._timing_stats:
                self._timing_stats[metric_name] = []
            self._timing_stats[metric_name].append(execution_time)

    def get_timing_stats(self) -> Dict[str, Dict[str, float]]:
        """Get timing statistics for all metrics."""
        stats = {}
        for metric_name, times in self._timing_stats.items():
            if times:
                stats[metric_name] = {
                    'mean': np.mean(times),
                    'std': np.std(times),
                    'min': np.min(times),
                    'max': np.max(times),
                    'count': len(times)
                }
        return stats

    def clear_timing_stats(self) -> None:
        """Clear timing statistics."""
        self._timing_stats.clear()

    def calculate_snr(self, clean_signal: np.ndarray, 
                      noisy_signal: np.ndarray) -> float:
        """Calculate Signal-to-Noise Ratio.
        
        Args:
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            
        Returns:
            SNR value in dB
        """
        self._validate_signal(clean_signal, "clean_signal")
        self._validate_signal(noisy_signal, "noisy_signal")
        self._validate_signals_match(clean_signal, noisy_signal, "clean_signal", "noisy_signal")
        
        start_time = time.perf_counter()
        
        signal_power = np.mean(clean_signal ** 2)
        noise = noisy_signal - clean_signal
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr_db = 10 * np.log10(signal_power / noise_power)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('SNR', execution_time)
        
        return snr_db

    def calculate_mse(self, clean_signal: np.ndarray,
                     processed_signal: np.ndarray) -> float:
        """Calculate Mean Squared Error.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            
        Returns:
            MSE value
        """
        self._validate_signal(clean_signal, "clean_signal")
        self._validate_signal(processed_signal, "processed_signal")
        self._validate_signals_match(clean_signal, processed_signal, "clean_signal", "processed_signal")
        
        start_time = time.perf_counter()
        
        diff = clean_signal - processed_signal
        mse = np.mean(diff ** 2)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('MSE', execution_time)
        
        return mse

    def calculate_rmse(self, clean_signal: np.ndarray,
                      processed_signal: np.ndarray) -> float:
        """Calculate Root Mean Squared Error.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            
        Returns:
            RMSE value
        """
        start_time = time.perf_counter()
        
        mse = self.calculate_mse(clean_signal, processed_signal)
        rmse = np.sqrt(mse)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('RMSE', execution_time)
        
        return rmse

    def calculate_snr_improvement(self, clean_signal: np.ndarray,
                                  noisy_signal: np.ndarray,
                                  denoised_signal: np.ndarray) -> float:
        """Calculate SNR improvement after denoising.
        
        Args:
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_signal: Denoised signal
            
        Returns:
            SNR improvement in dB
        """
        self._validate_signal(clean_signal, "clean_signal")
        self._validate_signal(noisy_signal, "noisy_signal")
        self._validate_signal(denoised_signal, "denoised_signal")
        self._validate_signals_match(clean_signal, noisy_signal, "clean_signal", "noisy_signal")
        self._validate_signals_match(clean_signal, denoised_signal, "clean_signal", "denoised_signal")
        
        start_time = time.perf_counter()
        
        signal_power = np.mean(clean_signal ** 2)
        noise_noisy = noisy_signal - clean_signal
        noise_power_noisy = np.mean(noise_noisy ** 2)
        noise_denoised = denoised_signal - clean_signal
        noise_power_denoised = np.mean(noise_denoised ** 2)
        
        if noise_power_noisy == 0 or noise_power_denoised == 0:
            return 0.0
        
        snr_noisy = 10 * np.log10(signal_power / noise_power_noisy)
        snr_denoised = 10 * np.log10(signal_power / noise_power_denoised)
        snr_improvement = snr_denoised - snr_noisy
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('SNR_improvement', execution_time)
        
        return snr_improvement

    def calculate_lsd(self, clean_signal: np.ndarray,
                     processed_signal: np.ndarray,
                     frame_length: int = 512,
                     hop_length: int = 256) -> float:
        """Calculate Log-Spectral Distance.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            frame_length: FFT frame length
            hop_length: FFT hop length
            
        Returns:
            LSD value in dB
        """
        start_time = time.perf_counter()
        
        f, t, Zxx_clean = signal.stft(clean_signal, fs=self.sample_rate,
                                       nperseg=frame_length,
                                       noverlap=frame_length - hop_length)
        
        f, t, Zxx_processed = signal.stft(processed_signal, fs=self.sample_rate,
                                           nperseg=frame_length,
                                           noverlap=frame_length - hop_length)
        
        power_clean = np.abs(Zxx_clean) ** 2
        power_processed = np.abs(Zxx_processed) ** 2
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        power_clean = power_clean + epsilon
        power_processed = power_processed + epsilon
        
        log_ratio = np.log10(power_processed / power_clean)
        lsd = np.sqrt(np.mean(log_ratio ** 2))
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('LSD', execution_time)
        
        return lsd

    def calculate_correlation(self, clean_signal: np.ndarray,
                           processed_signal: np.ndarray) -> float:
        """Calculate correlation coefficient.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            
        Returns:
            Correlation coefficient
        """
        start_time = time.perf_counter()
        
        correlation = np.corrcoef(clean_signal, processed_signal)[0, 1]
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('Correlation', execution_time)
        
        return correlation

    def calculate_sdr(self, clean_signal: np.ndarray,
                     processed_signal: np.ndarray) -> float:
        """Calculate Signal-to-Distortion Ratio.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            
        Returns:
            SDR value in dB
        """
        start_time = time.perf_counter()
        
        signal_power = np.sum(clean_signal ** 2)
        distortion = processed_signal - clean_signal
        distortion_power = np.sum(distortion ** 2)
        
        if distortion_power == 0:
            return float('inf')
        
        sdr_db = 10 * np.log10(signal_power / distortion_power)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('SDR', execution_time)
        
        return sdr_db

    def calculate_psnr(self, clean_signal: np.ndarray,
                      processed_signal: np.ndarray,
                      max_value: float = 1.0) -> float:
        """Calculate Peak Signal-to-Noise Ratio.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            max_value: Maximum possible signal value
            
        Returns:
            PSNR value in dB
        """
        start_time = time.perf_counter()
        
        mse = self.calculate_mse(clean_signal, processed_signal)
        
        if mse == 0:
            return float('inf')
        
        psnr_db = 10 * np.log10(max_value ** 2 / mse)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('PSNR', execution_time)
        
        return psnr_db

    def calculate_segmental_snr(self, clean_signal: np.ndarray,
                               processed_signal: np.ndarray,
                               frame_length: int = 512,
                               hop_length: int = 256) -> float:
        """Calculate segmental SNR.
        
        Args:
            clean_signal: Original clean signal
            processed_signal: Processed signal
            frame_length: Analysis frame length
            hop_length: Analysis hop length
            
        Returns:
            Mean segmental SNR value in dB
        """
        start_time = time.perf_counter()
        
        n_samples = len(clean_signal)
        n_frames = (n_samples - frame_length) // hop_length + 1
        
        # Create frame indices (vectorized) (创建帧索引（向量化）)
        starts = np.arange(n_frames) * hop_length
        ends = starts + frame_length
        
        # Extract all frames using advanced indexing (使用高级索引提取所有帧)
        clean_frames = np.array([clean_signal[start:end] for start, end in zip(starts, ends)])
        processed_frames = np.array([processed_signal[start:end] for start, end in zip(starts, ends)])
        
        # Calculate signal powers for all frames (vectorized) (计算所有帧的信号功率（向量化））
        signal_powers = np.mean(clean_frames ** 2, axis=1)
        noise_powers = np.mean((processed_frames - clean_frames) ** 2, axis=1)
        
        # Calculate SNR for each frame (vectorized) (计算每帧的SNR（向量化）)
        snr_frames = 10 * np.log10(signal_powers / noise_powers)
        
        # Filter out invalid SNR values (过滤无效的SNR值)
        valid_snr = snr_frames[noise_powers > 0]
        
        if len(valid_snr) == 0:
            return 0.0
        
        seg_snr_mean = np.mean(valid_snr)
        
        if self.enable_timing:
            execution_time = time.perf_counter() - start_time
            self._record_timing('Segmental_SNR', execution_time)
        
        return seg_snr_mean

    def evaluate_denoising(self, clean_signal: np.ndarray,
                          noisy_signal: np.ndarray,
                          denoised_signal: np.ndarray) -> Dict[str, float]:
        """Evaluate denoising performance with all metrics.
        
        Args:
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_signal: Denoised signal
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        results = {}
        
        results['SNR_noisy'] = self.calculate_snr(clean_signal, noisy_signal)
        results['SNR_denoised'] = self.calculate_snr(clean_signal, denoised_signal)
        results['SNR_improvement'] = self.calculate_snr_improvement(
            clean_signal, noisy_signal, denoised_signal
        )
        results['MSE'] = self.calculate_mse(clean_signal, denoised_signal)
        results['RMSE'] = self.calculate_rmse(clean_signal, denoised_signal)
        results['LSD'] = self.calculate_lsd(clean_signal, denoised_signal)
        results['Correlation'] = self.calculate_correlation(clean_signal, denoised_signal)
        results['SDR'] = self.calculate_sdr(clean_signal, denoised_signal)
        results['PSNR'] = self.calculate_psnr(clean_signal, denoised_signal)
        results['Segmental_SNR'] = self.calculate_segmental_snr(
            clean_signal, denoised_signal
        )
        
        return results

    def compare_algorithms(self, clean_signal: np.ndarray,
                         noisy_signal: np.ndarray,
                         denoised_results: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Compare multiple denoising algorithms.
        
        Args:
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_results: Dictionary of algorithm name to denoised signal
            
        Returns:
            Dictionary of algorithm name to evaluation results
        """
        comparison = {}
        
        for algorithm_name, denoised_signal in denoised_results.items():
            try:
                comparison[algorithm_name] = self.evaluate_denoising(
                    clean_signal, noisy_signal, denoised_signal
                )
            except Exception as e:
                print(f"Warning: Failed to evaluate {algorithm_name}: {str(e)}")
                comparison[algorithm_name] = {
                    'error': str(e)
                }
        
        return comparison

    def generate_report(self, comparison_results: Dict[str, Dict[str, float]]) -> str:
        """Generate formatted comparison report.
        
        Args:
            comparison_results: Results from compare_algorithms
            
        Returns:
            Formatted report string
        """
        report = self.REPORT_TITLE + "\n"
        report += self.REPORT_SEPARATOR + "\n\n"
        
        for metric in self.METRICS:
            report += f"{metric}:\n"
            for algorithm, results in comparison_results.items():
                if metric in results and not isinstance(results[metric], str):
                    value = results[metric]
                    if isinstance(value, float):
                        if 'SNR' in metric or 'SDR' in metric or 'PSNR' in metric:
                            report += f"  {algorithm}: {value:.2f} dB\n"
                        elif metric == 'Correlation':
                            report += f"  {algorithm}: {value:.6f}\n"
                        else:
                            report += f"  {algorithm}: {value:.6f}\n"
            report += "\n"
        
        # Find best algorithm for each metric
        best_metrics = {}
        for metric in self.METRICS:
            if metric == 'SNR_noisy':
                continue
            
            # Get valid results for this metric
            valid_results = {alg: res[metric] for alg, res in comparison_results.items() 
                              if metric in res and not isinstance(res[metric], str)}
            
            if not valid_results:
                continue
            
            # Determine comparison direction
            if 'improvement' in metric or 'Correlation' in metric:
                best_idx = np.argmax(list(valid_results.values()))
            else:
                best_idx = np.argmin(list(valid_results.values()))
            
            best_algorithm = list(valid_results.keys())[best_idx]
            best_value = list(valid_results.values())[best_idx]
            best_metrics[metric] = (best_algorithm, best_value)
        
        report += "Best Performance:\n"
        for metric, (algorithm, value) in best_metrics.items():
            if 'SNR' in metric or 'SDR' in metric or 'PSNR' in metric:
                report += f"  {metric}: {value:.2f} dB ({algorithm})\n"
            elif metric == 'Correlation':
                report += f"  {metric}: {value:.6f} ({algorithm})\n"
            else:
                report += f"  {metric}: {value:.6f} ({algorithm})\n"
        
        return report

    def benchmark_algorithms(self, clean_signal: np.ndarray,
                           noisy_signal: np.ndarray,
                           denoised_results: Dict[str, np.ndarray],
                           num_runs: int = 3) -> Dict[str, Dict[str, float]]:
        """Benchmark algorithms with multiple runs.
        
        Args:
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_results: Dictionary of algorithm name to denoised signal
            num_runs: Number of benchmark runs
            
        Returns:
            Dictionary with timing and performance statistics
        """
        self.enable_timing = True
        self.clear_timing_stats()
        
        for run in range(num_runs):
            for algorithm_name, denoised_signal in denoised_results.items():
                self.evaluate_denoising(clean_signal, noisy_signal, denoised_signal)
        
        timing_stats = self.get_timing_stats()
        
        return timing_stats
