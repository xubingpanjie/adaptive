"""
Performance Benchmarking Tool
性能基准测试工具

This module provides comprehensive performance benchmarking for the denoising system.
本模块提供降噪系统的全面性能基准测试。
"""

import time
import numpy as np
from typing import Dict, List, Tuple
import json
from pathlib import Path
import matplotlib.pyplot as plt

import config
from src.data_loader import DataLoader
from src.noise_generator import NoiseGenerator
from src.wiener_filter import WienerFilter
from src.spectral_subtraction import SpectralSubtraction
from src.wavelet_denoising import WaveletDenoising
from src.adaptive_filter import AdaptiveFilter
from src.evaluation import Evaluation

try:
    from src.jit_optimized_filters import JITOptimizedWienerFilter
    JIT_AVAILABLE = True
except ImportError:
    JIT_AVAILABLE = False


class PerformanceBenchmark:
    """Performance benchmarking for denoising algorithms."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize benchmark system.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        self.data_loader = DataLoader(sample_rate=sample_rate)
        self.noise_generator = NoiseGenerator(sample_rate=sample_rate)
        self.evaluation = Evaluation(sample_rate=sample_rate, enable_timing=True)
        
        # Initialize denoisers (初始化降噪器）
        self.denoisers = {
            'wiener': WienerFilter(sample_rate=sample_rate),
            'spectral': SpectralSubtraction(sample_rate=sample_rate),
            'wavelet': WaveletDenoising(sample_rate=sample_rate),
            'adaptive': AdaptiveFilter(sample_rate=sample_rate)
        }
        
        if JIT_AVAILABLE:
            self.denoisers['wiener_jit'] = JITOptimizedWienerFilter(sample_rate=sample_rate)
        
        self.results = []
    
    def benchmark_algorithm(self, algorithm_name: str, 
                         clean_signal: np.ndarray,
                         noisy_signal: np.ndarray,
                         num_runs: int = 5) -> Dict:
        """Benchmark a single algorithm.
        
        Args:
            algorithm_name: Name of the algorithm
            clean_signal: Clean audio signal
            noisy_signal: Noisy audio signal
            num_runs: Number of benchmark runs
            
        Returns:
            Dictionary with benchmark results
        """
        denoiser = self.denoisers[algorithm_name]
        timings = []
        
        print(f"\nBenchmarking {algorithm_name}...")
        
        # Warm-up run (预热运行）
        if algorithm_name == 'wiener':
            denoiser.apply_wiener_filter(noisy_signal)
        elif algorithm_name == 'spectral':
            denoiser.spectral_subtraction_with_floor(noisy_signal)
        elif algorithm_name == 'wavelet':
            denoiser.wavelet_denoise(noisy_signal)
        elif algorithm_name == 'adaptive':
            estimated_noise, _ = denoiser.lms_filter(
                noisy_signal, noisy_signal,
                filter_order=denoiser.filter_order,
                step_size=denoiser.step_size
            )
        elif algorithm_name == 'wiener_jit':
            denoiser.apply_wiener_filter(noisy_signal)
        
        # Benchmark runs (基准测试运行）
        for run in range(num_runs):
            start_time = time.perf_counter()
            
            if algorithm_name == 'wiener':
                denoised = denoiser.apply_wiener_filter(noisy_signal)
            elif algorithm_name == 'spectral':
                denoised = denoiser.spectral_subtraction_with_floor(noisy_signal)
            elif algorithm_name == 'wavelet':
                denoised = denoiser.wavelet_denoise(noisy_signal)
            elif algorithm_name == 'adaptive':
                estimated_noise, _ = denoiser.lms_filter(
                    noisy_signal, noisy_signal,
                    filter_order=denoiser.filter_order,
                    step_size=denoiser.step_size
                )
                denoised = noisy_signal - estimated_noise
            elif algorithm_name == 'wiener_jit':
                denoised = denoiser.apply_wiener_filter(noisy_signal)
            
            end_time = time.perf_counter()
            timings.append(end_time - start_time)
            
            if run < num_runs - 1:
                print(f"  Run {run + 1}/{num_runs}: {timings[-1]:.4f}s")
        
        # Calculate statistics (计算统计量）
        timings = np.array(timings)
        mean_time = np.mean(timings)
        std_time = np.std(timings)
        min_time = np.min(timings)
        max_time = np.max(timings)
        
        # Evaluate quality (评估质量）
        eval_results = self.evaluation.evaluate_denoising(
            clean_signal, noisy_signal, denoised
        )
        
        result = {
            'algorithm': algorithm_name,
            'mean_time': mean_time,
            'std_time': std_time,
            'min_time': min_time,
            'max_time': max_time,
            'all_timings': timings.tolist(),
            'quality': eval_results
        }
        
        print(f"  Mean: {mean_time:.4f}s ± {std_time:.4f}s")
        print(f"  Range: [{min_time:.4f}s, {max_time:.4f}s]")
        
        return result
    
    def run_full_benchmark(self, audio_file: str,
                          noise_type: str = 'white',
                          snr_db: float = 10.0,
                          num_runs: int = 5) -> Dict:
        """Run full benchmark on all algorithms.
        
        Args:
            audio_file: Path to audio file
            noise_type: Type of noise to add
            snr_db: Signal-to-noise ratio in dB
            num_runs: Number of benchmark runs
            
        Returns:
            Dictionary with all benchmark results
        """
        print(f"\n{'='*60}")
        print(f"Performance Benchmark")
        print(f"{'='*60}")
        print(f"Audio file: {audio_file}")
        print(f"Noise type: {noise_type}")
        print(f"SNR: {snr_db} dB")
        print(f"Runs per algorithm: {num_runs}")
        
        # Load audio (加载音频）
        clean_signal, sr = self.data_loader.load_audio(audio_file)
        print(f"\nLoaded audio: {len(clean_signal)} samples, {sr} Hz")
        
        # Add noise (添加噪声）
        noisy_signal, noise_signal = self.noise_generator.add_noise(
            clean_signal, noise_type=noise_type, snr_db=snr_db
        )
        print(f"Added {noise_type} noise at {snr_db} dB SNR")
        
        # Benchmark each algorithm (对每个算法进行基准测试）
        benchmark_results = {}
        for algorithm_name in self.denoisers.keys():
            result = self.benchmark_algorithm(
                algorithm_name, clean_signal, noisy_signal, num_runs
            )
            benchmark_results[algorithm_name] = result
        
        # Generate summary (生成摘要）
        summary = self._generate_summary(benchmark_results)
        
        return {
            'audio_file': audio_file,
            'noise_type': noise_type,
            'snr_db': snr_db,
            'num_runs': num_runs,
            'results': benchmark_results,
            'summary': summary
        }
    
    def _generate_summary(self, results: Dict) -> Dict:
        """Generate summary of benchmark results.
        
        Args:
            results: Benchmark results for all algorithms
            
        Returns:
            Summary dictionary
        """
        summary = {
            'fastest_algorithm': None,
            'slowest_algorithm': None,
            'speedup_ratios': {},
            'quality_comparison': {}
        }
        
        # Find fastest and slowest (找到最快和最慢）
        mean_times = {k: v['mean_time'] for k, v in results.items()}
        fastest = min(mean_times, key=mean_times.get)
        slowest = max(mean_times, key=mean_times.get)
        
        summary['fastest_algorithm'] = fastest
        summary['slowest_algorithm'] = slowest
        
        # Calculate speedup ratios (计算加速比）
        for algo in mean_times:
            summary['speedup_ratios'][algo] = mean_times[slowest] / mean_times[algo]
        
        # Compare quality (比较质量）
        quality_metrics = ['SNR_denoised', 'SNR_improvement', 'MSE', 'RMSE', 
                          'Correlation', 'SDR', 'PSNR']
        
        for metric in quality_metrics:
            values = {}
            for algo, result in results.items():
                if metric in result['quality']:
                    values[algo] = result['quality'][metric]
            
            if values:
                if 'improvement' in metric or 'Correlation' in metric:
                    best = max(values, key=values.get)
                else:
                    best = min(values, key=values.get)
                summary['quality_comparison'][metric] = {
                    'best': best,
                    'value': values[best]
                }
        
        return summary
    
    def print_summary(self, benchmark_data: Dict) -> None:
        """Print formatted benchmark summary.
        
        Args:
            benchmark_data: Complete benchmark data
        """
        print(f"\n{'='*60}")
        print(f"Benchmark Summary")
        print(f"{'='*60}")
        
        summary = benchmark_data['summary']
        results = benchmark_data['results']
        
        print(f"\nPerformance:")
        print(f"  Fastest: {summary['fastest_algorithm']} "
              f"({results[summary['fastest_algorithm']]['mean_time']:.4f}s)")
        print(f"  Slowest: {summary['slowest_algorithm']} "
              f"({results[summary['slowest_algorithm']]['mean_time']:.4f}s)")
        
        print(f"\nSpeedup Ratios (relative to slowest):")
        for algo, ratio in summary['speedup_ratios'].items():
            print(f"  {algo}: {ratio:.2f}x")
        
        print(f"\nQuality Comparison:")
        for metric, data in summary['quality_comparison'].items():
            print(f"  {metric}: {data['best']} ({data['value']:.4f})")
    
    def plot_results(self, benchmark_data: Dict, 
                    save_path: str = 'benchmark_results.png') -> None:
        """Plot benchmark results.
        
        Args:
            benchmark_data: Complete benchmark data
            save_path: Path to save plot
        """
        results = benchmark_data['results']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Execution time (图1：执行时间）
        algorithms = list(results.keys())
        mean_times = [results[algo]['mean_time'] for algo in algorithms]
        std_times = [results[algo]['std_time'] for algo in algorithms]
        
        axes[0, 0].bar(algorithms, mean_times, yerr=std_times, capsize=5)
        axes[0, 0].set_ylabel('Time (s)')
        axes[0, 0].set_title('Execution Time')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Speedup (图2：加速比）
        speedups = [results[algo]['mean_time'] / min(mean_times) 
                   for algo in algorithms]
        axes[0, 1].bar(algorithms, speedups)
        axes[0, 1].set_ylabel('Speedup (x)')
        axes[0, 1].set_title('Speedup Relative to Fastest')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: SNR Improvement (图3：SNR改善）
        snr_improvements = [results[algo]['quality']['SNR_improvement'] 
                          for algo in algorithms]
        axes[1, 0].bar(algorithms, snr_improvements)
        axes[1, 0].set_ylabel('SNR Improvement (dB)')
        axes[1, 0].set_title('Denoising Quality (SNR Improvement)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Plot 4: MSE (图4：MSE）
        mses = [results[algo]['quality']['MSE'] for algo in algorithms]
        axes[1, 1].bar(algorithms, mses)
        axes[1, 1].set_ylabel('MSE')
        axes[1, 1].set_title('Denoising Quality (MSE)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
        plt.close()
    
    def save_results(self, benchmark_data: Dict, 
                    save_path: str = 'benchmark_results.json') -> None:
        """Save benchmark results to JSON file.
        
        Args:
            benchmark_data: Complete benchmark data
            save_path: Path to save results
        """
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(benchmark_data, f, indent=2, default=str)
        print(f"Results saved to: {save_path}")


def main():
    """Run benchmark with default settings."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Performance Benchmark for Denoising System')
    parser.add_argument('--input', type=str, required=True,
                       help='Input audio file path')
    parser.add_argument('--noise', type=str, default='white',
                       choices=['white', 'pink', 'environment'],
                       help='Noise type')
    parser.add_argument('--snr', type=float, default=10.0,
                       help='Signal-to-Noise Ratio in dB')
    parser.add_argument('--runs', type=int, default=5,
                       help='Number of benchmark runs')
    parser.add_argument('--output', type=str, default='benchmark_results.json',
                       help='Output JSON file path')
    parser.add_argument('--plot', type=str, default='benchmark_results.png',
                       help='Output plot file path')
    
    args = parser.parse_args()
    
    # Run benchmark (运行基准测试）
    benchmark = PerformanceBenchmark()
    results = benchmark.run_full_benchmark(
        args.input, noise_type=args.noise, snr_db=args.snr, num_runs=args.runs
    )
    
    # Print summary (打印摘要）
    benchmark.print_summary(results)
    
    # Save results (保存结果）
    benchmark.save_results(results, args.output)
    
    # Plot results (绘制结果）
    benchmark.plot_results(results, args.plot)


if __name__ == '__main__':
    main()
