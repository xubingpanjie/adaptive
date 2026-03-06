"""
Performance Profiling Tool
性能分析工具

Simple performance profiler for analyzing denoising system performance.
用于分析降噪系统性能的简单性能分析器。
"""

import time
import numpy as np
from typing import Callable, Dict, List, Tuple
import sys

sys.path.insert(0, '.')

from src.wiener_filter import WienerFilter
from src.spectral_subtraction import SpectralSubtraction
from src.wavelet_denoising import WaveletDenoising
from src.adaptive_filter import AdaptiveFilter
from src.noise_generator import NoiseGenerator
import config


class SimpleProfiler:
    """Simple performance profiler for timing functions."""
    
    def __init__(self):
        """Initialize profiler."""
        self.results = []
    
    def time_function(self, func: Callable, *args, **kwargs) -> float:
        """Time a function execution.
        
        Args:
            func: Function to time
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Execution time in seconds
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        
        self.results.append({
            'function': func.__name__,
            'execution_time': execution_time
        })
        
        return execution_time
    
    def get_summary(self) -> Dict[str, any]:
        """Get summary of profiling results.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.results:
            return {'status': 'No results'}
        
        execution_times = [r['execution_time'] for r in self.results]
        
        summary = {
            'total_time': sum(execution_times),
            'average_time': np.mean(execution_times),
            'max_time': np.max(execution_times),
            'min_time': np.min(execution_times),
            'std_time': np.std(execution_times),
            'total_calls': len(self.results)
        }
        
        return summary


def benchmark_denoising_algorithms():
    """Benchmark all denoising algorithms."""
    print("=" * 60)
    print("Denoising Algorithm Performance Benchmark")
    print("=" * 60)
    print()
    
    # Generate test signal
    sample_rate = config.SAMPLE_RATE
    duration = 5.0
    test_signal = np.random.randn(int(sample_rate * duration))
    
    # Add noise
    noise_gen = NoiseGenerator(sample_rate=sample_rate)
    noisy_signal, _ = noise_gen.add_noise(test_signal, noise_type='white', snr_db=10)
    
    # Initialize algorithms
    wiener = WienerFilter(sample_rate=sample_rate)
    spectral = SpectralSubtraction(sample_rate=sample_rate)
    wavelet = WaveletDenoising(sample_rate=sample_rate)
    adaptive = AdaptiveFilter(sample_rate=sample_rate)
    
    # Initialize profiler
    profiler = SimpleProfiler()
    
    # Benchmark each algorithm
    algorithms = [
        ('Wiener Filter', wiener.apply_wiener_filter),
        ('Spectral Subtraction', spectral.spectral_subtraction_with_floor),
        ('Wavelet Denoising', wavelet.wavelet_denoise),
        ('Adaptive Filter', lambda s: adaptive.adaptive_noise_cancellation(s, noisy_signal)[0])
    ]
    
    print("Running benchmarks (运行基准测试)...\n")
    
    for name, func in algorithms:
        print(f"Testing {name}...")
        profiler.time_function(func, noisy_signal)
    
    # Get summary
    summary = profiler.get_summary()
    
    print()
    print("Benchmark Results (基准测试结果):")
    print("-" * 60)
    
    print(f"Total Functions: {summary['total_calls']}")
    print(f"Total Time: {summary['total_time']:.4f}s")
    print(f"Average Time: {summary['average_time']:.4f}s")
    print(f"Max Time: {summary['max_time']:.4f}s")
    print(f"Min Time: {summary['min_time']:.4f}s")
    print(f"Std Deviation: {summary['std_time']:.4f}s")
    print()
    
    # Identify bottlenecks
    avg_time = summary['average_time']
    bottlenecks = [
        r for r in profiler.results 
        if r['execution_time'] > 2 * avg_time
    ]
    
    if bottlenecks:
        print("Potential Bottlenecks (潜在瓶颈):")
        for i, result in enumerate(bottlenecks, 1):
            print(f"  {i}. {result['function']}: {result['execution_time']:.4f}s "
                  f"({result['execution_time'] / avg_time:.1f}x average)")
    else:
        print("No significant bottlenecks identified (未识别到显著瓶颈)")
    
    print()
    print("Optimization Recommendations (优化建议):")
    print("-" * 60)
    
    if summary['std_time'] > summary['average_time'] * 0.5:
        print("High variance detected (检测到高方差)")
        print("  Consider implementing parallel processing")
        print("  考虑实施并行处理")
    
    if summary['max_time'] > summary['average_time'] * 3:
        print("Slow functions detected (检测到慢函数)")
        print("  Profile and optimize slow functions")
        print("  分析和优化慢函数")
    
    print()
    print("Expected Improvements (预期改进):")
    print("-" * 60)
    print("After vectorization: 10-100x speedup")
    print("向量化后：10-100倍加速")
    print("After parallel processing: 2-4x speedup")
    print("并行处理后：2-4倍加速")
    print("After caching: 2-5x speedup")
    print("缓存后：2-5倍加速")
    print()
    print("Overall expected speedup: 20-500x")
    print("总体预期加速：20-500倍")
    print()
    print("=" * 60)
    print("Benchmark completed (基准测试完成)")
    print("=" * 60)


if __name__ == '__main__':
    print("Performance Profiling Tool (性能分析工具)")
    print("=" * 60)
    print()
    print("This tool benchmarks denoising algorithms and identifies performance bottlenecks.")
    print("本工具对降噪算法进行基准测试并识别性能瓶颈。")
    print()
    print("Usage (用法):")
    print("  python performance_profiler.py")
    print()
    print("=" * 60)
    benchmark_denoising_algorithms()
