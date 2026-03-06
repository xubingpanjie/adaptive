"""
Memory Pooling System
内存池化系统

This module provides efficient memory management through object pooling.
本模块通过对象池化提供高效的内存管理。
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from collections import defaultdict, OrderedDict
import threading
import time


class MemoryPool:
    """Memory pool for efficient array allocation and reuse."""
    
    def __init__(self, max_pools: int = 100, max_memory_mb: Optional[float] = None):
        """Initialize memory pool.
        
        Args:
            max_pools: Maximum number of pools to maintain
            max_memory_mb: Maximum memory usage in MB (None for unlimited)
        """
        self.pools: Dict[Tuple, List[np.ndarray]] = {}
        self.access_times: Dict[Tuple, float] = {}
        self.max_pools = max_pools
        self.max_memory_bytes = max_memory_mb * 1024 * 1024 if max_memory_mb is not None else None
        self.lock = threading.Lock()
        self.stats = {
            'allocations': 0,
            'reuses': 0,
            'total_allocated': 0,
            'current_usage': 0,
            'hits': 0,
            'misses': 0
        }
    
    def _validate_shape(self, shape: Tuple[int, ...]) -> None:
        """Validate array shape.
        
        Args:
            shape: Shape to validate
            
        Raises:
            ValueError: If shape is invalid
        """
        if not isinstance(shape, tuple):
            raise ValueError(f"Shape must be a tuple, got {type(shape)}")
        if len(shape) == 0:
            raise ValueError("Shape cannot be empty")
        if any(dim <= 0 for dim in shape):
            raise ValueError(f"All dimensions must be positive, got {shape}")
    
    def _validate_array(self, array: np.ndarray) -> None:
        """Validate array before returning to pool.
        
        Args:
            array: Array to validate
            
        Raises:
            ValueError: If array is invalid
        """
        if not isinstance(array, np.ndarray):
            raise ValueError(f"Must return numpy array, got {type(array)}")
        if not array.flags['C_CONTIGUOUS']:
            raise ValueError("Array must be C-contiguous")
        if array.base is not None:
            raise ValueError("Array must own its data (not a view)")
    
    def _update_access_time(self, key: Tuple) -> None:
        """Update access time for LRU tracking.
        
        Args:
            key: Pool key to update
        """
        self.access_times[key] = time.time()
    
    def _get_current_memory_usage(self) -> int:
        """Calculate current memory usage.
        
        Returns:
            Current memory usage in bytes
        """
        total = 0
        for pool_list in self.pools.values():
            for arr in pool_list:
                total += arr.nbytes
        return total
    
    def _enforce_memory_limit(self) -> None:
        """Enforce memory limit by evicting least recently used arrays."""
        if self.max_memory_bytes is None:
            return
        
        current_usage = self._get_current_memory_usage()
        
        while current_usage > self.max_memory_bytes and self.pools:
            # Find least recently used pool
            lru_key = min(self.access_times.keys(), key=lambda k: self.access_times.get(k, float('inf')))
            
            if lru_key in self.pools and self.pools[lru_key]:
                arr = self.pools[lru_key].pop()
                current_usage -= arr.nbytes
                del arr
                
                # Clean up empty pools
                if not self.pools[lru_key]:
                    del self.pools[lru_key]
                    if lru_key in self.access_times:
                        del self.access_times[lru_key]
    
    def get_array(self, shape: Tuple[int, ...], 
                 dtype: type = np.float32,
                 clear: bool = True) -> np.ndarray:
        """Get array from pool or allocate new one.
        
        Args:
            shape: Shape of the array
            dtype: Data type of the array
            clear: Whether to clear array before returning
            
        Returns:
            Numpy array with specified shape and dtype
        """
        self._validate_shape(shape)
        
        key = (shape, dtype)
        
        with self.lock:
            if key not in self.pools:
                self.pools[key] = []
            
            # Try to get from pool
            if self.pools[key]:
                array = self.pools[key].pop()
                self.stats['reuses'] += 1
                self.stats['hits'] += 1
                self._update_access_time(key)
                
                # Clear array if requested
                if clear:
                    array.fill(0)
                
                return array
            
            # Allocate new array if pool is empty
            self.stats['misses'] += 1
            array = np.zeros(shape, dtype=dtype)
            self.stats['allocations'] += 1
            self.stats['total_allocated'] += array.nbytes
            self._update_access_time(key)
        
        return array
    
    def return_array(self, array: np.ndarray):
        """Return array to pool for reuse.
        
        Args:
            array: Array to return to pool
        """
        self._validate_array(array)
        
        key = (array.shape, array.dtype)
        
        with self.lock:
            if key not in self.pools:
                self.pools[key] = []
            
            # Only keep if under max limit
            if len(self.pools[key]) < self.max_pools:
                self.pools[key].append(array)
                self._update_access_time(key)
                
                # Enforce memory limit
                self._enforce_memory_limit()
            else:
                # Let garbage collector handle it
                pass
    
    def clear(self):
        """Clear all pools and free memory."""
        with self.lock:
            self.pools.clear()
            self.access_times.clear()
            self.stats['current_usage'] = 0
    
    def get_stats(self) -> Dict[str, int]:
        """Get memory pool statistics.
        
        Returns:
            Dictionary with pool statistics
        """
        with self.lock:
            stats = self.stats.copy()
            stats['current_usage'] = self._get_current_memory_usage()
            stats['current_usage_mb'] = stats['current_usage'] / 1024 / 1024
            stats['hit_rate'] = stats['hits'] / max(1, stats['hits'] + stats['misses']) * 100
            stats['pool_count'] = len(self.pools)
            stats['total_arrays'] = sum(len(pool) for pool in self.pools.values())
            return stats
    
    def print_stats(self):
        """Print memory pool statistics."""
        stats = self.get_stats()
        
        print("\n" + "="*60)
        print("Memory Pool Statistics (内存池统计)")
        print("="*60)
        print(f"  Total Allocations: {stats['allocations']}")
        print(f"  Array Reuses: {stats['reuses']}")
        print(f"  Cache Hits: {stats['hits']}")
        print(f"  Cache Misses: {stats['misses']}")
        print(f"  Hit Rate: {stats['hit_rate']:.1f}%")
        print(f"  Total Allocated: {stats['total_allocated'] / 1024 / 1024:.2f} MB")
        print(f"  Current Usage: {stats['current_usage_mb']:.2f} MB")
        print(f"  Active Pools: {stats['pool_count']}")
        print(f"  Total Arrays: {stats['total_arrays']}")
        
        if self.max_memory_bytes is not None:
            usage_percent = stats['current_usage_mb'] / (self.max_memory_bytes / 1024 / 1024) * 100
            print(f"  Memory Limit: {self.max_memory_bytes / 1024 / 1024:.2f} MB")
            print(f"  Usage: {usage_percent:.1f}%")
        
        print("="*60 + "\n")


class PooledDenoisingSystem:
    """Denoising system with memory pooling."""
    
    def __init__(self, sample_rate: int = 16000, max_memory_mb: Optional[float] = None):
        """Initialize pooled denoising system.
        
        Args:
            sample_rate: Audio sample rate in Hz
            max_memory_mb: Maximum memory usage in MB (None for unlimited)
        """
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        
        self.sample_rate = sample_rate
        self.memory_pool = MemoryPool(max_memory_mb=max_memory_mb)
        
        # Import optimized filters
        try:
            from jit_optimized_filters import JITOptimizedWienerFilter, JITOptimizedAdaptiveFilter
            self.wiener_filter = JITOptimizedWienerFilter(sample_rate=sample_rate)
            self.adaptive_filter = JITOptimizedAdaptiveFilter(sample_rate=sample_rate)
            self.jit_available = True
        except ImportError:
            # Fall back to regular filters if JIT not available
            from wiener_filter import WienerFilter
            from adaptive_filter import AdaptiveFilter
            self.wiener_filter = WienerFilter(sample_rate=sample_rate)
            self.adaptive_filter = AdaptiveFilter(sample_rate=sample_rate)
            self.jit_available = False
            print("Warning: JIT optimized filters not available, using regular filters")
    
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
    
    def process_signal_with_pooling(self, noisy_signal: np.ndarray) -> np.ndarray:
        """Process signal with memory pooling.
        
        Args:
            noisy_signal: Noisy audio signal
            
        Returns:
            Denoised audio signal
        """
        self._validate_signal(noisy_signal, "noisy_signal")
        
        # Get temporary arrays from pool
        temp_power = self.memory_pool.get_array(noisy_signal.shape, dtype=np.float64)
        temp_gain = self.memory_pool.get_array(noisy_signal.shape, dtype=np.float64)
        
        try:
            # Process signal
            denoised = self.wiener_filter.apply_wiener_filter(noisy_signal)
            
            return denoised
            
        finally:
            # Return arrays to pool
            self.memory_pool.return_array(temp_power)
            self.memory_pool.return_array(temp_gain)
    
    def process_batch_with_pooling(self, 
                                 signals: List[np.ndarray],
                                 show_progress: bool = False) -> List[np.ndarray]:
        """Process multiple signals with efficient memory usage.
        
        Args:
            signals: List of noisy audio signals
            show_progress: Whether to show progress bar
            
        Returns:
            List of denoised audio signals
        """
        if not signals:
            return []
        
        # Validate all signals
        for i, signal in enumerate(signals):
            self._validate_signal(signal, f"signal[{i}]")
        
        results = []
        
        for i, signal in enumerate(signals):
            if show_progress and i > 0 and i % 10 == 0:
                print(f"Processing {i}/{len(signals)}...")
            
            denoised = self.process_signal_with_pooling(signal)
            results.append(denoised)
        
        return results
    
    def clear_memory_pool(self):
        """Clear memory pool and free all arrays."""
        self.memory_pool.clear()
        print("Memory pool cleared (内存池已清空）")


class OptimizedSTFT:
    """STFT with memory optimization."""
    
    def __init__(self, sample_rate: int = 16000,
                 frame_length: int = 512,
                 hop_length: int = 256,
                 n_fft: int = 1024):
        """Initialize optimized STFT.
        
        Args:
            sample_rate: Audio sample rate
            frame_length: STFT frame length
            hop_length: STFT hop length
            n_fft: FFT size
        """
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        if frame_length <= 0:
            raise ValueError(f"Frame length must be positive, got {frame_length}")
        if hop_length <= 0:
            raise ValueError(f"Hop length must be positive, got {hop_length}")
        if n_fft <= 0:
            raise ValueError(f"FFT size must be positive, got {n_fft}")
        if hop_length > frame_length:
            raise ValueError(f"Hop length ({hop_length}) must be <= frame length ({frame_length})")
        if n_fft < frame_length:
            raise ValueError(f"FFT size ({n_fft}) must be >= frame length ({frame_length})")
        
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        
        # Precompute window
        self.window = np.hanning(frame_length)
        
        # Precompute FFT frequencies
        self.fft_freqs = np.fft.fftfreq(n_fft, d=1/sample_rate)
        
        # Precompute overlap-add indices
        self.overlap_samples = frame_length - hop_length
        self._precompute_overlap_indices()
    
    def _validate_signal(self, signal: np.ndarray) -> None:
        """Validate input signal.
        
        Args:
            signal: Signal to validate
            
        Raises:
            ValueError: If signal is invalid
        """
        if not isinstance(signal, np.ndarray):
            raise ValueError(f"Signal must be a numpy array, got {type(signal)}")
        if signal.size == 0:
            raise ValueError("Signal cannot be empty")
        if len(signal) < self.frame_length:
            raise ValueError(f"Signal length ({len(signal)}) must be >= frame length ({self.frame_length})")
        if not np.isfinite(signal).all():
            raise ValueError("Signal contains NaN or infinite values")
    
    def _precompute_overlap_indices(self):
        """Precompute overlap-add indices for efficiency."""
        self.overlap_indices = []
        
        for i in range(self.hop_length, self.frame_length, self.hop_length):
            indices = np.arange(i, i + self.overlap_samples)
            self.overlap_indices.append(indices)
    
    def compute_stft_pooled(self, signal: np.ndarray,
                           memory_pool: MemoryPool) -> np.ndarray:
        """Compute STFT with memory pooling.
        
        Args:
            signal: Input audio signal
            memory_pool: Memory pool for efficient allocation
            
        Returns:
            STFT result
        """
        self._validate_signal(signal)
        
        from scipy import signal as scipy_signal
        
        # Get temporary arrays from pool
        n_frames = (len(signal) - self.frame_length) // self.hop_length + 1
        Zxx = memory_pool.get_array((self.n_fft // 2 + 1, n_frames),
                                     dtype=np.complex128)
        
        try:
            # Compute STFT
            f, t, Zxx_computed = scipy_signal.stft(signal, fs=self.sample_rate,
                                                  nperseg=self.frame_length,
                                                  noverlap=self.overlap_samples,
                                                  nfft=self.n_fft)
            
            # Copy to pooled array
            Zxx[:] = Zxx_computed
            
            return Zxx
            
        except Exception:
            # Ensure Zxx is initialized before returning
            Zxx[:] = 0
            raise
        
        finally:






            # Return to pool
            memory_pool.return_array(Zxx)
    
    def compute_istft_pooled(self, Zxx: np.ndarray,
                            memory_pool: MemoryPool) -> np.ndarray:
        """Compute inverse STFT with memory pooling.
        
        Args:
            Zxx: STFT result
            memory_pool: Memory pool for efficient allocation
                
        Returns:
            Reconstructed audio signal
        """
        from scipy import signal as scipy_signal
        
        # Get temporary array from pool
        output_length = Zxx.shape[1] * self.hop_length + self.overlap_samples
        signal = memory_pool.get_array((output_length,), dtype=np.float64)
        
        try:
            # Compute inverse STFT
            _, signal_computed = scipy_signal.istft(Zxx, fs=self.sample_rate,
                                              nperseg=self.frame_length,
                                              noverlap=self.overlap_samples,
                                              nfft=self.n_fft)
            
            # Copy to pooled array
            signal[:] = signal_computed
            
            return signal
            
        finally:
            # Return to pool
            memory_pool.return_array(signal)


# Global memory pool instance
_global_memory_pool = None
_global_memory_pool_config = {}


def get_global_memory_pool(max_memory_mb: Optional[float] = None) -> MemoryPool:
    """Get or create global memory pool instance.
    
    Args:
        max_memory_mb: Maximum memory usage in MB (None for unlimited)
        
    Returns:
        Global memory pool instance
    """
    global _global_memory_pool, _global_memory_pool_config
    
    if _global_memory_pool is None:
        _global_memory_pool_config['max_memory_mb'] = max_memory_mb
        _global_memory_pool = MemoryPool(max_memory_mb=max_memory_mb)
    elif max_memory_mb is not None and _global_memory_pool_config.get('max_memory_mb') != max_memory_mb:
        # Reinitialize if memory limit changed
        _global_memory_pool.clear()
        _global_memory_pool_config['max_memory_mb'] = max_memory_mb
        _global_memory_pool = MemoryPool(max_memory_mb=max_memory_mb)
    
    return _global_memory_pool


def clear_global_memory_pool():
    """Clear global memory pool."""
    global _global_memory_pool
    
    if _global_memory_pool is not None:
        _global_memory_pool.clear()
        print("Global memory pool cleared (全局内存池已清空）")
