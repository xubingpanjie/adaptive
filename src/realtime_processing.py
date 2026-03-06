"""
Real-Time Audio Processing
实时音频处理

This module provides real-time audio denoising capabilities.
本模块提供实时音频降噪能力。
"""

import numpy as np
import queue
import threading
from typing import Optional, Callable
import config

try:
    import sounddevice as sd
    SOUNDEVICE_AVAILABLE = True
except ImportError:
    SOUNDEVICE_AVAILABLE = False
    print("Warning: sounddevice not available. Real-time processing disabled.")
    print("警告：sounddevice不可用。实时处理已禁用。")

from src.wiener_filter import WienerFilter
from src.noise_generator import NoiseGenerator


class RealTimeDenoisingSystem:
    """Real-time audio denoising system."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE,
                 block_size: int = 1024,
                 algorithm: str = 'wiener'):
        """Initialize real-time denoising system.
        
        Args:
            sample_rate: Audio sample rate in Hz
            block_size: Size of audio blocks for processing
            algorithm: Denoising algorithm to use
                      ('wiener', 'spectral', 'wavelet', 'adaptive')
        """
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.algorithm = algorithm
        
        # Initialize denoiser (初始化降噪器）
        self.denoiser = WienerFilter(sample_rate=sample_rate)
        
        # Audio queues (音频队列）
        self.input_queue = queue.Queue(maxsize=10)
        self.output_queue = queue.Queue(maxsize=10)
        
        # Processing thread (处理线程）
        self.processing_thread = threading.Thread(
            target=self._process_audio_blocks,
            daemon=True
        )
        self.is_running = False
        
        # Performance monitoring (性能监控）
        self.processing_times = []
        self.max_queue_size = 0
    
    def start(self):
        """Start real-time denoising system."""
        if self.is_running:
            print("System already running!")
            return
        
        print(f"Starting real-time denoising system...")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Block size: {self.block_size}")
        print(f"  Algorithm: {self.algorithm}")
        print(f"  Input queue size: {self.input_queue.maxsize}")
        print(f"  Output queue size: {self.output_queue.maxsize}")
        
        self.is_running = True
        self.processing_thread.start()
        
        print("Real-time denoising system started!")
        print("实时降噪系统已启动！")
    
    def stop(self):
        """Stop real-time denoising system."""
        if not self.is_running:
            return
        
        print("Stopping real-time denoising system...")
        self.is_running = False
        
        # Wait for processing thread to finish (等待处理线程完成）
        self.processing_thread.join(timeout=2.0)
        
        # Clear queues (清空队列）
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break
        
        # Print statistics (打印统计）
        self._print_statistics()
        
        print("Real-time denoising system stopped!")
        print("实时降噪系统已停止！")
    
    def _process_audio_blocks(self):
        """Process audio blocks in background thread."""
        while self.is_running:
            try:
                # Get audio block from input queue (从输入队列获取音频块）
                audio_block = self.input_queue.get(timeout=0.1)
                
                # Update max queue size (更新最大队列大小）
                current_queue_size = self.input_queue.qsize()
                if current_queue_size > self.max_queue_size:
                    self.max_queue_size = current_queue_size
                
                # Denoise audio block (降噪音频块）
                import time
                start_time = time.time()
                
                denoised_block = self._denoise_block(audio_block)
                
                end_time = time.time()
                processing_time = end_time - start_time
                
                # Record processing time (记录处理时间）
                self.processing_times.append(processing_time)
                if len(self.processing_times) > 100:
                    self.processing_times.pop(0)
                
                # Put denoised block in output queue (将降噪块放入输出队列）
                self.output_queue.put(denoised_block)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error processing audio block: {e}")
                continue
    
    def _denoise_block(self, audio_block: np.ndarray) -> np.ndarray:
        """Denoise single audio block.
        
        Args:
            audio_block: Audio block to denoise
            
        Returns:
            Denoised audio block
        """
        if self.algorithm == 'wiener':
            return self.denoiser.apply_wiener_filter(audio_block)
        else:
            print(f"Algorithm {self.algorithm} not implemented for real-time, using Wiener")
            return self.denoiser.apply_wiener_filter(audio_block)
    
    def audio_callback(self, indata: np.ndarray, 
                    outdata: np.ndarray,
                    frames: int, 
                    time_info, 
                    status: int):
        """Audio callback for real-time processing.
        
        Args:
            indata: Input audio data
            outdata: Output audio data
            frames: Number of frames
            time_info: Time information
            status: Stream status
        """
        # Put input audio in queue (将输入音频放入队列）
        try:
            self.input_queue.put_nowait(indata[:, 0])
        except queue.Full:
            # If queue is full, drop oldest block (如果队列满，丢弃最旧的块）
            try:
                self.input_queue.get_nowait()
                self.input_queue.put_nowait(indata[:, 0])
            except queue.Empty:
                pass
        
        # Get denoised audio from output queue (从输出队列获取降噪音频）
        try:
            denoised = self.output_queue.get_nowait()
            outdata[:] = denoised.reshape(-1, 1)
        except queue.Empty:
            # If no denoised audio available, pass through (如果没有降噪音频可用，直通）
            outdata[:] = indata
    
    def process_microphone_input(self, duration: float = 10.0):
        """Process microphone input for specified duration.
        
        Args:
            duration: Duration in seconds
        """
        if not SOUNDEVICE_AVAILABLE:
            print("sounddevice not available, cannot process microphone input")
            return
        
        print(f"Recording for {duration} seconds...")
        print("Speak into microphone to hear denoised audio")
        print("Press Ctrl+C to stop")
        print()
        
        # Start real-time system (启动实时系统）
        self.start()
        
        try:
            # Record audio (录制音频）
            recording = sd.rec(int(duration * self.sample_rate),
                             samplerate=self.sample_rate,
                             channels=1,
                             callback=self.audio_callback)
            sd.wait()
        
        except KeyboardInterrupt:
            print("\nRecording stopped by user")
        finally:
            # Stop system (停止系统）
            self.stop()
    
    def process_file_realtime(self, input_file: str,
                            output_file: str):
        """Process audio file in real-time mode.
        
        Args:
            input_file: Path to input audio file
            output_file: Path to output audio file
        """
        if not SOUNDEVICE_AVAILABLE:
            print("sounddevice not available, cannot process file in real-time")
            return
        
        import soundfile as sf
        
        # Load audio file (加载音频文件）
        audio, sr = sf.read(input_file)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        if sr != self.sample_rate:
            print(f"Warning: Audio sample rate ({sr}) differs from system rate ({self.sample_rate})")
        
        print(f"Processing file in real-time mode...")
        print(f"  Input file: {input_file}")
        print(f"  Output file: {output_file}")
        print(f"  Duration: {len(audio) / self.sample_rate:.2f} seconds")
        print()
        
        # Start real-time system (启动实时系统）
        self.start()
        
        try:
            # Process file in blocks (分块处理文件）
            denoised_blocks = []
            
            for i in range(0, len(audio), self.block_size):
                block = audio[i:i+self.block_size]
                
                # Put in input queue (放入输入队列）
                self.input_queue.put(block)
                
                # Get from output queue (从输出队列获取）
                denoised_block = self.output_queue.get()
                denoised_blocks.append(denoised_block)
            
            # Combine blocks (组合块）
            denoised = np.concatenate(denoised_blocks)
            
            # Save output (保存输出）
            sf.write(output_file, denoised, self.sample_rate)
            
            print(f"Real-time processing completed!")
            print(f"  Output saved to: {output_file}")
        
        except KeyboardInterrupt:
            print("\nProcessing stopped by user")
        finally:
            # Stop system (停止系统）
            self.stop()
    
    def _print_statistics(self):
        """Print processing statistics."""
        if not self.processing_times:
            print("No processing statistics available")
            return
        
        print()
        print("Processing Statistics (处理统计):")
        print("-" * 60)
        
        avg_time = np.mean(self.processing_times)
        max_time = np.max(self.processing_times)
        min_time = np.min(self.processing_times)
        std_time = np.std(self.processing_times)
        
        print(f"  Average processing time: {avg_time*1000:.2f} ms")
        print(f"  Max processing time: {max_time*1000:.2f} ms")
        print(f"  Min processing time: {min_time*1000:.2f} ms")
        print(f"  Std deviation: {std_time*1000:.2f} ms")
        print(f"  Max queue size: {self.max_queue_size}")
        print(f"  Total blocks processed: {len(self.processing_times)}")
        
        # Calculate real-time capability (计算实时能力）
        block_duration = self.block_size / self.sample_rate
        if avg_time < block_duration:
            print(f"  Real-time capable: YES (margin: {(block_duration - avg_time)*1000:.2f} ms)")
        else:
            print(f"  Real-time capable: NO (overhead: {(avg_time - block_duration)*1000:.2f} ms)")
        
        print("-" * 60)


class RealTimeVisualizer:
    """Real-time visualization of audio processing."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE,
                 block_size: int = 1024):
        """Initialize real-time visualizer.
        
        Args:
            sample_rate: Audio sample rate
            block_size: Size of audio blocks
        """
        self.sample_rate = sample_rate
        self.block_size = block_size
        
        # Data buffers (数据缓冲区）
        self.input_buffer = np.zeros(block_size * 10)
        self.output_buffer = np.zeros(block_size * 10)
        
        # Performance metrics (性能指标）
        self.snr_history = []
        self.processing_times = []
    
    def update_buffers(self, input_block: np.ndarray, 
                     output_block: np.ndarray):
        """Update visualization buffers.
        
        Args:
            input_block: Input audio block
            output_block: Output audio block
        """
        # Shift buffers (移动缓冲区）
        self.input_buffer = np.roll(self.input_buffer, -len(input_block))
        self.output_buffer = np.roll(self.output_buffer, -len(output_block))
        
        # Update with new blocks (用新块更新）
        self.input_buffer[:len(input_block)] = input_block
        self.output_buffer[:len(output_block)] = output_block
    
    def calculate_metrics(self, input_block: np.ndarray,
                      output_block: np.ndarray) -> Dict[str, float]:
        """Calculate real-time processing metrics.
        
        Args:
            input_block: Input audio block
            output_block: Output audio block
            
        Returns:
            Dictionary with metrics
        """
        # Calculate SNR (计算SNR）
        input_power = np.mean(input_block ** 2)
        output_power = np.mean(output_block ** 2)
        noise_power = np.mean((output_block - input_block) ** 2)
        
        if noise_power > 0:
            snr = 10 * np.log10(input_power / noise_power)
        else:
            snr = 0.0
        
        # Store in history (存储到历史）
        self.snr_history.append(snr)
        if len(self.snr_history) > 100:
            self.snr_history.pop(0)
        
        return {
            'snr': snr,
            'input_power': input_power,
            'output_power': output_power,
            'noise_power': noise_power
        }
    
    def get_statistics(self) -> Dict[str, float]:
        """Get visualization statistics.
        
        Returns:
            Dictionary with statistics
        """
        if not self.snr_history:
            return {'status': 'No data'}
        
        return {
            'avg_snr': np.mean(self.snr_history),
            'max_snr': np.max(self.snr_history),
            'min_snr': np.min(self.snr_history),
            'std_snr': np.std(self.snr_history),
            'current_snr': self.snr_history[-1] if self.snr_history else 0.0
        }


# Example usage (使用示例）
if __name__ == '__main__':
    print("Real-Time Audio Processing Module (实时音频处理模块)")
    print("=" * 60)
    print()
    print("This module provides real-time audio denoising capabilities.")
    print("本模块提供实时音频降噪能力。")
    print()
    print("Features (功能）:")
    print("  - Real-time microphone processing (实时麦克风处理）")
    print("  - Real-time file processing (实时文件处理）")
    print("  - Performance monitoring (性能监控）")
    print("  - Queue-based processing (基于队列的处理）")
    print()
    print("Usage (用法）:")
    print("  from realtime_processing import RealTimeDenoisingSystem")
    print("  system = RealTimeDenoisingSystem()")
    print("  system.process_microphone_input(duration=10)")
    print("  system.process_file_realtime('input.wav', 'output.wav')")
    print()
    print("Note: Requires sounddevice library for real-time audio I/O.")
    print("注意：需要sounddevice库进行实时音频I/O。")
    print("      Install with: pip install sounddevice")
    print()
    print("=" * 60)
