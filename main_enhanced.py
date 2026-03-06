import os
import sys
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Optional

import config
from src.data_loader import DataLoader
from src.noise_generator import NoiseGenerator
from src.wiener_filter import WienerFilter
from src.spectral_subtraction import SpectralSubtraction
from src.wavelet_denoising import WaveletDenoising
from src.adaptive_filter import AdaptiveFilter
from src.evaluation import Evaluation
from src.visualization import Visualization

try:
    from src.jit_optimized_filters import JITOptimizedWienerFilter
    JIT_AVAILABLE = True
except ImportError:
    JIT_AVAILABLE = False
    print("Warning: JIT optimized filters not available")

try:
    from src.memory_pool import MemoryPool
    MEMORY_POOL_AVAILABLE = True
except ImportError:
    MEMORY_POOL_AVAILABLE = False
    print("Warning: Memory pool not available")

try:
    from src.deep_learning_denoising import DeepLearningDenoiser
    DL_AVAILABLE = True
except ImportError:
    DL_AVAILABLE = False
    print("Warning: Deep learning denoising not available")

try:
    from src.multi_channel_audio import MultiChannelDenoisingSystem
    MULTICHANNEL_AVAILABLE = True
except ImportError:
    MULTICHANNEL_AVAILABLE = False
    print("Warning: Multi-channel support not available")

try:
    from src.realtime_processing import RealTimeDenoisingSystem
    REALTIME_AVAILABLE = True
except ImportError:
    REALTIME_AVAILABLE = False
    print("Warning: Real-time processing not available")


class EnhancedSpeechDenoisingSystem:
    def __init__(self, use_jit: bool = False, use_memory_pool: bool = False,
                 use_dl: bool = False, use_multichannel: bool = False):
        """Initialize enhanced speech denoising system with all optimization modules.
        
        Args:
            use_jit: Enable JIT-optimized filters
            use_memory_pool: Enable memory pooling
            use_dl: Enable deep learning denoising
            use_multichannel: Enable multi-channel support
        """
        self.data_loader = DataLoader()
        self.noise_generator = NoiseGenerator()
        self.evaluation = Evaluation()
        self.visualization = Visualization()
        
        self.use_jit = use_jit and JIT_AVAILABLE
        self.use_memory_pool = use_memory_pool and MEMORY_POOL_AVAILABLE
        self.use_dl = use_dl and DL_AVAILABLE
        self.use_multichannel = use_multichannel and MULTICHANNEL_AVAILABLE
        
        if self.use_jit:
            print("Using JIT-optimized filters")
            self.wiener_filter = JITOptimizedWienerFilter()
        else:
            self.wiener_filter = WienerFilter()
        
        self.spectral_subtraction = SpectralSubtraction()
        self.wavelet_denoising = WaveletDenoising()
        self.adaptive_filter = AdaptiveFilter()
        
        if self.use_dl:
            print("Using deep learning denoising")
            self.dl_denoiser = DeepLearningDenoiser(model_type='rnn')
        
        if self.use_memory_pool:
            print("Using memory pooling")
            self.memory_pool = MemoryPool()
        
        if self.use_multichannel:
            print("Using multi-channel support")
            self.multichannel_system = MultiChannelDenoisingSystem(channels=2)
        
        if REALTIME_AVAILABLE:
            print("Real-time processing available")
        
        self.results_dir = config.RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def process_single_file(self, input_path: str, 
                            noise_type: str = 'white',
                            snr_db: float = config.DEFAULT_SNR,
                            save_results: bool = True) -> Dict:
        """Process single audio file with denoising.
        
        Args:
            input_path: Path to input audio file
            noise_type: Type of noise to add ('white', 'pink', 'environment')
            snr_db: Signal-to-noise ratio in dB
            save_results: Whether to save results to disk
            
        Returns:
            Dictionary containing all processing results
        """
        print(f"\nProcessing file: {input_path}")
        
        clean_signal, sr = self.data_loader.load_audio(input_path)
        print(f"Loaded audio: {len(clean_signal)} samples, {sr} Hz")
        
        noisy_signal, noise_signal = self.noise_generator.add_noise(
            clean_signal, noise_type=noise_type, snr_db=snr_db
        )
        print(f"Added {noise_type} noise at {snr_db} dB SNR")
        
        denoised_results = {}
        
        print("\nApplying Wiener Filter...")
        denoised_results['Wiener'] = self.wiener_filter.apply_wiener_filter(noisy_signal)
        
        print("Applying Spectral Subtraction...")
        denoised_results['Spectral Subtraction'] = self.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
        
        print("Applying Wavelet Denoising...")
        denoised_results['Wavelet'] = self.wavelet_denoising.wavelet_denoise(noisy_signal)
        
        print("Applying Adaptive Filter...")
        estimated_noise, _ = self.adaptive_filter.lms_filter(
            noise_signal, noisy_signal,
            filter_order=self.adaptive_filter.filter_order,
            step_size=self.adaptive_filter.step_size
        )
        denoised_results['Adaptive'] = noisy_signal - estimated_noise
        
        if self.use_dl:
            print("Applying Deep Learning Denoising...")
            try:
                dl_denoised = self.dl_denoiser.denoise(noisy_signal)
                denoised_results['Deep Learning'] = dl_denoised
            except Exception as e:
                print(f"Deep learning denoising failed: {e}")
        
        comparison_results = self.evaluation.compare_algorithms(
            clean_signal, noisy_signal, denoised_results
        )
        
        report = self.evaluation.generate_report(comparison_results)
        print("\n" + report)
        
        if save_results:
            self.save_results(input_path, clean_signal, noisy_signal, 
                            denoised_results, comparison_results)
        
        return {
            'clean_signal': clean_signal,
            'noisy_signal': noisy_signal,
            'denoised_results': denoised_results,
            'comparison_results': comparison_results
        }

    def process_multichannel_file(self, input_path: str,
                                 noise_type: str = 'white',
                                 snr_db: float = config.DEFAULT_SNR,
                                 save_results: bool = True) -> Dict:
        """Process multi-channel audio file with denoising.
        
        Args:
            input_path: Path to input audio file
            noise_type: Type of noise to add
            snr_db: Signal-to-noise ratio in dB
            save_results: Whether to save results to disk
            
        Returns:
            Dictionary containing all processing results
        """
        if not self.use_multichannel:
            print("Multi-channel support not enabled")
            return self.process_single_file(input_path, noise_type, snr_db, save_results)
        
        print(f"\nProcessing multi-channel file: {input_path}")
        
        clean_signal, sr = self.data_loader.load_audio(input_path)
        
        if len(clean_signal.shape) == 1:
            print("Audio is mono, converting to stereo")
            clean_signal = np.column_stack([clean_signal, clean_signal])
        
        print(f"Loaded audio: {clean_signal.shape}, {sr} Hz")
        
        noisy_signal, noise_signal = self.noise_generator.add_noise(
            clean_signal, noise_type=noise_type, snr_db=snr_db
        )
        print(f"Added {noise_type} noise at {snr_db} dB SNR")
        
        denoised_results = {}
        
        for algorithm in ['wiener', 'spectral', 'wavelet', 'adaptive']:
            print(f"\nApplying {algorithm.capitalize()} Filter...")
            denoised = self.multichannel_system.process_multichannel(
                noisy_signal, noise_type=noise_type, snr_db=snr_db, algorithm=algorithm
            )
            denoised_results[algorithm.capitalize()] = denoised
        
        comparison_results = {}
        for channel in range(clean_signal.shape[1]):
            channel_denoised = {k: v[:, channel] for k, v in denoised_results.items()}
            channel_comparison = self.evaluation.compare_algorithms(
                clean_signal[:, channel], noisy_signal[:, channel], channel_denoised
            )
            comparison_results[f'Channel_{channel}'] = channel_comparison
        
        if save_results:
            self.save_multichannel_results(input_path, clean_signal, noisy_signal,
                                          denoised_results, comparison_results)
        
        return {
            'clean_signal': clean_signal,
            'noisy_signal': noisy_signal,
            'denoised_results': denoised_results,
            'comparison_results': comparison_results
        }

    def save_results(self, input_path: str, clean_signal: np.ndarray,
                    noisy_signal: np.ndarray, denoised_results: Dict,
                    comparison_results: Dict) -> None:
        """Save processing results to disk.
        
        Args:
            input_path: Path to input audio file
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_results: Dictionary of denoised signals
            comparison_results: Performance comparison results
        """
        input_name = Path(input_path).stem
        output_dir = self.results_dir / input_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving results to: {output_dir}")
        
        self.data_loader.save_audio(clean_signal, output_dir / 'clean.wav')
        self.data_loader.save_audio(noisy_signal, output_dir / 'noisy.wav')
        
        for algorithm, denoised_signal in denoised_results.items():
            safe_name = algorithm.replace(' ', '_')
            self.data_loader.save_audio(denoised_signal, output_dir / f'{safe_name}.wav')
        
        report = self.evaluation.generate_report(comparison_results)
        with open(output_dir / 'report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"Saved audio files and report")

    def save_multichannel_results(self, input_path: str, clean_signal: np.ndarray,
                                  noisy_signal: np.ndarray, denoised_results: Dict,
                                  comparison_results: Dict) -> None:
        """Save multi-channel processing results to disk.
        
        Args:
            input_path: Path to input audio file
            clean_signal: Original clean signal
            noisy_signal: Noisy signal
            denoised_results: Dictionary of denoised signals
            comparison_results: Performance comparison results
        """
        input_name = Path(input_path).stem
        output_dir = self.results_dir / f"{input_name}_multichannel"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving multi-channel results to: {output_dir}")
        
        self.data_loader.save_audio(clean_signal, output_dir / 'clean.wav')
        self.data_loader.save_audio(noisy_signal, output_dir / 'noisy.wav')
        
        for algorithm, denoised_signal in denoised_results.items():
            safe_name = algorithm.replace(' ', '_')
            self.data_loader.save_audio(denoised_signal, output_dir / f'{safe_name}.wav')
        
        with open(output_dir / 'report.txt', 'w', encoding='utf-8') as f:
            for channel, results in comparison_results.items():
                f.write(f"\n{channel}:\n")
                f.write(self.evaluation.generate_report(results))
        
        print(f"Saved multi-channel audio files and report")

    def visualize_results(self, results: Dict, save_plots: bool = True) -> None:
        """Generate visualization charts.
        
        Args:
            results: Dictionary containing processing results
            save_plots: Whether to save charts to disk
        """
        print("\nGenerating visualizations...")
        
        clean_signal = results['clean_signal']
        noisy_signal = results['noisy_signal']
        denoised_results = results['denoised_results']
        comparison_results = results['comparison_results']
        
        signals = {
            'Clean': clean_signal,
            'Noisy': noisy_signal,
            **{name: signal for name, signal in denoised_results.items()}
        }
        
        if save_plots:
            output_dir = self.results_dir / results['input_name']
            self.visualization.plot_waveform(
                signals, 
                title="Waveform Comparison",
                save_path=output_dir / 'waveforms.png'
            )
            
            self.visualization.plot_spectrograms(
                signals,
                title="Spectrogram Comparison",
                save_path=output_dir / 'spectrograms.png'
            )
            
            self.visualization.plot_frequency_spectrum(
                signals,
                title="Frequency Spectrum Comparison",
                save_path=output_dir / 'spectrum.png'
            )
            
            self.visualization.plot_denoising_comparison(
                clean_signal, noisy_signal, denoised_results,
                title="Denoising Comparison",
                save_path=output_dir / 'denoising_comparison.png'
            )
            
            self.visualization.plot_performance_comparison(
                comparison_results,
                title="Performance Comparison",
                save_path=output_dir / 'performance_comparison.png'
            )
            
            self.visualization.plot_snr_comparison(
                comparison_results,
                title="SNR Comparison",
                save_path=output_dir / 'snr_comparison.png'
            )
        else:
            self.visualization.plot_waveform(signals, title="Waveform Comparison")
            self.visualization.plot_spectrograms(signals, title="Spectrogram Comparison")
            self.visualization.plot_frequency_spectrum(signals, title="Frequency Spectrum Comparison")
            self.visualization.plot_denoising_comparison(clean_signal, noisy_signal, denoised_results)
            self.visualization.plot_performance_comparison(comparison_results)
            self.visualization.plot_snr_comparison(comparison_results)
        
        print("Visualizations generated")


def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Speech Signal Denoising Simulation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file with default settings
  python main_enhanced.py --input audio.wav
  
  # Process with JIT optimization
  python main_enhanced.py --input audio.wav --jit
  
  # Process with all optimizations
  python main_enhanced.py --input audio.wav --jit --memory-pool --dl --multichannel
  
  # Process multi-channel file
  python main_enhanced.py --input stereo.wav --multichannel
        """
    )
    
    parser.add_argument('--input', type=str, help='Input audio file path')
    parser.add_argument('--noise', type=str, default='white',
                       choices=['white', 'pink', 'environment'],
                       help='Noise type (default: white)')
    parser.add_argument('--snr', type=float, default=config.DEFAULT_SNR,
                       help='Signal-to-Noise Ratio in dB (default: 10)')
    parser.add_argument('--visualize', action='store_true', 
                       help='Generate visualizations')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to disk')
    
    parser.add_argument('--jit', action='store_true',
                       help='Enable JIT-optimized filters')
    parser.add_argument('--memory-pool', action='store_true',
                       help='Enable memory pooling')
    parser.add_argument('--dl', action='store_true',
                       help='Enable deep learning denoising')
    parser.add_argument('--multichannel', action='store_true',
                       help='Enable multi-channel support')
    
    args = parser.parse_args()
    
    if not args.input:
        parser.print_help()
        sys.exit(1)
    
    system = EnhancedSpeechDenoisingSystem(
        use_jit=args.jit,
        use_memory_pool=args.memory_pool,
        use_dl=args.dl,
        use_multichannel=args.multichannel
    )
    
    try:
        if args.multichannel:
            results = system.process_multichannel_file(
                args.input,
                noise_type=args.noise,
                snr_db=args.snr,
                save_results=not args.no_save
            )
        else:
            results = system.process_single_file(
                args.input,
                noise_type=args.noise,
                snr_db=args.snr,
                save_results=not args.no_save
            )
        
        if args.visualize:
            results['input_name'] = Path(args.input).stem
            system.visualize_results(results, save_plots=not args.no_save)
        
        print("\n" + "=" * 50)
        print("Processing completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\nError: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
