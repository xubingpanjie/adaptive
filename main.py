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


class SpeechDenoisingSystem:
    def __init__(self):
        """Initialize speech denoising system with all required components.
        
        This class provides a complete pipeline for audio denoising including:
        - Audio loading and preprocessing
        - Noise generation
        - Multiple denoising algorithms
        - Performance evaluation
        - Visualization
        """
        self.data_loader = DataLoader()
        self.noise_generator = NoiseGenerator()
        self.wiener_filter = WienerFilter()
        self.spectral_subtraction = SpectralSubtraction()
        self.wavelet_denoising = WaveletDenoising()
        self.adaptive_filter = AdaptiveFilter()
        self.evaluation = Evaluation()
        self.visualization = Visualization()
        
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
        # 使用自适应维纳滤波器，调整beta参数以获得更好的去噪效果
        denoised_results['Wiener'] = self.wiener_filter.adaptive_wiener_filter(noisy_signal, beta=0.1)
        
        print("Applying Spectral Subtraction...")
        denoised_results['Spectral Subtraction'] = self.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
        
        print("Applying Wavelet Denoising...")
        denoised_results['Wavelet'] = self.wavelet_denoising.wavelet_denoise(noisy_signal)
        
        print("Applying Adaptive Filter...")
        denoised_results['Adaptive'] = self.adaptive_filter.adaptive_noise_cancellation(
            noisy_signal, noise_signal
        )
        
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

    def process_dataset(self, dataset_path: str,
                       noise_type: str = 'white',
                       snr_db: float = config.DEFAULT_SNR,
                       subset: Optional[int] = None) -> Dict:
        print(f"\nProcessing dataset: {dataset_path}")
        
        audio_files = self.data_loader.load_dataset(dataset_path, subset)
        print(f"Found {len(audio_files)} audio files")
        
        all_results = {}
        
        for idx, (filename, clean_signal) in enumerate(audio_files, 1):
            print(f"\n[{idx}/{len(audio_files)}] Processing: {filename}")
            
            noisy_signal, noise_signal = self.noise_generator.add_noise(
                clean_signal, noise_type=noise_type, snr_db=snr_db
            )
            
            denoised_results = {}
            denoised_results['Wiener'] = self.wiener_filter.apply_wiener_filter(noisy_signal)
            denoised_results['Spectral Subtraction'] = self.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
            denoised_results['Wavelet'] = self.wavelet_denoising.wavelet_denoise(noisy_signal)
            denoised_results['Adaptive'] = self.adaptive_filter.adaptive_noise_cancellation(
                noisy_signal, noise_signal
            )
            
            comparison_results = self.evaluation.compare_algorithms(
                clean_signal, noisy_signal, denoised_results
            )
            
            all_results[filename] = {
                'clean_signal': clean_signal,
                'noisy_signal': noisy_signal,
                'denoised_results': denoised_results,
                'comparison_results': comparison_results
            }
        
        self.generate_dataset_report(all_results)
        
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
            self.visualization.plot_frequency_spectrum(signals, title="Frequency Spectrum Comparison")
            self.visualization.plot_denoising_comparison(clean_signal, noisy_signal, denoised_results)
            self.visualization.plot_performance_comparison(comparison_results)
            self.visualization.plot_snr_comparison(comparison_results)
        
        print("Visualizations generated")

    def generate_dataset_report(self, all_results: Dict) -> None:
        """Generate summary report for dataset processing.
        
        Args:
            all_results: Dictionary of all file processing results
        """
        print("\nGenerating dataset report...")
        
        algorithms = ['Wiener', 'Spectral Subtraction', 'Wavelet', 'Adaptive']
        metrics = ['SNR_improvement', 'MSE', 'LSD', 'Correlation']
        
        summary_data = {}
        
        for algorithm in algorithms:
            summary_data[algorithm] = {}
            for metric in metrics:
                values = []
                for filename, results in all_results.items():
                    value = results['comparison_results'][algorithm][metric]
                    if value != float('inf'):
                        values.append(value)
                if values:
                    summary_data[algorithm][metric] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values)
                    }
        
        report_path = self.results_dir / 'dataset_summary.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Dataset Denoising Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            for algorithm in algorithms:
                f.write(f"\n{algorithm}:\n")
                for metric in metrics:
                    if metric in summary_data[algorithm]:
                        data = summary_data[algorithm][metric]
                        f.write(f"  {metric}:\n")
                        f.write(f"    Mean: {data['mean']:.4f}\n")
                        f.write(f"    Std:  {data['std']:.4f}\n")
                        f.write(f"    Min:  {data['min']:.4f}\n")
                        f.write(f"    Max:  {data['max']:.4f}\n")
        
        print(f"Dataset summary saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Speech Signal Denoising Simulation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file with default settings
  python main.py --input audio.wav
  
  # Process single file with custom noise type and SNR
  python main.py --input audio.wav --noise pink --snr 5
  
  # Process dataset
  python main.py --dataset ./data/clean --subset 10
  
  # Process with visualization
  python main.py --input audio.wav --visualize
        """
    )
    
    parser.add_argument('--input', type=str, help='Input audio file path')
    parser.add_argument('--dataset', type=str, help='Dataset directory path')
    parser.add_argument('--noise', type=str, default='white',
                       choices=['white', 'pink', 'environment'],
                       help='Noise type (default: white)')
    parser.add_argument('--snr', type=float, default=config.DEFAULT_SNR,
                       help='Signal-to-Noise Ratio in dB (default: 10)')
    parser.add_argument('--subset', type=int, help='Number of files to process from dataset')
    parser.add_argument('--visualize', action='store_true', 
                       help='Generate visualizations')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to disk')
    
    args = parser.parse_args()
    
    if not args.input and not args.dataset:
        parser.print_help()
        sys.exit(1)
    
    system = SpeechDenoisingSystem()
    
    try:
        if args.input:
            results = system.process_single_file(
                args.input,
                noise_type=args.noise,
                snr_db=args.snr,
                save_results=not args.no_save
            )
            
            if args.visualize:
                results['input_name'] = Path(args.input).stem
                system.visualize_results(results, save_plots=not args.no_save)
        
        elif args.dataset:
            results = system.process_dataset(
                args.dataset,
                noise_type=args.noise,
                snr_db=args.snr,
                subset=args.subset
            )
        
        print("\n" + "=" * 50)
        print("Processing completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\nError: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
