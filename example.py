"""
Example script: Demonstrates how to use the Speech Signal Denoising Simulation System
"""

import numpy as np
import soundfile as sf
from pathlib import Path

from main import SpeechDenoisingSystem
import config


def generate_test_audio(duration=5.0, sample_rate=16000):
    """
    Generate test audio signal (sine wave combination)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    signal = (0.5 * np.sin(2 * np.pi * 440 * t) + 
              0.3 * np.sin(2 * np.pi * 880 * t) + 
              0.2 * np.sin(2 * np.pi * 1320 * t))
    
    envelope = np.exp(-t / duration)
    signal = signal * envelope
    
    return signal


def run_example():
    """
    Run example demonstration
    """
    print("=" * 60)
    print("Speech Signal Denoising Simulation System - Example Demo")
    print("=" * 60)
    
    # Create necessary directories
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    # Generate test audio
    print("\n1. Generating test audio...")
    test_signal = generate_test_audio(duration=5.0)
    test_file = data_dir / 'test_audio.wav'
    
    sf.write(str(test_file), test_signal, config.SAMPLE_RATE)
    print(f"   Test audio saved to: {test_file}")
    
    # Create system instance
    print("\n2. Initializing denoising system...")
    system = SpeechDenoisingSystem()
    print("   System initialized")
    
    # Process test audio
    print("\n3. Processing test audio (white noise, 10dB SNR)...")
    results = system.process_single_file(
        str(test_file),
        noise_type='white',
        snr_db=10,
        save_results=True
    )
    
    # Generate visualizations
    print("\n4. Generating visualization results...")
    results['input_name'] = 'test_audio'
    system.visualize_results(results, save_plots=True)
    
    # Demonstrate different noise types
    print("\n5. Demonstrating different noise types...")
    noise_types = ['white', 'pink', 'environment']
    
    for noise_type in noise_types:
        noise_name = config.NOISE_TYPES.get(noise_type, noise_type)
        print(f"\n   Processing {noise_name}...")
        results_noise = system.process_single_file(
            str(test_file),
            noise_type=noise_type,
            snr_db=10,
            save_results=False
        )
        
        comparison = results_noise['comparison_results']
        best_snr = max(comparison[alg]['SNR_improvement'] 
                      for alg in comparison.keys())
        best_alg = [alg for alg in comparison.keys() 
                   if comparison[alg]['SNR_improvement'] == best_snr][0]
        
        print(f"   Best algorithm: {best_alg} (SNR improvement: {best_snr:.2f} dB)")
    
    # Demonstrate different SNR levels
    print("\n6. Demonstrating different SNR levels...")
    snr_levels = [0, 5, 10, 15, 20]
    
    for snr in snr_levels:
        print(f"\n   Processing {snr} dB SNR...")
        results_snr = system.process_single_file(
            str(test_file),
            noise_type='white',
            snr_db=snr,
            save_results=False
        )
        
        comparison = results_snr['comparison_results']
        wiener_snr = comparison['Wiener']['SNR_denoised']
        print(f"   Wiener filter SNR after: {wiener_snr:.2f} dB")
    
    print("\n" + "=" * 60)
    print("Example demonstration completed!")
    print("=" * 60)
    print("\nResults saved to results/ directory")
    print("You can view the following files:")
    print("  - results/test_audio/ (audio files and report)")
    print("  - results/test_audio/*.png (visualization charts)")
    print("\nUse the following command to run the full system:")
    print("  python main.py --input data/test_audio.wav --visualize")
    print("=" * 60)


if __name__ == '__main__':
    run_example()
