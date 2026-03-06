import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
RESULTS_DIR = BASE_DIR / 'results'

AUDIO_FORMATS = ['.wav', '.flac', '.mp3', '.ogg', '.m4a']

SAMPLE_RATE = 16000

NOISE_TYPES = {
    'white': 'White Noise',
    'pink': 'Pink Noise',
    'environment': 'Environmental Noise'
}

DEFAULT_SNR = 10

WIENER_FILTER_CONFIG = {
    'frame_length': 1024,
    'hop_length': 512,
    'n_fft': 2048,
    'noise_frames': 25
}

SPECTRAL_SUBTRACTION_CONFIG = {
    'frame_length': 1024,
    'hop_length': 512,
    'n_fft': 2048,
    'alpha': 0.3,
    'beta': 0.1,
    'noise_frames': 25
}

WAVELET_DENOISING_CONFIG = {
    'wavelet': 'sym8',
    'level': 4,
    'threshold_mode': 'hard',
    'threshold_scale': 0.7
}

ADAPTIVE_FILTER_CONFIG = {
    'filter_order': 32,
    'step_size': 0.005,
    'algorithm': 'NLMS'
}

EVALUATION_METRICS = ['SNR', 'MSE', 'LSD']

VISUALIZATION_CONFIG = {
    'figsize': (15, 10),
    'dpi': 100,
    'save_format': 'png'
}
