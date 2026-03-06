import numpy as np
import soundfile as sf

# Generate a simple test audio signal (sine wave)
sample_rate = 16000
duration = 5.0  # 5 seconds
t = np.linspace(0, duration, int(sample_rate * duration))
frequency = 440  # A4 note
audio = 0.5 * np.sin(2 * np.pi * frequency * t)

# Save as WAV file
output_path = 'data/test_audio.wav'
sf.write(output_path, audio, sample_rate)

print(f"Test audio file created: {output_path}")
print(f"Duration: {duration} seconds")
print(f"Sample rate: {sample_rate} Hz")
print(f"Frequency: {frequency} Hz")
print(f"Samples: {len(audio)}")