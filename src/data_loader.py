import os
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import config


class DataLoader:
    def __init__(self, sample_rate: int = config.SAMPLE_RATE, 
                 use_cache: bool = True,
                 cache_size: int = 50):
        """Initialize audio data loader with caching support.
        
        Args:
            sample_rate: Audio sample rate in Hz
            use_cache: Whether to cache loaded audio files
            cache_size: Maximum number of files to cache
        """
        self.sample_rate = sample_rate
        self.supported_formats = config.AUDIO_FORMATS
        self.use_cache = use_cache
        self.cache_size = cache_size
        
        # Audio cache (音频缓存）
        self._audio_cache: Dict[str, Tuple[np.ndarray, int]] = {}
        
        # Thread pool for parallel loading (并行加载的线程池）
        self._executor = ThreadPoolExecutor(max_workers=4)

    def _get_cache_key(self, file_path: Path) -> str:
        """Generate cache key for file."""
        return str(file_path.absolute())

    def _get_from_cache(self, file_path: Path) -> Optional[Tuple[np.ndarray, int]]:
        """Get audio from cache if available."""
        if not self.use_cache:
            return None
        
        cache_key = self._get_cache_key(file_path)
        if cache_key in self._audio_cache:
            return self._audio_cache[cache_key]
        return None

    def _add_to_cache(self, file_path: Path, audio: np.ndarray, sr: int) -> None:
        """Add audio to cache."""
        if not self.use_cache:
            return
        
        cache_key = self._get_cache_key(file_path)
        
        # Implement LRU cache (实现LRU缓存）
        if len(self._audio_cache) >= self.cache_size:
            self._audio_cache.pop(next(iter(self._audio_cache)))
        
        self._audio_cache[cache_key] = (audio.copy(), sr)

    def clear_cache(self) -> None:
        """Clear audio cache."""
        self._audio_cache.clear()

    def load_audio(self, file_path: Union[str, Path], 
                  force_reload: bool = False) -> Tuple[np.ndarray, int]:
        """Load audio file with error handling and caching.
        
        Args:
            file_path: Path to audio file
            force_reload: Force reload even if cached
            
        Returns:
            Tuple of (audio_data, sample_rate)
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is unsupported
            RuntimeError: If file is corrupted
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        if file_path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported audio format: {file_path.suffix}")
        
        # Check cache (检查缓存）
        if not force_reload:
            cached = self._get_from_cache(file_path)
            if cached is not None:
                return cached
        
        try:
            audio, sr = sf.read(str(file_path))
            
            # Handle multi-channel audio (处理多声道音频）
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Remove DC offset (移除DC偏移）
            audio = audio - np.mean(audio)
            
            # Normalize audio to prevent clipping (归一化音频以防止削波）
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val
            
            # Resample if necessary with improved quality (必要时使用更高质量的重采样）
            if sr != self.sample_rate:
                # 使用更好的重采样质量，牺牲一些性能
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate, res_type='kaiser_best')
            
            # Add to cache (添加到缓存）
            self._add_to_cache(file_path, audio, self.sample_rate)
            
            return audio, self.sample_rate
        except sf.LibsndfileError as e:
            raise RuntimeError(f"Audio file corrupted or invalid format: {file_path}")
        except Exception as e:
            raise RuntimeError(f"Error loading audio file {file_path}: {str(e)}")

    def load_audio_batch(self, file_paths: List[Union[str, Path]],
                        force_reload: bool = False,
                        show_progress: bool = True) -> List[Tuple[Path, np.ndarray, int]]:
        """Load multiple audio files in parallel.
        
        Args:
            file_paths: List of file paths to load
            force_reload: Force reload even if cached
            show_progress: Show loading progress
            
        Returns:
            List of (file_path, audio_data, sample_rate) tuples
        """
        results = []
        file_paths = [Path(fp) for fp in file_paths]
        
        futures = {}
        for file_path in file_paths:
            future = self._executor.submit(self.load_audio, file_path, force_reload)
            futures[future] = file_path
        
        for i, future in enumerate(as_completed(futures), 1):
            file_path = futures[future]
            try:
                audio, sr = future.result()
                results.append((file_path, audio, sr))
                if show_progress:
                    print(f"Loaded {i}/{len(file_paths)}: {file_path.name}")
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {str(e)}")
        
        return results

    def load_dataset(self, dataset_path: Union[str, Path], 
                     subset: Optional[int] = 100,
                     parallel: bool = True) -> List[Tuple[str, np.ndarray]]:
        """Load audio dataset from directory with optional parallel processing.
        
        Args:
            dataset_path: Path to dataset directory
            subset: Number of files to process (default: 100, None for all)
            parallel: Use parallel loading
            
        Returns:
            List of (filename, audio_data) tuples
        """
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
        
        # Collect all audio files (收集所有音频文件）
        audio_files = []
        
        if dataset_path.is_file():
            audio_data, _ = self.load_audio(dataset_path)
            audio_files.append((dataset_path.name, audio_data))
        else:
            for root, dirs, files in os.walk(dataset_path):
                for file in files:
                    if Path(file).suffix.lower() in self.supported_formats:
                        file_path = Path(root) / file
                        audio_files.append(file_path)
        
        if subset is not None and len(audio_files) > subset:
            audio_files = audio_files[:subset]
        
        # Load files (加载文件）
        if parallel and len(audio_files) > 1:
            results = self.load_audio_batch(audio_files, show_progress=False)
            audio_data_list = [(str(fp.relative_to(dataset_path)), audio) 
                              for fp, audio, _ in results]
        else:
            audio_data_list = []
            for file_path in audio_files:
                try:
                    audio_data, _ = self.load_audio(file_path)
                    relative_path = file_path.relative_to(dataset_path)
                    audio_data_list.append((str(relative_path), audio_data))
                except Exception as e:
                    print(f"Warning: Failed to load {file_path}: {str(e)}")
        
        return audio_data_list
    
    def load_dataset_batches(self, dataset_path: Union[str, Path],
                          batch_size: int = 100,
                          max_batches: Optional[int] = None,
                          parallel: bool = True) -> List[List[Tuple[str, np.ndarray]]]:
        """Load audio dataset in batches.
        
        Args:
            dataset_path: Path to dataset directory
            batch_size: Number of files per batch (default: 100)
            max_batches: Maximum number of batches to load (None for all)
            parallel: Use parallel loading
            
        Returns:
            List of batches, where each batch is a list of (filename, audio_data) tuples
        """
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
        
        # Collect all audio files
        audio_files = []
        
        if dataset_path.is_file():
            audio_data, _ = self.load_audio(dataset_path)
            audio_files.append((dataset_path.name, audio_data))
        else:
            for root, dirs, files in os.walk(dataset_path):
                for file in files:
                    if Path(file).suffix.lower() in self.supported_formats:
                        file_path = Path(root) / file
                        audio_files.append(file_path)
        
        if not audio_files:
            print(f"Warning: No audio files found in {dataset_path}")
            return []
        
        # Split into batches
        batches = []
        total_files = len(audio_files)
        
        if max_batches is not None:
            audio_files = audio_files[:batch_size * max_batches]
        
        for i in range(0, len(audio_files), batch_size):
            batch_files = audio_files[i:i + batch_size]
            batches.append(batch_files)
        
        # Load each batch
        batch_results = []
        for batch_idx, batch_files in enumerate(batches, 1):
            print(f"\nLoading batch {batch_idx}/{len(batches)} ({len(batch_files)} files)...")
            
            if parallel and len(batch_files) > 1:
                results = self.load_audio_batch(batch_files, show_progress=False)
                audio_data_list = [(str(fp.relative_to(dataset_path)), audio) 
                                  for fp, audio, _ in results]
            else:
                audio_data_list = []
                for file_path in batch_files:
                    try:
                        audio_data, _ = self.load_audio(file_path)
                        relative_path = file_path.relative_to(dataset_path)
                        audio_data_list.append((str(relative_path), audio_data))
                    except Exception as e:
                        print(f"Warning: Failed to load {file_path}: {str(e)}")
            
            batch_results.append(audio_data_list)
            print(f"Batch {batch_idx} completed: {len(audio_data_list)} files loaded")
        
        print(f"\nTotal: {sum(len(batch) for batch in batch_results)} files loaded in {len(batch_results)} batches")
        return batch_results

    def save_audio(self, audio: np.ndarray, file_path: Union[str, Path], 
                   sample_rate: Optional[int] = None,
                   subtype: str = 'PCM_16') -> None:
        """Save audio to file with error handling.
        
        Args:
            audio: Audio data to save
            file_path: Output file path
            sample_rate: Sample rate (uses default if None)
            subtype: Audio subtype (PCM_16, PCM_24, FLOAT, etc.)
        """
        file_path = Path(file_path)
        
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        # Create directory if needed (必要时创建目录）
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Validate audio data (验证音频数据）
        if not isinstance(audio, np.ndarray):
            raise TypeError("Audio data must be numpy array")
        
        if len(audio) == 0:
            raise ValueError("Audio data is empty")
        
        # Normalize audio to prevent clipping (归一化音频以防止削波）
        max_val = np.max(np.abs(audio))
        if max_val > 1.0:
            print(f"Warning: Audio exceeds 1.0 (max={max_val:.2f}), normalizing...")
            audio = audio / max_val
        
        try:
            sf.write(str(file_path), audio, sample_rate, subtype=subtype)
        except Exception as e:
            raise RuntimeError(f"Error saving audio file {file_path}: {str(e)}")

    def normalize_audio(self, audio: np.ndarray, target_level: float = 0.95) -> np.ndarray:
        """Normalize audio to target level.
        
        Args:
            audio: Input audio
            target_level: Target peak level (0-1)
            
        Returns:
            Normalized audio
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio * (target_level / max_val)
        return audio

    def add_silence(self, audio: np.ndarray, duration: float, 
                    position: str = 'end') -> np.ndarray:
        """Add silence to audio.
        
        Args:
            audio: Input audio
            duration: Silence duration in seconds
            position: Where to add silence ('beginning', 'end', 'both')
            
        Returns:
            Audio with silence added
        """
        silence_samples = int(duration * self.sample_rate)
        silence = np.zeros(silence_samples)
        
        if position == 'beginning':
            return np.concatenate([silence, audio])
        elif position == 'end':
            return np.concatenate([audio, silence])
        elif position == 'both':
            return np.concatenate([silence, audio, silence])
        else:
            raise ValueError(f"Invalid position: {position}")

    def trim_silence(self, audio: np.ndarray, 
                     threshold: float = 0.01,
                     frame_length: int = 2048,
                     hop_length: int = 512) -> np.ndarray:
        """Trim silence from beginning and end of audio.
        
        Args:
            audio: Input audio
            threshold: Silence threshold
            frame_length: Frame length for analysis
            hop_length: Hop length for analysis
            
        Returns:
            Trimmed audio
        """
        # Use librosa's trim function (使用librosa的trim函数）
        trimmed, _ = librosa.effects.trim(audio, 
                                          top_db=20 * np.log10(threshold),
                                          frame_length=frame_length,
                                          hop_length=hop_length)
        return trimmed

    def get_audio_info(self, audio: np.ndarray) -> dict:
        """Get comprehensive audio information.
        
        Args:
            audio: Input audio
            
        Returns:
            Dictionary with audio statistics
        """
        return {
            'duration': len(audio) / self.sample_rate,
            'samples': len(audio),
            'sample_rate': self.sample_rate,
            'max_amplitude': np.max(np.abs(audio)),
            'min_amplitude': np.min(audio),
            'rms': np.sqrt(np.mean(audio ** 2)),
            'mean': np.mean(audio),
            'std': np.std(audio),
            'dynamic_range_db': 20 * np.log10(np.max(np.abs(audio)) / (np.mean(np.abs(audio)) + 1e-10))
        }

    def __del__(self):
        """Cleanup executor on deletion."""
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=False)
