"""
Deep Learning Denoising
深度学习降噪

This module provides deep learning-based audio denoising using neural networks.
本模块使用神经网络提供基于深度学习的音频降噪。
"""

import numpy as np
from typing import List, Dict, Optional
import config

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. Deep learning denoising disabled.")
    print("警告：TensorFlow不可用。深度学习降噪已禁用。")

try:
    import torch
    import torch.nn as nn
    import torchaudio
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class DeepLearningDenoiser:
    """Deep learning-based audio denoising using TensorFlow."""
    
    def __init__(self, model_type: str = 'rnn',
                 sample_rate: int = config.SAMPLE_RATE):
        """Initialize deep learning denoiser.
        
        Args:
            model_type: Type of model ('rnn', 'cnn', 'transformer')
            sample_rate: Audio sample rate in Hz
        """
        self.model_type = model_type
        self.sample_rate = sample_rate
        self.model = None
        
        if TENSORFLOW_AVAILABLE:
            self.model = self._build_model()
        else:
            print("TensorFlow not available, deep learning denoising disabled")
    
    def _build_model(self) -> Optional[tf.keras.Model]:
        """Build deep learning model.
        
        Returns:
            Compiled Keras model or None if TensorFlow unavailable
        """
        if not TENSORFLOW_AVAILABLE:
            return None
        
        if self.model_type == 'rnn':
            # LSTM-based denoiser (基于LSTM的降噪器）
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(None, 1)),
                tf.keras.layers.LSTM(128, return_sequences=True),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.LSTM(64, return_sequences=True),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(1))
            ])
        
        elif self.model_type == 'cnn':
            # CNN-based denoiser (基于CNN的降噪器）
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(None, 1)),
                tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Conv1D(128, 3, activation='relu', padding='same'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Conv1D(1, 3, activation='linear', padding='same')
            ])
        
        elif self.model_type == 'transformer':
            # Transformer-based denoiser (基于Transformer的降噪器）
            inputs = tf.keras.Input(shape=(None, 1))
            
            # Multi-head attention (多头注意力）
            x = tf.keras.layers.MultiHeadAttention(
                num_heads=8, key_dim=64
            )(inputs, inputs)
            
            # Feed-forward network (前馈网络）
            x = tf.keras.layers.LayerNormalization()(x)
            x = tf.keras.layers.Dense(256, activation='relu')(x)
            x = tf.keras.layers.Dropout(0.1)(x)
            x = tf.keras.layers.Dense(1)(x)
            
            model = tf.keras.Model(inputs=inputs, outputs=x)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def train_model(self, clean_signals: List[np.ndarray],
                  noisy_signals: List[np.ndarray],
                  epochs: int = 100,
                  batch_size: int = 32,
                  validation_split: float = 0.2):
        """Train deep learning model.
        
        Args:
            clean_signals: List of clean audio signals
            noisy_signals: List of noisy audio signals
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Fraction of data for validation
            
        Returns:
            Training history
        """
        if not TENSORFLOW_AVAILABLE or self.model is None:
            print("Cannot train: TensorFlow or model not available")
            return None
        
        # Prepare data (准备数据）
        X_train = np.array(noisy_signals)
        y_train = np.array(clean_signals)
        
        # Add dimension for CNN/LSTM (为CNN/LSTM添加维度）
        X_train = X_train[..., np.newaxis]
        y_train = y_train[..., np.newaxis]
        
        print(f"Training {self.model_type} model...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        
        # Train model (训练模型）
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    patience=10,
                    restore_best_weights=True
                )
            ],
            verbose=1
        )
        
        print("Training completed!")
        return history
    
    def denoise(self, noisy_signal: np.ndarray) -> np.ndarray:
        """Denoise signal using trained model.
        
        Args:
            noisy_signal: Noisy audio signal
            
        Returns:
            Denoised audio signal
        """
        if not TENSORFLOW_AVAILABLE or self.model is None:
            print("Cannot denoise: TensorFlow or model not available")
            return noisy_signal
        
        # Prepare input (准备输入）
        X = noisy_signal[np.newaxis, ..., np.newaxis]
        
        # Predict (预测）
        denoised = self.model.predict(X, verbose=0)
        
        # Remove extra dimensions (移除额外维度）
        denoised = denoised[0, :, 0]
        
        return denoised
    
    def save_model(self, filepath: str):
        """Save trained model to file.
        
        Args:
            filepath: Path to save model
        """
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from file.
        
        Args:
            filepath: Path to load model from
        """
        if TENSORFLOW_AVAILABLE:
            self.model = tf.keras.models.load_model(filepath)
            print(f"Model loaded from {filepath}")


class TorchDenoiser:
    """Deep learning denoising using PyTorch."""
    
    def __init__(self, model_type: str = 'rnn',
                 sample_rate: int = config.SAMPLE_RATE):
        """Initialize PyTorch denoiser.
        
        Args:
            model_type: Type of model ('rnn', 'cnn', 'transformer')
            sample_rate: Audio sample rate in Hz
        """
        self.model_type = model_type
        self.sample_rate = sample_rate
        self.model = None
        
        if TORCH_AVAILABLE:
            self.model = self._build_model()
        else:
            print("PyTorch not available, deep learning denoising disabled")
    
    def _build_model(self) -> Optional[nn.Module]:
        """Build PyTorch model.
        
        Returns:
            PyTorch model or None if unavailable
        """
        if not TORCH_AVAILABLE:
            return None
        
        if self.model_type == 'rnn':
            # LSTM-based denoiser (基于LSTM的降噪器）
            class LSTMDenoiser(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lstm1 = nn.LSTM(1, 128, batch_first=True)
                    self.lstm2 = nn.LSTM(128, 64, batch_first=True)
                    self.fc = nn.Linear(64, 1)
                
                def forward(self, x):
                    x, _ = self.lstm1(x)
                    x, _ = self.lstm2(x)
                    x = self.fc(x)
                    return x
            
            model = LSTMDenoiser()
        
        elif self.model_type == 'cnn':
            # CNN-based denoiser (基于CNN的降噪器）
            class CNNDenoiser(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = nn.Conv1d(1, 64, 3, padding=1)
                    self.bn1 = nn.BatchNorm1d(64)
                    self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
                    self.bn2 = nn.BatchNorm1d(128)
                    self.conv3 = nn.Conv1d(128, 1, 3, padding=1)
                
                def forward(self, x):
                    x = torch.relu(self.bn1(self.conv1(x)))
                    x = torch.relu(self.bn2(self.conv2(x)))
                    x = self.conv3(x)
                    return x
            
            model = CNNDenoiser()
        
        elif self.model_type == 'transformer':
            # Transformer-based denoiser (基于Transformer的降噪器）
            class TransformerDenoiser(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embedding = nn.Linear(1, 256)
                    self.transformer = nn.Transformer(
                        d_model=256, nhead=8, num_encoder_layers=6
                    )
                    self.fc = nn.Linear(256, 1)
                
                def forward(self, x):
                    x = self.embedding(x)
                    x = x.permute(1, 0, 2)
                    x = self.transformer(x)
                    x = x.permute(1, 0, 2)
                    x = self.fc(x)
                    return x
            
            model = TransformerDenoiser()
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return model
    
    def train_model(self, clean_signals: List[np.ndarray],
                  noisy_signals: List[np.ndarray],
                  epochs: int = 100,
                  batch_size: int = 32,
                  learning_rate: float = 0.001):
        """Train PyTorch model.
        
        Args:
            clean_signals: List of clean audio signals
            noisy_signals: List of noisy audio signals
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate for optimizer
            
        Returns:
            Training history
        """
        if not TORCH_AVAILABLE or self.model is None:
            print("Cannot train: PyTorch or model not available")
            return None
        
        # Prepare data (准备数据）
        X_train = torch.FloatTensor(noisy_signals)[..., np.newaxis]
        y_train = torch.FloatTensor(clean_signals)[..., np.newaxis]
        
        # Setup training (设置训练）
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        print(f"Training PyTorch {self.model_type} model...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        
        history = {'loss': []}
        
        # Training loop (训练循环）
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for i in range(0, len(X_train), batch_size):
                # Get batch (获取批次）
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                
                # Forward pass (前向传播）
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                # Backward pass and optimize (反向传播和优化）
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            # Record loss (记录损失）
            avg_loss = epoch_loss / (len(X_train) / batch_size)
            history['loss'].append(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        
        print("Training completed!")
        return history
    
    def denoise(self, noisy_signal: np.ndarray) -> np.ndarray:
        """Denoise signal using trained PyTorch model.
        
        Args:
            noisy_signal: Noisy audio signal
            
        Returns:
            Denoised audio signal
        """
        if not TORCH_AVAILABLE or self.model is None:
            print("Cannot denoise: PyTorch or model not available")
            return noisy_signal
        
        # Prepare input (准备输入）
        self.model.eval()
        with torch.no_grad():
            X = torch.FloatTensor(noisy_signal[np.newaxis, ..., np.newaxis])
            denoised_tensor = self.model(X)
        
        # Convert to numpy (转换为numpy）
        denoised = denoised_tensor.numpy()[0, :, 0]
        
        return denoised
    
    def save_model(self, filepath: str):
        """Save trained PyTorch model to file.
        
        Args:
            filepath: Path to save model
        """
        if self.model is not None:
            torch.save(self.model.state_dict(), filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained PyTorch model from file.
        
        Args:
            filepath: Path to load model from
        """
        if TORCH_AVAILABLE:
            self.model.load_state_dict(torch.load(filepath))
            print(f"Model loaded from {filepath}")


class HybridDenoiser:
    """Hybrid denoiser combining traditional and deep learning methods."""
    
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        """Initialize hybrid denoiser.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        
        # Import traditional denoisers (导入传统降噪器）
        from jit_optimized_filters import JITOptimizedWienerFilter
        from src.wiener_filter import WienerFilter
        
        self.wiener_traditional = WienerFilter(sample_rate=sample_rate)
        self.wiener_jit = JITOptimizedWienerFilter(sample_rate=sample_rate)
        
        # Initialize deep learning denoisers (初始化深度学习降噪器）
        self.dl_tensorflow = DeepLearningDenoiser(model_type='rnn', sample_rate=sample_rate)
        self.dl_torch = TorchDenoiser(model_type='cnn', sample_rate=sample_rate)
    
    def denoise_hybrid(self, noisy_signal: np.ndarray,
                     method: str = 'ensemble') -> np.ndarray:
        """Apply hybrid denoising.
        
        Args:
            noisy_signal: Noisy audio signal
            method: Denoising method ('traditional', 'deep_learning', 'ensemble')
            
        Returns:
            Denoised audio signal
        """
        if method == 'traditional':
            # Use traditional Wiener filter (使用传统维纳滤波器）
            print("Using traditional Wiener filter")
            return self.wiener_jit.apply_wiener_filter(noisy_signal)
        
        elif method == 'deep_learning':
            # Use deep learning model (使用深度学习模型）
            print("Using deep learning model")
            
            if TENSORFLOW_AVAILABLE and self.dl_tensorflow.model is not None:
                return self.dl_tensorflow.denoise(noisy_signal)
            elif TORCH_AVAILABLE and self.dl_torch.model is not None:
                return self.dl_torch.denoise(noisy_signal)
            else:
                print("Deep learning models not available, falling back to traditional")
                return self.wiener_jit.apply_wiener_filter(noisy_signal)
        
        elif method == 'ensemble':
            # Use ensemble of methods (使用方法集成）
            print("Using ensemble method")
            
            # Get results from different methods (从不同方法获取结果）
            result_traditional = self.wiener_jit.apply_wiener_filter(noisy_signal)
            
            if TENSORFLOW_AVAILABLE and self.dl_tensorflow.model is not None:
                result_dl = self.dl_tensorflow.denoise(noisy_signal)
                # Average the results (平均结果）
                denoised = (result_traditional + result_dl) / 2
            else:
                denoised = result_traditional
            
            return denoised
        
        else:
            raise ValueError(f"Unknown method: {method}")


# Example usage (使用示例）
if __name__ == '__main__':
    print("Deep Learning Denoising Module (深度学习降噪模块)")
    print("=" * 60)
    print()
    print("This module provides deep learning-based audio denoising.")
    print("本模块提供基于深度学习的音频降噪。")
    print()
    print("Available models (可用模型）:")
    print("  - RNN (LSTM-based)")
    print("  - CNN (Convolutional)")
    print("  - Transformer (Attention-based)")
    print()
    print("Usage (用法）:")
    print("  from deep_learning_denoising import DeepLearningDenoiser")
    print("  denoiser = DeepLearningDenoiser(model_type='rnn')")
    print("  denoiser.train_model(clean_signals, noisy_signals)")
    print("  denoised = denoiser.denoise(noisy_signal)")
    print()
    print("Note: Training requires large datasets for good results.")
    print("注意：训练需要大型数据集以获得良好结果。")
    print("=" * 60)
