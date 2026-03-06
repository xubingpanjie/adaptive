# 基于维纳滤波的语音信号降噪仿真系统

这是一个完整的语音信号降噪仿真系统，实现了四种主流降噪算法：维纳滤波、谱减法、小波滤噪和自适应滤波，并提供了全面的性能评估和可视化功能。

## 功能特性

### 降噪算法
- **维纳滤波**：基于最小均方误差的最优滤波器
- **谱减法**：经典的频域降噪方法，支持多种变体
- **小波滤噪**：基于小波变换的多尺度降噪，支持多种阈值方法
- **自适应滤波**：LMS、NLMS、RLS等多种自适应算法

### 核心功能
- 支持多种音频格式（WAV, FLAC, MP3等）
- 可调节的噪声类型（白噪声、粉红噪声、环境噪声）
- 可配置的信噪比（SNR）
- 批量处理数据集
- 完整的性能评估指标（SNR、MSE、LSD、SDR等）
- 丰富的可视化功能（波形、频谱、性能对比图）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 处理单个音频文件

```bash
# 使用默认设置（白噪声，10dB SNR）
python main.py --input audio.wav

# 指定噪声类型和SNR
python main.py --input audio.wav --noise pink --snr 5

# 生成可视化结果
python main.py --input audio.wav --visualize
```

### 2. 处理数据集

```bash
# 处理整个数据集
python main.py --dataset ./data/clean

# 处理数据集的前10个文件
python main.py --dataset ./data/clean --subset 10

# 指定噪声类型和SNR
python main.py --dataset ./data/clean --noise environment --snr 15
```

### 3. 命令行参数

- `--input`: 输入音频文件路径
- `--dataset`: 数据集目录路径
- `--noise`: 噪声类型（white/pink/environment，默认：white）
- `--snr`: 信噪比dB（默认：10）
- `--subset`: 从数据集中处理的文件数量
- `--visualize`: 生成可视化图表
- `--no-save`: 不保存结果到磁盘

## 项目结构

```
wiener/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # 数据加载模块
│   ├── noise_generator.py      # 噪声生成模块
│   ├── wiener_filter.py        # 维纳滤波实现
│   ├── spectral_subtraction.py # 谱减法实现
│   ├── wavelet_denoising.py    # 小波滤噪实现
│   ├── adaptive_filter.py      # 自适应滤波实现
│   ├── evaluation.py           # 性能评估模块
│   └── visualization.py        # 可视化模块
├── data/                       # 数据集目录
│   ├── clean/                 # 干净语音
│   └── noisy/                 # 带噪语音（可选）
├── results/                    # 结果输出目录
├── main.py                    # 主仿真程序
├── config.py                  # 配置文件
└── requirements.txt           # 依赖包
```

## 输出结果

处理完成后，系统会在 `results/` 目录下生成以下内容：

### 单文件处理
```
results/<filename>/
├── clean.wav                    # 原始干净语音
├── noisy.wav                    # 添加噪声后的语音
├── Wiener.wav                   # 维纳滤波结果
├── Spectral_Subtraction.wav     # 谱减法结果
├── Wavelet.wav                  # 小波滤噪结果
├── Adaptive.wav                 # 自适应滤波结果
├── report.txt                   # 性能评估报告
├── waveforms.png                # 波形对比图
├── spectrograms.png             # 频谱图对比
├── spectrum.png                 # 频谱对比
├── denoising_comparison.png     # 降噪对比图
├── performance_comparison.png   # 性能对比图
└── snr_comparison.png           # SNR对比图
```

### 数据集处理
```
results/
└── dataset_summary.txt          # 数据集汇总报告
```

## 性能评估指标

系统计算以下性能指标：

- **SNR**: 信噪比
- **SNR_improvement**: SNR改善量
- **MSE**: 均方误差
- **RMSE**: 均方根误差
- **LSD**: 对数谱距离
- **Correlation**: 相关系数
- **SDR**: 信号失真比
- **PSNR**: 峰值信噪比
- **Segmental_SNR**: 分段信噪比

## 配置说明

所有配置参数都在 `config.py` 中定义，包括：

- 音频采样率
- 滤波器参数（帧长、跳长、FFT点数等）
- 降噪算法参数
- 可视化设置

可以根据需要修改这些参数。

## 示例

### Python API 使用

```python
from main import SpeechDenoisingSystem

# 创建系统实例
system = SpeechDenoisingSystem()

# 处理单个文件
results = system.process_single_file(
    'audio.wav',
    noise_type='white',
    snr_db=10
)

# 生成可视化
system.visualize_results(results)

# 处理数据集
dataset_results = system.process_dataset(
    './data/clean',
    noise_type='pink',
    snr_db=5,
    subset=10
)
```

## 技术细节

### 维纳滤波
- 基于短时傅里叶变换（STFT）
- 噪声功率谱估计
- 维纳增益计算
- 支持自适应维纳滤波

### 谱减法
- 基础谱减法
- 带谱下限的谱减法
- 幅度谱减法
- 功率谱减法
- 自适应谱减法

### 小波滤噪
- 通用阈值
- SURE阈值
- 贝叶斯阈值
- 软/硬阈值
- 自适应小波滤噪
- 多级小波滤噪

### 自适应滤波
- LMS算法
- NLMS算法
- RLS算法
- Sign-LMS算法
- Leaky-LMS算法

## 注意事项

1. 确保音频文件采样率为16kHz（可在config.py中修改）
2. 处理大文件时可能需要较长时间
3. 可视化功能需要matplotlib支持
4. 建议使用Python 3.7或更高版本

## 许可证

本项目仅供学习和研究使用。
