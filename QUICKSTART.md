# 快速开始指南

## 安装步骤

### 1. 安装Python依赖

```bash
pip install -r requirements.txt
```

### 2. 运行示例程序

系统包含一个完整的示例程序，可以快速演示所有功能：

```bash
python example.py
```

这个示例会：
- 生成测试音频信号
- 使用四种降噪算法处理
- 生成可视化结果
- 演示不同噪声类型和SNR水平的效果

## 基本使用

### 处理单个音频文件

```bash
# 最简单的用法
python main.py --input your_audio.wav

# 指定噪声类型和SNR
python main.py --input your_audio.wav --noise pink --snr 5

# 生成可视化图表
python main.py --input your_audio.wav --visualize
```

### 处理数据集

```bash
# 处理整个数据集
python main.py --dataset ./data/clean

# 处理前10个文件
python main.py --dataset ./data/clean --subset 10
```

## 输出说明

处理完成后，结果保存在 `results/` 目录下：

### 音频文件
- `clean.wav`: 原始干净语音
- `noisy.wav`: 添加噪声后的语音
- `Wiener.wav`: 维纳滤波结果
- `Spectral_Subtraction.wav`: 谱减法结果
- `Wavelet.wav`: 小波滤噪结果
- `Adaptive.wav`: 自适应滤波结果

### 报告文件
- `report.txt`: 详细的性能评估报告

### 可视化图表
- `waveforms.png`: 波形对比图
- `spectrograms.png`: 频谱图对比
- `spectrum.png`: 频谱对比
- `denoising_comparison.png`: 降噪对比图
- `performance_comparison.png`: 性能对比图
- `snr_comparison.png`: SNR对比图

## Python API 使用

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

# 查看结果
print(results['comparison_results'])

# 生成可视化
system.visualize_results(results)
```

## 常见问题

### Q: 如何修改采样率？
A: 编辑 `config.py` 文件，修改 `SAMPLE_RATE` 参数。

### Q: 如何调整滤波器参数？
A: 在 `config.py` 中修改各个算法的配置参数，如 `WIENER_FILTER_CONFIG` 等。

### Q: 支持哪些音频格式？
A: 支持WAV、FLAC、MP3、OGG、M4A等常见格式。

### Q: 如何处理自己的数据集？
A: 将音频文件放入 `data/` 目录，然后使用 `--dataset` 参数指定路径。

### Q: 可视化图表不显示怎么办？
A: 确保安装了matplotlib，并且使用 `--visualize` 参数。

## 下一步

- 查看 [README.md](README.md) 了解更多详细信息
- 修改 `config.py` 自定义参数
- 运行 `example.py` 查看完整示例
- 使用自己的音频文件进行测试

## 技术支持

如遇问题，请检查：
1. Python版本（建议3.7+）
2. 所有依赖包是否正确安装
3. 音频文件路径是否正确
4. 查看错误信息并参考文档
