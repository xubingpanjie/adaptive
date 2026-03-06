#!/usr/bin/env python3
"""
滤波算法降噪效果对比脚本
比较四种滤波算法（维纳滤波、谱减法、小波降噪、自适应滤波）的降噪效果
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path

# 导入系统模块
from main import SpeechDenoisingSystem
from src.evaluation import Evaluation


def generate_synthetic_signal():
    """
    生成用于测试的合成信号（20Hz正弦波 + 白噪声）
    """
    fs = 16000  # 采样率
    duration = 5.0  # 5秒
    t = np.linspace(0, duration, int(fs * duration))
    
    # 创建20Hz正弦波
    clean_signal = np.sin(2 * np.pi * 20 * t)
    
    # 添加白噪声（SNR=10dB）
    signal_power = np.mean(clean_signal ** 2)
    noise_power = signal_power / (10 ** (10 / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(t))
    
    noisy_signal = clean_signal + noise
    
    return clean_signal, noisy_signal, fs


def run_filter_comparison():
    """
    运行所有滤波算法并比较结果
    """
    print("=== 滤波算法降噪效果对比测试 ===")
    
    # 生成测试信号
    print("生成测试信号...")
    clean_signal, noisy_signal, fs = generate_synthetic_signal()
    
    # 保存测试信号（可选）
    test_dir = Path("test_results")
    test_dir.mkdir(exist_ok=True)
    
    # 初始化系统
    system = SpeechDenoisingSystem()
    evaluator = Evaluation()
    
    # 定义要测试的算法
    algorithms = [
        "wiener",
        "spectral", 
        "wavelet",
        "adaptive"
    ]
    
    # 运行所有算法
    results = {}
    for algo in algorithms:
        print(f"运行{algo}算法...")
        
        try:
            # 应用降噪算法
            if algo == "wiener":
                denoised = system.wiener_filter.apply_wiener_filter(noisy_signal)
            elif algo == "spectral":
                denoised = system.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
            elif algo == "wavelet":
                denoised = system.wavelet_denoising.wavelet_denoise(noisy_signal)
            elif algo == "adaptive":
                # 对于自适应滤波，使用噪声作为参考
                noise_reference = noisy_signal - clean_signal
                denoised = system.adaptive_filter.adaptive_noise_cancellation(
                    noisy_signal, noise_reference
                )
            
            # 评估性能
            metrics = evaluator.evaluate_denoising(clean_signal, noisy_signal, denoised)
            results[algo] = {
                "signal": denoised,
                "metrics": metrics
            }
            
            print(f"  {algo}完成: SNR改善 = {metrics['SNR_improvement']:.2f} dB")
            
        except Exception as e:
            print(f"  {algo}失败: {e}")
    
    # 显示结果表格
    output = []
    output.append("\n" + "="*60)
    output.append("降噪算法性能对比")
    output.append("="*60)
    output.append(f"{'算法':<15} {'SNR改善(dB)':<15} {'MSE':<15} {'LSD':<15} {'相关系数':<15}")
    output.append("-"*60)
    
    # 按SNR改善排序
    sorted_results = sorted(results.items(), 
                           key=lambda x: x[1]['metrics']['SNR_improvement'], 
                           reverse=True)
    
    for algo, result in sorted_results:
        metrics = result['metrics']
        output.append(f"{algo:<15} {metrics['SNR_improvement']:<15.2f} {metrics['MSE']:<15.6f} "
              f"{metrics['LSD']:<15.4f} {metrics['Correlation']:<15.4f}")
    
    output.append("="*60)
    
    # 找出最佳算法
    best_algo = sorted_results[0][0]
    output.append(f"\n最佳降噪算法: {best_algo}")
    output.append(f"SNR改善: {results[best_algo]['metrics']['SNR_improvement']:.2f} dB")
    
    # 打印到控制台
    for line in output:
        print(line)
    
    # 保存到文件
    with open(test_dir / "comparison_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    
    print(f"\n对比结果已保存到 {test_dir / 'comparison_results.txt'}")
    
    # 生成可视化对比
    generate_visualization(clean_signal, noisy_signal, results, fs)
    
    return results


def generate_visualization(clean_signal, noisy_signal, results, fs):
    """
    生成降噪效果可视化对比
    """
    print("\n生成可视化对比...")
    
    # 计算频谱
    def compute_spectrum(signal, fs):
        n_fft = 2048
        hop_length = 512
        return librosa.stft(signal, n_fft=n_fft, hop_length=hop_length), hop_length
    
    # 创建图表
    fig = plt.figure(figsize=(15, 20))
    
    # 1. 波形对比
    plt.subplot(3, 2, 1)
    time = np.arange(len(clean_signal)) / fs
    plt.plot(time, clean_signal, label='原始信号', color='blue', linewidth=1)
    plt.plot(time, noisy_signal, label='带噪信号', color='red', linewidth=1)
    plt.title('原始信号与带噪信号波形对比')
    plt.xlabel('时间 (s)')
    plt.ylabel('振幅')
    plt.legend()
    plt.grid(True)
    
    # 2. 降噪后波形对比（仅显示前1秒）
    plt.subplot(3, 2, 2)
    time_short = time[:int(fs*1)]
    plt.plot(time_short, clean_signal[:int(fs*1)], label='原始信号', color='blue', linewidth=1)
    
    colors = ['green', 'orange', 'purple', 'brown']
    algos = list(results.keys())
    
    for i, algo in enumerate(algos):
        denoised = results[algo]['signal']
        plt.plot(time_short, denoised[:int(fs*1)], label=f'{algo}降噪', color=colors[i], linewidth=1)
    
    plt.title('降噪后波形对比（前1秒）')
    plt.xlabel('时间 (s)')
    plt.ylabel('振幅')
    plt.legend()
    plt.grid(True)
    
    # 3. 原始信号与带噪信号频谱
    plt.subplot(3, 2, 3)
    D_clean, hop_length = compute_spectrum(clean_signal, fs)
    D_noisy, _ = compute_spectrum(noisy_signal, fs)
    
    librosa.display.specshow(librosa.amplitude_to_db(np.abs(D_clean), ref=np.max),
                           y_axis='log', x_axis='time', hop_length=hop_length)
    plt.title('原始信号频谱')
    plt.colorbar(format='%+2.0f dB')
    
    plt.subplot(3, 2, 4)
    librosa.display.specshow(librosa.amplitude_to_db(np.abs(D_noisy), ref=np.max),
                           y_axis='log', x_axis='time', hop_length=hop_length)
    plt.title('带噪信号频谱')
    plt.colorbar(format='%+2.0f dB')
    
    # 4. 最佳算法降噪后频谱
    best_algo = max(results.keys(), key=lambda x: results[x]['metrics']['SNR_improvement'])
    plt.subplot(3, 2, 5)
    D_best, _ = compute_spectrum(results[best_algo]['signal'], fs)
    librosa.display.specshow(librosa.amplitude_to_db(np.abs(D_best), ref=np.max),
                           y_axis='log', x_axis='time', hop_length=hop_length)
    plt.title(f'{best_algo}降噪后频谱')
    plt.colorbar(format='%+2.0f dB')
    
    # 5. SNR改善对比柱状图
    plt.subplot(3, 2, 6)
    algos = list(results.keys())
    snr_improvement = [results[algo]['metrics']['SNR_improvement'] for algo in algos]
    
    bars = plt.bar(algos, snr_improvement, color=colors[:len(algos)])
    plt.title('各算法SNR改善对比')
    plt.xlabel('算法')
    plt.ylabel('SNR改善 (dB)')
    
    # 在柱状图上添加数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('test_results/filter_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("可视化对比已保存到 test_results/filter_comparison.png")


if __name__ == "__main__":
    try:
        run_filter_comparison()
        print("\n对比测试完成！")
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
