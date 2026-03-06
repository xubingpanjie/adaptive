#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音信号降噪处理系统主脚本

该脚本实现了一个完整的语音信号降噪处理系统，支持处理单个音频文件和数据集，
提供了四种降噪算法的实现和比较：维纳滤波、谱减法、小波降噪和自适应滤波。
"""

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
    """
    语音信号降噪处理系统类
    
    该类封装了完整的语音信号降噪处理流程，包括：
    - 音频加载和预处理
    - 噪声添加
    - 多种降噪算法应用
    - 性能评估
    - 结果可视化和保存
    """
    
    def __init__(self):
        """
        初始化语音降噪系统
        
        创建所有必要的组件实例并设置结果目录
        """
        # 初始化数据加载器，用于加载音频文件
        self.data_loader = DataLoader()
        # 初始化噪声生成器，用于向纯净信号添加噪声
        self.noise_generator = NoiseGenerator()
        # 初始化维纳滤波器
        self.wiener_filter = WienerFilter()
        # 初始化谱减法降噪器
        self.spectral_subtraction = SpectralSubtraction()
        # 初始化小波降噪器
        self.wavelet_denoising = WaveletDenoising()
        # 初始化自适应滤波器
        self.adaptive_filter = AdaptiveFilter()
        # 初始化评估器，用于评估降噪效果
        self.evaluation = Evaluation()
        # 初始化可视化工具，用于生成结果图表
        self.visualization = Visualization()
        
        # 设置结果保存目录
        self.results_dir = config.RESULTS_DIR
        # 创建结果目录（如果不存在）
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def process_single_file(self, input_path: str, 
                            noise_type: str = 'white',
                            snr_db: float = config.DEFAULT_SNR,
                            save_results: bool = True) -> Dict:
        """
        处理单个音频文件
        
        Args:
            input_path: 输入音频文件路径
            noise_type: 要添加的噪声类型 ('white', 'pink', 'environment')
            snr_db: 信噪比（分贝）
            save_results: 是否将结果保存到磁盘
            
        Returns:
            包含所有处理结果的字典
        """
        # 打印处理文件信息
        print(f"\nProcessing file: {input_path}")
        
        # 加载音频文件，获取纯净信号和采样率
        clean_signal, sr = self.data_loader.load_audio(input_path)
        # 打印加载的音频信息
        print(f"Loaded audio: {len(clean_signal)} samples, {sr} Hz")
        
        # 向纯净信号添加噪声，生成带噪信号和噪声信号
        noisy_signal, noise_signal = self.noise_generator.add_noise(
            clean_signal, noise_type=noise_type, snr_db=snr_db
        )
        # 打印添加的噪声信息
        print(f"Added {noise_type} noise at {snr_db} dB SNR")
        
        # 初始化降噪结果字典
        denoised_results = {}
        
        # 应用维纳滤波器
        print("\nApplying Wiener Filter...")
        # 使用自适应维纳滤波器，调整beta参数以获得更好的去噪效果
        denoised_results['Wiener'] = self.wiener_filter.adaptive_wiener_filter(noisy_signal, beta=0.1)
        
        # 应用谱减法
        print("Applying Spectral Subtraction...")
        denoised_results['Spectral Subtraction'] = self.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
        
        # 应用小波降噪
        print("Applying Wavelet Denoising...")
        denoised_results['Wavelet'] = self.wavelet_denoising.wavelet_denoise(noisy_signal)
        
        # 应用自适应滤波器
        print("Applying Adaptive Filter...")
        denoised_results['Adaptive'] = self.adaptive_filter.adaptive_noise_cancellation(
            noisy_signal, noise_signal
        )
        
        # 比较不同降噪算法的性能
        comparison_results = self.evaluation.compare_algorithms(
            clean_signal, noisy_signal, denoised_results
        )
        
        # 生成评估报告
        report = self.evaluation.generate_report(comparison_results)
        # 打印评估报告
        print("\n" + report)
        
        # 如果需要保存结果
        if save_results:
            self.save_results(input_path, clean_signal, noisy_signal, 
                            denoised_results, comparison_results)
        
        # 返回处理结果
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
        """
        处理数据集
        
        Args:
            dataset_path: 数据集目录路径
            noise_type: 要添加的噪声类型
            snr_db: 信噪比（分贝）
            subset: 要处理的文件数量（可选）
            
        Returns:
            包含处理结果的字典
        """
        # 打印处理数据集信息
        print(f"\nProcessing dataset: {dataset_path}")
        
        # 加载数据集
        audio_files = self.data_loader.load_dataset(dataset_path, subset)
        # 打印找到的音频文件数量
        print(f"Found {len(audio_files)} audio files")
        
        # 初始化所有结果字典
        all_results = {}
        
        # 遍历处理每个音频文件
        for idx, (filename, clean_signal) in enumerate(audio_files, 1):
            # 打印当前处理进度
            print(f"\n[{idx}/{len(audio_files)}] Processing: {filename}")
            
            # 向纯净信号添加噪声
            noisy_signal, noise_signal = self.noise_generator.add_noise(
                clean_signal, noise_type=noise_type, snr_db=snr_db
            )
            
            # 初始化降噪结果字典
            denoised_results = {}
            # 应用维纳滤波器
            denoised_results['Wiener'] = self.wiener_filter.apply_wiener_filter(noisy_signal)
            # 应用谱减法
            denoised_results['Spectral Subtraction'] = self.spectral_subtraction.spectral_subtraction_with_floor(noisy_signal)
            # 应用小波降噪
            denoised_results['Wavelet'] = self.wavelet_denoising.wavelet_denoise(noisy_signal)
            # 应用自适应滤波器
            denoised_results['Adaptive'] = self.adaptive_filter.adaptive_noise_cancellation(
                noisy_signal, noise_signal
            )
            
            # 比较不同降噪算法的性能
            comparison_results = self.evaluation.compare_algorithms(
                clean_signal, noisy_signal, denoised_results
            )
            
            # 保存