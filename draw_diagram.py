#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音降噪系统原理框图绘制脚本
简化版：支持图形化和纯文本两种输出方式
"""

import os
import sys


def print_system_diagram_text():
    """
    打印语音降噪系统的纯文本框图
    """
    print("=" * 80)
    print("语音降噪系统原理框图".center(80))
    print("=" * 80)
    print()
    
    diagram = """
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                 语音降噪系统                                     │
└───────────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   输入层                                          │
├───────────────────────────┬───────────────────────────┬───────────────────────────┤
│     原始音频文件         │       参数设置             │        算法选择           │
│                          │   - 采样率/噪声类型       │                           │
│                          │   - SNR值                 │                           │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   预处理层                                       │
├───────────────────────────┬───────────────────────────┬───────────────────────────┤
│    音频加载与重采样      │      音频预处理           │       噪声生成与添加      │
│       (16000Hz)          │   - DC偏移移除            │                           │
│                          │   - 归一化                │                           │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   处理层                                         │
├───────────────────────────┬───────────────────────────┬───────────────────────────┤
│       维纳滤波           │        谱减法              │        小波降噪           │
├───────────────────────────┼───────────────────────────┼───────────────────────────┤
│       自适应滤波         │                           │                           │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   评估层                                         │
├───────────────────────────┬───────────────────────────┬───────────────────────────┤
│        SNR计算           │      MSE/LSD计算          │       其他指标计算        │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   输出层                                         │
├───────────────────────────┬───────────────────────────┬───────────────────────────┤
│       结果保存           │       报告生成             │        可视化展示         │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
"""
    
    print(diagram)
    print("=" * 80)
    print("系统模块说明".center(80))
    print("=" * 80)
    print("1. 输入层：原始音频输入与处理参数配置")
    print("2. 预处理层：音频标准化与噪声添加")
    print("3. 处理层：核心降噪算法实现")
    print("4. 评估层：降噪性能指标计算")
    print("5. 输出层：结果保存与可视化")
    print("=" * 80)


def print_wiener_algorithm_text():
    """
    打印维纳滤波算法的纯文本流程图
    """
    print("\n" + "=" * 80)
    print("维纳滤波算法流程图".center(80))
    print("=" * 80)
    
    diagram = """
┌───────────────────────────────────────────────────────────────────────────────────┐
│                             输入带噪音频                                          │
└───────────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                   STFT变换                                       │
└───────────────────────────────────────────────────────────────────────────────────┘
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          │                                                   │
          ▼                                                   ▼
┌─────────────────────────┐                           ┌─────────────────────────┐
│         噪声估计        │                           │        SNR估计          │
└─────────────────────────┘                           └─────────────────────────┘
          │                                                   │
          └─────────────────────────┬─────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                              应用Wiener增益                                      │
└───────────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                ISTFT逆变换                                      │
└───────────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                             输出降噪音频                                          │
└───────────────────────────────────────────────────────────────────────────────────┘
"""
    
    print(diagram)
    print("=" * 80)
    print("算法步骤说明".center(80))
    print("=" * 80)
    print("1. STFT变换：将时域信号转换为频域表示")
    print("2. 噪声估计：基于能量的噪声谱估计")
    print("3. SNR估计：计算前后验信噪比")
    print("4. 应用增益：根据SNR计算并应用Wiener增益")
    print("5. ISTFT逆变换：将频域信号转换回时域")
    print("=" * 80)


def create_graphviz_diagram(output_type='system'):
    """
    使用Graphviz创建图形化框图
    
    Args:
        output_type: 'system' 或 'wiener'，指定要创建的框图类型
    """
    try:
        from graphviz import Digraph
    except ImportError:
        print("错误：未安装graphviz库")
        print("请先安装：pip install graphviz")
        print("同时需要安装Graphviz软件：https://graphviz.org/download/")
        return False
    
    # 创建有向图
    if output_type == 'system':
        dot = Digraph(
            '语音降噪系统',
            format='png',
            graph_attr={'rankdir': 'TB', 'size': '8,12', 'fontname': 'SimHei'},
            node_attr={'shape': 'box', 'fontname': 'SimHei', 'style': 'filled', 'fillcolor': '#f0f8ff'},
            edge_attr={'fontname': 'SimHei'}
        )
        
        # 输入层
        dot.node('input', '输入层', shape='rect', style='filled', fillcolor='#e6f3ff')
        dot.node('audio', '原始音频', shape='parallelogram')
        dot.node('params', '参数设置')
        dot.node('select', '算法选择')
        
        # 预处理层
        dot.node('preprocess', '预处理层', shape='rect', style='filled', fillcolor='#e6fff3')
        dot.node('load', '音频加载与重采样')
        dot.node('clean', '音频预处理')
        dot.node('noise', '噪声添加')
        
        # 处理层
        dot.node('process', '处理层', shape='rect', style='filled', fillcolor='#ffe6f3')
        dot.node('wiener', '维纳滤波')
        dot.node('spectral', '谱减法')
        dot.node('wavelet', '小波降噪')
        dot.node('adaptive', '自适应滤波')
        
        # 评估层
        dot.node('evaluate', '评估层', shape='rect', style='filled', fillcolor='#fff3e6')
        dot.node('metrics', '性能指标计算')
        
        # 输出层
        dot.node('output', '输出层', shape='rect', style='filled', fillcolor='#ffe6ff')
        dot.node('save', '结果保存', shape='parallelogram')
        dot.node('visualize', '可视化展示')
        
        # 连接节点
        # 输入层
        dot.edge('input', 'load')
        dot.edge('audio', 'input')
        dot.edge('params', 'input')
        dot.edge('select', 'input')
        
        # 预处理层
        dot.edge('load', 'clean')
        dot.edge('clean', 'noise')
        dot.edge('preprocess', 'noise')
        
        # 处理层
        dot.edge('noise', 'process')
        dot.edge('process', 'wiener')
        dot.edge('process', 'spectral')
        dot.edge('process', 'wavelet')
        dot.edge('process', 'adaptive')
        
        # 评估层
        dot.edge('wiener', 'evaluate')
        dot.edge('spectral', 'evaluate')
        dot.edge('wavelet', 'evaluate')
        dot.edge('adaptive', 'evaluate')
        dot.edge('evaluate', 'metrics')
        
        # 输出层
        dot.edge('metrics', 'output')
        dot.edge('wiener', 'save')
        dot.edge('spectral', 'save')
        dot.edge('wavelet', 'save')
        dot.edge('adaptive', 'save')
        dot.edge('output', 'visualize')
        
        output_file = '语音降噪系统框图'
    
    elif output_type == 'wiener':
        dot = Digraph(
            '维纳滤波算法',
            format='png',
            graph_attr={'rankdir': 'TB', 'size': '6,10', 'fontname': 'SimHei'},
            node_attr={'shape': 'box', 'fontname': 'SimHei', 'style': 'filled', 'fillcolor': '#f0f8ff'},
            edge_attr={'fontname': 'SimHei'}
        )
        
        # 算法步骤
        dot.node('input', '输入带噪音频', shape='parallelogram')
        dot.node('stft', 'STFT变换')
        dot.node('noise_est', '噪声估计')
        dot.node('snr_est', 'SNR估计')
        dot.node('gain', '应用Wiener增益')
        dot.node('istft', 'ISTFT逆变换')
        dot.node('output', '输出降噪音频', shape='parallelogram')
        
        # 连接节点
        dot.edge('input', 'stft')
        dot.edge('stft', 'noise_est')
        dot.edge('stft', 'snr_est')
        dot.edge('noise_est', 'gain')
        dot.edge('snr_est', 'gain')
        dot.edge('gain', 'istft')
        dot.edge('istft', 'output')
        
        output_file = '维纳滤波算法流程图'
    
    else:
        print("错误：无效的输出类型")
        return False
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'diagrams')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)
    
    try:
        dot.render(output_path, view=False)
        print(f"图形化框图已保存至: {output_path}.png")
        return True
    except Exception as e:
        print(f"生成图形化框图失败: {str(e)}")
        print("请确保已安装Graphviz软件并添加到系统PATH")
        return False


def main():
    """
    主函数，根据命令行参数选择输出方式
    """
    print("语音降噪系统框图生成工具")
    print("=" * 40)
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        output_type = sys.argv[1].lower()
    else:
        # 默认显示文本框图
        print("\n1. 显示文本框图")
        print("2. 生成图形化框图（需要Graphviz）")
        choice = input("请选择(1/2): ").strip()
        
        if choice == '2':
            print("\n1. 系统整体框图")
            print("2. 维纳滤波算法流程图")
            algo_choice = input("请选择(1/2): ").strip()
            
            if algo_choice == '1':
                output_type = 'graphviz_system'
            elif algo_choice == '2':
                output_type = 'graphviz_wiener'
            else:
                output_type = 'text'
        else:
            output_type = 'text'
    
    # 执行相应的输出功能
    if output_type == 'text':
        print_system_diagram_text()
        print_wiener_algorithm_text()
    elif output_type == 'graphviz_system':
        create_graphviz_diagram('system')
    elif output_type == 'graphviz_wiener':
        create_graphviz_diagram('wiener')
    else:
        print("无效的输出类型")


if __name__ == "__main__":
    main()