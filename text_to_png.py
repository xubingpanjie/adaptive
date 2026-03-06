#!/usr/bin/env python3
"""
将文本文件内容转换为PNG图片
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path


def text_to_png(text_file_path, output_png_path, font_size=12, dpi=300):
    """
    将文本文件内容转换为PNG图片
    
    Args:
        text_file_path: 输入文本文件路径
        output_png_path: 输出PNG文件路径
        font_size: 字体大小
        dpi: 输出图片的DPI
    """
    # 读取文本文件内容
    with open(text_file_path, 'r', encoding='utf-8') as f:
        text_content = f.read()
    
    # 创建一个图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 设置背景为白色
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # 移除坐标轴
    ax.axis('off')
    
    # 添加文本内容
    # 尝试使用系统中的中文字体
    try:
        # 查找中文字体
        font = None
        for font_path in fm.findSystemFonts():
            if any(ch in font_path for ch in ['simhei', 'simsun', 'microsoftyahei', 'yahei', 'heiti']):
                font = fm.FontProperties(fname=font_path, size=font_size)
                break
        
        if font is None:
            # 如果没有找到中文字体，使用默认字体
            font = fm.FontProperties(size=font_size)
        
        # 添加文本
        ax.text(0.5, 0.5, text_content, 
                ha='center', va='center', 
                fontproperties=font, 
                color='black',
                linespacing=1.5)
        
    except Exception as e:
        print(f"字体设置失败: {e}")
        # 直接使用默认设置
        ax.text(0.5, 0.5, text_content, 
                ha='center', va='center', 
                fontsize=font_size, 
                color='black',
                linespacing=1.5)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存为PNG图片
    plt.savefig(output_png_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"文本已成功转换为PNG图片: {output_png_path}")


if __name__ == "__main__":
    # 输入文件路径
    text_file = Path("test_results/comparison_results.txt")
    # 输出PNG文件路径
    output_png = Path("test_results/comparison_results.png")
    
    # 检查输入文件是否存在
    if not text_file.exists():
        print(f"错误: 输入文件 {text_file} 不存在")
        exit(1)
    
    # 执行转换
    text_to_png(text_file, output_png, font_size=14, dpi=300)
