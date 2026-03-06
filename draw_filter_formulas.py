import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec

# 设置中文字体和全局样式，确保WPS兼容性
plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (15, 12)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 600  # 提高分辨率，确保WPS中清晰显示
plt.rcParams['mathtext.fontset'] = 'stix'  # 使用STIX字体集，确保数学公式清晰
plt.rcParams['mathtext.rm'] = 'Times New Roman'  # 数学公式中的罗马字体
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'  # 数学公式中的斜体
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'  # 数学公式中的粗体

# 创建画布
fig = plt.figure()
fig.suptitle('四种音频降噪算法的数学公式', fontsize=18, fontweight='bold', y=0.98)

# 创建网格布局
grid = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)

# 1. 维纳滤波公式
a1 = fig.add_subplot(grid[0, 0])
a1.axis('off')
a1.set_title('1. 维纳滤波 (Wiener Filter)', fontsize=14, fontweight='bold', pad=20)

# 维纳滤波公式说明
a1.text(0.05, 0.85, '维纳滤波是一种基于统计最优估计的线性滤波方法，其核心是最小化输出误差的均方值。', 
        ha='left', va='top', fontsize=11, wrap=True)

a1.text(0.05, 0.70, '假设噪声与信号不相关，维纳滤波器的频率响应为：', 
        ha='left', va='top', fontsize=11)

# 维纳增益公式
a1.text(0.25, 0.55, r'$G(\omega) = \frac{S(\omega)}{S(\omega) + N(\omega)}$', 
        ha='center', va='center', fontsize=16, fontweight='bold', 
        bbox=dict(facecolor='lightblue', alpha=0.2, edgecolor='blue', boxstyle='round,pad=0.5'))

# 变量说明
a1.text(0.05, 0.40, '其中：', ha='left', va='top', fontsize=11)
a1.text(0.10, 0.32, r'$G(\omega)$: 维纳滤波增益', ha='left', va='top', fontsize=10)
a1.text(0.10, 0.24, r'$S(\omega)$: 信号功率谱', ha='left', va='top', fontsize=10)
a1.text(0.10, 0.16, r'$N(\omega)$: 噪声功率谱', ha='left', va='top', fontsize=10)

a1.text(0.05, 0.08, '实现步骤：STFT → 计算后验SNR → 应用维纳增益 → ISTFT', 
        ha='left', va='bottom', fontsize=10, style='italic')

# 2. 谱减法公式
a2 = fig.add_subplot(grid[0, 1])
a2.axis('off')
a2.set_title('2. 谱减法 (Spectral Subtraction)', fontsize=14, fontweight='bold', pad=20)

# 谱减法公式说明
a2.text(0.05, 0.85, '谱减法是一种基于噪声统计特性的频域降噪方法，通过从带噪信号频谱中减去估计的噪声频谱来实现降噪。', 
        ha='left', va='top', fontsize=11, wrap=True)

a2.text(0.05, 0.70, '基本谱减法公式：', ha='left', va='top', fontsize=11)

# 基本谱减法公式
a2.text(0.25, 0.55, r'$|X_{\text{denoised}}(\omega)| = \max\left(|X_{\text{noisy}}(\omega)| - \alpha|N(\omega)|,\ 0\right)$', 
        ha='center', va='center', fontsize=14, fontweight='bold', 
        bbox=dict(facecolor='lightgreen', alpha=0.2, edgecolor='green', boxstyle='round,pad=0.5'))

# 变量说明
a2.text(0.05, 0.40, '其中：', ha='left', va='top', fontsize=11)
a2.text(0.10, 0.32, r'$|X_{\text{noisy}}(\omega)|$: 带噪信号频谱幅度', ha='left', va='top', fontsize=10)
a2.text(0.10, 0.24, r'$|N(\omega)|$: 估计的噪声频谱幅度', ha='left', va='top', fontsize=10)
a2.text(0.10, 0.16, r'$\alpha$: 过减法因子 (通常大于1)', ha='left', va='top', fontsize=10)

a2.text(0.05, 0.08, '实现步骤：STFT → 噪声估计 → 谱减 → 频谱地板处理 → ISTFT', 
        ha='left', va='bottom', fontsize=10, style='italic')

# 3. 小波降噪公式
a3 = fig.add_subplot(grid[1, 0])
a3.axis('off')
a3.set_title('3. 小波降噪 (Wavelet Denoising)', fontsize=14, fontweight='bold', pad=20)

# 小波降噪公式说明
a3.text(0.05, 0.85, '小波降噪是一种基于多分辨率分析的时域降噪方法，通过小波分解将信号分解到不同尺度，然后对细节系数进行阈值处理。', 
        ha='left', va='top', fontsize=11, wrap=True)

a3.text(0.05, 0.70, '核心步骤：', ha='left', va='top', fontsize=11)

# 小波分解公式
a3.text(0.10, 0.60, r'1. 小波分解：$x(t) = \sum_{j=0}^{J-1} \sum_{k} d_{j,k} \psi_{j,k}(t) + \sum_{k} a_{J,k} \phi_{J,k}(t)$', 
        ha='left', va='top', fontsize=12)

# 阈值处理公式
a3.text(0.10, 0.45, r'2. 阈值处理：', ha='left', va='top', fontsize=12)

a3.text(0.15, 0.35, r'$\text{软阈值：} d_{j,k}^{\text{thr}} = \text{sign}(d_{j,k}) \max(|d_{j,k}| - T, 0)$', 
        ha='left', va='top', fontsize=11)

a3.text(0.15, 0.27, r'$\text{硬阈值：} d_{j,k}^{\text{thr}} = d_{j,k} \cdot I(|d_{j,k}| > T)$', 
        ha='left', va='top', fontsize=11)

# 通用阈值公式
a3.text(0.10, 0.18, r'3. 通用阈值：$T = \sigma \sqrt{2 \ln N}$', 
        ha='left', va='top', fontsize=12, fontweight='bold')

# 变量说明
a3.text(0.50, 0.10, '其中：$d_{j,k}$为细节系数，$a_{J,k}$为近似系数，$\sigma$为噪声标准差，$N$为样本数', 
        ha='left', va='top', fontsize=9)

a3.text(0.05, 0.02, '实现步骤：小波分解 → 阈值处理 → 小波重构', 
        ha='left', va='bottom', fontsize=10, style='italic')

# 4. 自适应滤波公式
a4 = fig.add_subplot(grid[1, 1])
a4.axis('off')
a4.set_title('4. 自适应滤波 (Adaptive Filter)', fontsize=14, fontweight='bold', pad=20)

# 自适应滤波公式说明
a4.text(0.05, 0.85, '自适应滤波是一种能够根据输入信号自动调整滤波器系数的滤波方法，广泛应用于噪声消除、系统辨识等领域。', 
        ha='left', va='top', fontsize=11, wrap=True)

a4.text(0.05, 0.70, '归一化最小均方算法 (NLMS) 公式：', 
        ha='left', va='top', fontsize=11)

# NLMS 公式
a4.text(0.35, 0.50, r'$\mathbf{w}(n+1) = \mathbf{w}(n) + \frac{\mu \cdot e(n) \cdot \mathbf{x}(n)}{\|\mathbf{x}(n)\|^2 + \epsilon}$', 
        ha='center', va='center', fontsize=14, fontweight='bold', 
        bbox=dict(facecolor='lightcoral', alpha=0.2, edgecolor='red', boxstyle='round,pad=0.5'))

# 误差公式
a4.text(0.05, 0.38, r'误差信号：$e(n) = d(n) - \mathbf{w}(n)^T \mathbf{x}(n)$', 
        ha='left', va='top', fontsize=12)

# 变量说明
a4.text(0.05, 0.28, '其中：', ha='left', va='top', fontsize=11)
a4.text(0.10, 0.22, r'$\mathbf{w}(n)$: 滤波器系数向量', ha='left', va='top', fontsize=10)
a4.text(0.10, 0.16, r'$\mu$: 自适应步长', ha='left', va='top', fontsize=10)
a4.text(0.10, 0.10, r'$d(n)$: 期望信号，$\mathbf{x}(n)$: 参考信号', ha='left', va='top', fontsize=10)

a4.text(0.05, 0.02, '实现步骤：输入信号 → 计算误差 → 更新滤波器系数 → 输出信号', 
        ha='left', va='bottom', fontsize=10, style='italic')

# 调整布局，确保WPS中显示良好
plt.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.95, hspace=0.35, wspace=0.25)

# 保存图像为多种格式，确保WPS兼容性
png_path = 'filter_algorithms_formulas_wps.png'
pdf_path = 'filter_algorithms_formulas_wps.pdf'

# 保存为高分辨率PNG，适合WPS导入
plt.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none', format='png', 
            metadata={'Title': '四种音频降噪算法的数学公式', 'Author': 'Trae AI'})

# 保存为PDF格式，支持无损缩放
plt.savefig(pdf_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none', format='pdf')

print(f"公式图像已保存为PNG格式: {png_path}")
print(f"公式图像已保存为PDF格式: {pdf_path}")
print("\nWPS导入提示:")
print("1. PNG格式：直接使用\"插入图片\"功能，保持原始分辨率")
print("2. PDF格式：可使用\"插入对象\"或\"导入PDF\"功能，支持无损缩放")
print("3. 建议使用PDF格式以获得最佳的公式显示效果")

# 显示图像
plt.show()