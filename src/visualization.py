import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from typing import Dict, List, Optional, Tuple
import config


class Visualization:
    def __init__(self, sample_rate: int = config.SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.config = config.VISUALIZATION_CONFIG
        self.figsize = self.config['figsize']
        self.dpi = self.config['dpi']
        self.save_format = self.config['save_format']
        
        self.colors = {
            'Clean': '#2E86AB',
            'Noisy': '#A23B72',
            'Wiener': '#F18F01',
            'Spectral Subtraction': '#C73E1D',
            'Wavelet': '#3B1F2B',
            'Adaptive': '#06A77D'
        }
        
        self.line_styles = {
            'Clean': '-',
            'Noisy': '--',
            'Wiener': '-',
            'Spectral Subtraction': '-',
            'Wavelet': '-',
            'Adaptive': '-'
        }

    def plot_waveform_enhanced(self, signals: Dict[str, np.ndarray], 
                              title: str = "Enhanced Waveform Comparison",
                              save_path: Optional[str] = None,
                              show_zoom: bool = True) -> None:
        n_signals = len(signals)
        
        # 为每个信号创建独立的子图
        fig = plt.figure(figsize=(self.figsize[0] * 1.5, self.figsize[1] * n_signals * 0.8))
        gs = fig.add_gridspec(n_signals, 1, hspace=0.4)
        axes = [fig.add_subplot(gs[i]) for i in range(n_signals)]
        
        time_axis = np.arange(len(next(iter(signals.values())))) / self.sample_rate
        
        for idx, (label, sig) in enumerate(signals.items()):
            ax = axes[idx]
            color = self.colors.get(label, plt.cm.tab10(np.random.rand()))
            line_style = self.line_styles.get(label, '-')
            
            # 在独立子图中绘制单个信号
            ax.plot(time_axis, sig, 
                   color=color, linestyle=line_style, linewidth=2, alpha=0.9)
            
            # 设置子图标题和标签
            ax.set_title(f'{label}', fontsize=13, fontweight='bold')
            ax.set_ylabel('Amplitude', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xlim([0, max(time_axis)])
        
        # 最后一个子图添加x轴标签
        axes[-1].set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()
        
        # 如果需要，生成一个独立的对比图（所有信号在同一图中）
        if show_zoom:
            fig_comparison = plt.figure(figsize=(self.figsize[0] * 1.5, self.figsize[1] * 1.5))
            ax_comparison = fig_comparison.add_subplot(111)
            
            for label, sig in signals.items():
                color = self.colors.get(label, plt.cm.tab10(np.random.rand()))
                line_style = self.line_styles.get(label, '-')
                ax_comparison.plot(time_axis, sig, label=label, 
                                 color=color, linestyle=line_style, linewidth=1.5, alpha=0.8)
            
            ax_comparison.set_ylabel('Amplitude', fontsize=12, fontweight='bold')
            ax_comparison.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
            ax_comparison.set_title('All Signals Comparison', fontsize=14, fontweight='bold')
            ax_comparison.legend(loc='upper right', framealpha=0.9)
            ax_comparison.grid(True, alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            if save_path:
                comparison_path = save_path.replace('.png', '_comparison.png')
                plt.savefig(comparison_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
            plt.show()

    def plot_spectrograms_enhanced(self, signals: Dict[str, np.ndarray],
                                   title: str = "Enhanced Spectrogram Comparison",
                                   save_path: Optional[str] = None,
                                   freq_range: Tuple[int, int] = (0, 8000)) -> None:
        n_signals = len(signals)
        fig, axes = plt.subplots(n_signals, 1, 
                                figsize=(self.figsize[0] * 1.2, self.figsize[1] * 1.5),
                                sharex=True)
        
        if n_signals == 1:
            axes = [axes]
        
        for idx, (label, sig) in enumerate(signals.items()):
            f, t, Sxx = signal.spectrogram(sig, fs=self.sample_rate)
            
            freq_mask = (f >= freq_range[0]) & (f <= freq_range[1])
            f = f[freq_mask]
            Sxx = Sxx[freq_mask, :]
            
            power_db = 10 * np.log10(Sxx + 1e-10)
            
            pcm = axes[idx].pcolormesh(t, f, power_db,
                                      shading='gouraud', cmap='RdYlBu_r',
                                      vmin=np.percentile(power_db, 5),
                                      vmax=np.percentile(power_db, 95))
            axes[idx].set_ylabel('Frequency (Hz)', fontsize=11, fontweight='bold')
            axes[idx].set_title(f'{label} - Spectrogram', fontsize=12, fontweight='bold')
            
            cbar = fig.colorbar(pcm, ax=axes[idx], label='Power (dB)')
            cbar.ax.tick_params(labelsize=9)
            
            axes[idx].grid(True, alpha=0.2, linestyle=':')
        
        axes[-1].set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_frequency_spectrum_enhanced(self, signals: Dict[str, np.ndarray],
                                      title: str = "Enhanced Frequency Spectrum Comparison",
                                      save_path: Optional[str] = None,
                                      log_scale: bool = True) -> None:
        # 为每个信号创建独立的频谱图
        n_signals = len(signals)
        fig, axes = plt.subplots(n_signals, 1, figsize=(self.figsize[0] * 1.3, self.figsize[1] * 1.2 * n_signals))
        
        # 处理单个信号的情况
        if n_signals == 1:
            axes = [axes]
        
        for idx, (label, sig) in enumerate(signals.items()):
            ax = axes[idx]
            color = self.colors.get(label, plt.cm.tab10(np.random.rand()))
            
            n = len(sig)
            fft_result = np.fft.fft(sig)
            freq = np.fft.fftfreq(n, 1/self.sample_rate)
            magnitude = np.abs(fft_result)
            magnitude_db = 20 * np.log10(magnitude + 1e-10)
            
            positive_freq_idx = freq >= 0
            freq_pos = freq[positive_freq_idx]
            mag_db_pos = magnitude_db[positive_freq_idx]
            
            ax.plot(freq_pos, mag_db_pos, color=color, linewidth=2, alpha=0.8)
            
            ax.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Magnitude (dB)', fontsize=12, fontweight='bold')
            ax.set_title(f'{title} - {label}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            
            if log_scale:
                ax.set_xscale('log')
        
        plt.tight_layout()
        
        if save_path:
            # 确保 save_path 是字符串
            save_path_str = str(save_path)
            plt.savefig(save_path_str, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_denoising_comparison_enhanced(self, clean_signal: np.ndarray,
                                          noisy_signal: np.ndarray,
                                          denoised_results: Dict[str, np.ndarray],
                                          title: str = "Enhanced Denoising Comparison",
                                          save_path: Optional[str] = None) -> None:
        n_results = len(denoised_results)
        fig = plt.figure(figsize=(self.figsize[0] * 2.0, self.figsize[1] * 3.0))
        
        gs = fig.add_gridspec(n_results + 2, 2, hspace=0.4, wspace=0.3)
        
        time_axis = np.arange(len(clean_signal)) / self.sample_rate
        
        ax_clean = fig.add_subplot(gs[0, :])
        ax_clean.plot(time_axis, clean_signal, color=self.colors['Clean'], linewidth=1.5)
        ax_clean.set_ylabel('Amplitude', fontsize=11, fontweight='bold')
        ax_clean.set_title('Clean Signal (Original)', fontsize=13, fontweight='bold')
        ax_clean.grid(True, alpha=0.3, linestyle='--')
        
        ax_noisy = fig.add_subplot(gs[1, :])
        ax_noisy.plot(time_axis, noisy_signal, color=self.colors['Noisy'], linewidth=1.5)
        ax_noisy.set_ylabel('Amplitude', fontsize=11, fontweight='bold')
        ax_noisy.set_title('Noisy Signal (With Noise)', fontsize=13, fontweight='bold')
        ax_noisy.grid(True, alpha=0.3, linestyle='--')
        
        for idx, (algorithm, denoised_signal) in enumerate(denoised_results.items(), 2):
            ax_denoised = fig.add_subplot(gs[idx, 0])
            color = self.colors.get(algorithm, plt.cm.tab10(np.random.rand()))
            
            ax_denoised.plot(time_axis, clean_signal, color=self.colors['Clean'], 
                           alpha=0.4, linewidth=1.2, label='Clean (Ref)')
            ax_denoised.plot(time_axis, denoised_signal, color=color, 
                           linewidth=1.8, label='Denoised')
            ax_denoised.set_ylabel('Amplitude', fontsize=10, fontweight='bold')
            ax_denoised.set_title(f'{algorithm} - Denoised vs Clean', fontsize=12, fontweight='bold')
            ax_denoised.legend(loc='upper right', fontsize=9)
            ax_denoised.grid(True, alpha=0.3, linestyle='--')
            
            ax_error = fig.add_subplot(gs[idx, 1])
            error = denoised_signal - clean_signal
            error_rms = np.sqrt(np.mean(error ** 2))
            error_mean = np.mean(error)
            error_std = np.std(error)
            
            ax_error.plot(time_axis, error, color=color, linewidth=1.5)
            ax_error.axhline(y=0, color='black', linestyle='--', alpha=0.6, linewidth=1.5)
            ax_error.axhline(y=error_mean, color='red', linestyle=':', alpha=0.7, linewidth=1.2,
                           label=f'Mean: {error_mean:.4f}')
            ax_error.axhline(y=error_mean + error_std, color='green', linestyle=':', alpha=0.5, linewidth=1)
            ax_error.axhline(y=error_mean - error_std, color='green', linestyle=':', alpha=0.5, linewidth=1)
            
            ax_error.set_title(f'{algorithm} - Error Analysis\nRMS: {error_rms:.6f} | Std: {error_std:.6f}', 
                            fontsize=12, fontweight='bold')
            ax_error.grid(True, alpha=0.3, linestyle='--')
            
            ax_error.fill_between(time_axis, error, 0, 
                              where=error > 0, alpha=0.25, color='red', label='Positive')
            ax_error.fill_between(time_axis, error, 0, 
                              where=error < 0, alpha=0.25, color='blue', label='Negative')
            ax_error.legend(loc='upper right', fontsize=8)
        
        for ax in fig.get_axes():
            if idx == len(denoised_results) + 1:
                ax.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_performance_comparison_enhanced(self, comparison_results: Dict[str, Dict[str, float]],
                                         metrics: List[str] = ['SNR_improvement', 'MSE', 'LSD'],
                                         title: str = "Enhanced Performance Comparison",
                                         save_path: Optional[str] = None) -> None:
        n_metrics = len(metrics)
        
        # 针对3个指标进行特殊布局处理
        if n_metrics == 3:
            fig = plt.figure(figsize=(18, 10))
            gs = plt.GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.4)
            axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                           [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])
        else:
            fig, axes = plt.subplots(2, (n_metrics + 1) // 2, 
                                    figsize=(6 * ((n_metrics + 1) // 2), 10))
            
        if n_metrics == 1:
            axes = np.array([[axes]])
        elif n_metrics == 2:
            axes = axes.reshape(2, 1)
        
        algorithms = list(comparison_results.keys())
        
        for idx, metric in enumerate(metrics):
            if n_metrics == 3:
                # 第一个指标放在(0,0)，第二个放在(0,1)，第三个放在(1,0)-(1,1)合并位置
                if idx == 0:
                    ax = axes[0, 0]
                elif idx == 1:
                    ax = axes[0, 1]
                elif idx == 2:
                    # 移除现有的子图，创建一个跨越两列的子图
                    axes[1, 0].remove()
                    axes[1, 1].remove()
                    ax = fig.add_subplot(gs[1, :])
            else:
                row = idx // ((n_metrics + 1) // 2)
                col = idx % ((n_metrics + 1) // 2)
                ax = axes[row, col]
            
            values = [comparison_results[alg][metric] for alg in algorithms]
            
            colors_list = [self.colors.get(alg, plt.cm.tab10(np.random.rand())) 
                         for alg in algorithms]
            
            bars = ax.bar(algorithms, values, color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.5)
            ax.set_ylabel(metric, fontsize=11, fontweight='bold')
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                # 对于MSE这样的小数值，使用科学计数法显示
                if metric == 'MSE' or metric == 'RMSE':
                    text = f'{value:.6f}'
                else:
                    text = f'{value:.3f}'
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       text, ha='center', va='bottom',
                       fontsize=9, fontweight='bold')
            
            best_idx = np.argmin(values) if 'MSE' in metric or 'LSD' in metric or 'RMSE' in metric else np.argmax(values)
            if 'improvement' in metric or 'Correlation' in metric or 'SDR' in metric or 'PSNR' in metric or 'SNR' in metric:
                best_idx = np.argmax(values)
            else:
                best_idx = np.argmin(values)
            
            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)
            bars[best_idx].set_alpha(1.0)
            
            ax.text(bars[best_idx].get_x() + bars[best_idx].get_width()/2., 
                   bars[best_idx].get_height(),
                   ' ★', ha='center', va='bottom', fontsize=14, color='gold', fontweight='bold')
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_snr_comparison_enhanced(self, comparison_results: Dict[str, Dict[str, float]],
                                   title: str = "Enhanced SNR Comparison",
                                   save_path: Optional[str] = None) -> None:
        algorithms = list(comparison_results.keys())
        
        snr_noisy = [comparison_results[alg]['SNR_noisy'] for alg in algorithms]
        snr_denoised = [comparison_results[alg]['SNR_denoised'] for alg in algorithms]
        snr_improvement = [comparison_results[alg]['SNR_improvement'] for alg in algorithms]
        
        x = np.arange(len(algorithms))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(self.figsize[0] * 1.3, self.figsize[1] * 1.3))
        
        bars1 = ax.bar(x - width, snr_noisy, width, label='Noisy SNR', 
                      color=self.colors['Noisy'], alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x, snr_denoised, width, label='Denoised SNR',
                      color=self.colors['Clean'], alpha=0.8, edgecolor='black', linewidth=1.5)
        bars3 = ax.bar(x + width, snr_improvement, width, label='SNR Improvement',
                      color='#06A77D', alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('SNR (dB)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms, rotation=45, ha='right', fontsize=11)
        ax.legend(loc='upper right', framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # 修复数值显示位置，正确处理正负值
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                # 根据高度调整文本位置，负数时显示在柱子下方
                if height < 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height - 0.3,
                           f'{height:.2f}', ha='center', va='top',
                           fontsize=9, fontweight='bold', color='#FF5733')
                else:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                           f'{height:.2f}', ha='center', va='bottom',
                           fontsize=9, fontweight='bold')
        
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
        
        # 设置y轴范围，确保所有值都能显示
        all_values = snr_noisy + snr_denoised + snr_improvement
        y_min = min(all_values) - 1
        y_max = max(all_values) + 1
        ax.set_ylim(y_min, y_max)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_radar_chart_enhanced(self, comparison_results: Dict[str, Dict[str, float]],
                                  metrics: List[str] = ['SNR_improvement', 'Correlation', 'SDR', 'PSNR'],
                                  title: str = "Enhanced Algorithm Performance Radar Chart",
                                  save_path: Optional[str] = None) -> None:
        algorithms = list(comparison_results.keys())
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(self.figsize[0] * 1.2, self.figsize[1] * 1.2),
                               subplot_kw=dict(polar=True))
        
        for algorithm in algorithms:
            values = []
            for metric in metrics:
                value = comparison_results[algorithm][metric]
                if value == float('inf'):
                    value = np.max([comparison_results[alg][metric] 
                                   for alg in algorithms 
                                   if comparison_results[alg][metric] != float('inf')])
                values.append(value)
            
            normalized_values = []
            for i, (metric, value) in enumerate(zip(metrics, values)):
                all_values = [comparison_results[alg][metric] for alg in algorithms]
                min_val = min(all_values)
                max_val = max(all_values)
                if max_val - min_val > 0:
                    normalized = (value - min_val) / (max_val - min_val)
                else:
                    normalized = 1.0
                normalized_values.append(normalized)
            
            normalized_values += normalized_values[:1]
            
            color = self.colors.get(algorithm, plt.cm.tab10(np.random.rand()))
            ax.plot(angles, normalized_values, 'o-', linewidth=2.5, 
                   color=color, label=algorithm, markersize=8)
            ax.fill(angles, normalized_values, alpha=0.2, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_title(title, pad=25, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_error_distribution(self, clean_signal: np.ndarray,
                             denoised_results: Dict[str, np.ndarray],
                             title: str = "Error Distribution Analysis",
                             save_path: Optional[str] = None) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(self.figsize[0] * 1.5, self.figsize[1] * 1.5))
        
        for idx, (algorithm, denoised_signal) in enumerate(denoised_results.items()):
            row = idx // 2
            col = idx % 2
            ax = axes[row, col]
            
            error = denoised_signal - clean_signal
            color = self.colors.get(algorithm, plt.cm.tab10(np.random.rand()))
            
            ax.hist(error, bins=50, density=True, alpha=0.7, color=color, edgecolor='black')
            ax.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.7)
            ax.axvline(x=np.mean(error), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {np.mean(error):.4f}')
            ax.axvline(x=np.median(error), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(error):.4f}')
            
            ax.set_xlabel('Error', fontsize=10, fontweight='bold')
            ax.set_ylabel('Density', fontsize=10, fontweight='bold')
            ax.set_title(f'{algorithm} - Error Distribution', fontsize=12, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            std_dev = np.std(error)
            ax.text(0.05, 0.95, f'Std: {std_dev:.4f}', 
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_time_frequency_analysis(self, clean_signal: np.ndarray,
                                   noisy_signal: np.ndarray,
                                   denoised_results: Dict[str, np.ndarray],
                                   title: str = "Time-Frequency Analysis",
                                   save_path: Optional[str] = None) -> None:
        n_results = len(denoised_results)
        fig, axes = plt.subplots(n_results + 2, 1, 
                                figsize=(self.figsize[0] * 1.2, self.figsize[1] * 1.8),
                                sharex=True)
        
        signals_to_plot = {'Clean': clean_signal, 'Noisy': noisy_signal}
        signals_to_plot.update(denoised_results)
        
        for idx, (label, sig) in enumerate(signals_to_plot.items()):
            f, t, Zxx = signal.stft(sig, fs=self.sample_rate)
            magnitude = np.abs(Zxx)
            
            pcm = axes[idx].pcolormesh(t, f, magnitude,
                                      shading='gouraud', cmap='plasma')
            axes[idx].set_ylabel('Frequency (Hz)', fontsize=10, fontweight='bold')
            axes[idx].set_title(f'{label} - STFT Magnitude', fontsize=11, fontweight='bold')
            fig.colorbar(pcm, ax=axes[idx], label='Magnitude')
            axes[idx].grid(True, alpha=0.2, linestyle=':')
        
        axes[-1].set_xlabel('Time (s)', fontsize=10, fontweight='bold')
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_comprehensive_comparison(self, clean_signal: np.ndarray,
                                    noisy_signal: np.ndarray,
                                    denoised_results: Dict[str, np.ndarray],
                                    comparison_results: Dict[str, Dict[str, float]],
                                    title: str = "Comprehensive Denoising Analysis",
                                    save_path: Optional[str] = None) -> None:
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)
        
        time_axis = np.arange(len(clean_signal)) / self.sample_rate
        
        ax_wave = fig.add_subplot(gs[0, :])
        for label, sig in {'Clean': clean_signal, 'Noisy': noisy_signal}.items():
            color = self.colors.get(label, plt.cm.tab10(np.random.rand()))
            ax_wave.plot(time_axis, sig, label=label, color=color, linewidth=1.5, alpha=0.8)
        ax_wave.set_ylabel('Amplitude', fontsize=11, fontweight='bold')
        ax_wave.set_title('Signal Waveforms', fontsize=13, fontweight='bold')
        ax_wave.legend(loc='upper right', fontsize=10)
        ax_wave.grid(True, alpha=0.3, linestyle='--')
        
        algorithms = list(denoised_results.keys())
        metrics = ['SNR_improvement', 'MSE']
        
        for idx, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[1, idx])
            values = [comparison_results[alg][metric] for alg in algorithms]
            colors_list = [self.colors.get(alg, plt.cm.tab10(np.random.rand())) 
                         for alg in algorithms]
            
            bars = ax.bar(algorithms, values, color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.5)
            ax.set_ylabel(metric, fontsize=10, fontweight='bold')
            ax.set_title(f'{metric} Comparison', fontsize=11, fontweight='bold')
            ax.tick_params(axis='x', rotation=45, labelsize=9)
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                # 对于MSE这样的小数值，使用更多小数位数显示
                if metric == 'MSE' or metric == 'RMSE':
                    text = f'{value:.6f}'
                else:
                    text = f'{value:.4f}'
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       text, ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        ax_snr = fig.add_subplot(gs[2, :])
        snr_noisy = [comparison_results[alg]['SNR_noisy'] for alg in algorithms]
        snr_denoised = [comparison_results[alg]['SNR_denoised'] for alg in algorithms]
        
        x = np.arange(len(algorithms))
        width = 0.35
        
        bars1 = ax_snr.bar(x - width/2, snr_noisy, width, label='Noisy SNR',
                           color=self.colors['Noisy'], alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax_snr.bar(x + width/2, snr_denoised, width, label='Denoised SNR',
                           color=self.colors['Clean'], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax_snr.set_ylabel('SNR (dB)', fontsize=11, fontweight='bold')
        ax_snr.set_title('SNR Comparison', fontsize=13, fontweight='bold')
        ax_snr.set_xticks(x)
        ax_snr.set_xticklabels(algorithms, rotation=45, ha='right', fontsize=10)
        ax_snr.legend(loc='upper right', fontsize=10)
        ax_snr.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax_snr.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        radar_metrics = ['SNR_improvement', 'Correlation', 'SDR', 'PSNR']
        angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        ax_radar = fig.add_subplot(gs[3, :], subplot_kw=dict(polar=True))
        
        for algorithm in algorithms:
            values = []
            for metric in radar_metrics:
                value = comparison_results[algorithm][metric]
                if value == float('inf'):
                    value = np.max([comparison_results[alg][metric] 
                                   for alg in algorithms 
                                   if comparison_results[alg][metric] != float('inf')])
                values.append(value)
            
            normalized_values = []
            for i, (metric, value) in enumerate(zip(radar_metrics, values)):
                all_values = [comparison_results[alg][metric] for alg in algorithms]
                min_val = min(all_values)
                max_val = max(all_values)
                if max_val - min_val > 0:
                    normalized = (value - min_val) / (max_val - min_val)
                else:
                    normalized = 1.0
                normalized_values.append(normalized)
            
            normalized_values += normalized_values[:1]
            
            color = self.colors.get(algorithm, plt.cm.tab10(np.random.rand()))
            ax_radar.plot(angles, normalized_values, 'o-', linewidth=2.5, 
                         color=color, label=algorithm, markersize=8)
            ax_radar.fill(angles, normalized_values, alpha=0.2, color=color)
        
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(radar_metrics, fontsize=10, fontweight='bold')
        ax_radar.set_ylim(0, 1)
        ax_radar.set_title('Overall Performance Radar Chart', fontsize=13, fontweight='bold', pad=20)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        ax_radar.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=18, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_waveform(self, signals: Dict[str, np.ndarray], 
                      title: str = "Waveform Comparison",
                      save_path: Optional[str] = None) -> None:
        self.plot_waveform_enhanced(signals, title, save_path, show_zoom=False)

    def plot_spectrograms(self, signals: Dict[str, np.ndarray],
                         title: str = "Spectrogram Comparison",
                         save_path: Optional[str] = None) -> None:
        self.plot_spectrograms_enhanced(signals, title, save_path)

    def plot_frequency_spectrum(self, signals: Dict[str, np.ndarray],
                                title: str = "Frequency Spectrum Comparison",
                                save_path: Optional[str] = None) -> None:
        # 使用修改后的方法，只生成一种频谱图
        self.plot_frequency_spectrum_enhanced(signals, title, save_path)

    def plot_denoising_comparison(self, clean_signal: np.ndarray,
                                   noisy_signal: np.ndarray,
                                   denoised_results: Dict[str, np.ndarray],
                                   title: str = "Denoising Comparison",
                                   save_path: Optional[str] = None) -> None:
        self.plot_denoising_comparison_enhanced(clean_signal, noisy_signal, 
                                              denoised_results, title, save_path)

    def plot_performance_comparison(self, comparison_results: Dict[str, Dict[str, float]],
                                    metrics: List[str] = ['SNR_improvement', 'MSE', 'LSD'],
                                    title: str = "Performance Comparison",
                                    save_path: Optional[str] = None) -> None:
        self.plot_performance_comparison_enhanced(comparison_results, metrics, title, save_path)

    def plot_snr_comparison(self, comparison_results: Dict[str, Dict[str, float]],
                           title: str = "SNR Comparison",
                           save_path: Optional[str] = None) -> None:
        self.plot_snr_comparison_enhanced(comparison_results, title, save_path)

    def plot_radar_chart(self, comparison_results: Dict[str, Dict[str, float]],
                        metrics: List[str] = ['SNR_improvement', 'Correlation', 'SDR', 'PSNR'],
                        title: str = "Algorithm Performance Radar Chart",
                        save_path: Optional[str] = None) -> None:
        self.plot_radar_chart_enhanced(comparison_results, metrics, title, save_path)

    def plot_convergence(self, error_signals: Dict[str, np.ndarray],
                        window_size: int = 100,
                        title: str = "Convergence Analysis",
                        save_path: Optional[str] = None) -> None:
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for label, error in error_signals.items():
            n_samples = len(error)
            mse = np.zeros(n_samples)
            
            for n in range(window_size, n_samples):
                mse[n] = np.mean(error[n-window_size:n] ** 2)
            
            time_axis = np.arange(n_samples) / self.sample_rate
            color = self.colors.get(label, plt.cm.tab10(np.random.rand()))
            ax.plot(time_axis[window_size:], 10 * np.log10(mse[window_size:] + 1e-10),
                   label=label, alpha=0.7, linewidth=2, color=color)
        
        ax.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax.set_ylabel('MSE (dB)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()

    def plot_heatmap(self, data: np.ndarray,
                    x_labels: List[str],
                    y_labels: List[str],
                    title: str = "Performance Heatmap",
                    save_path: Optional[str] = None) -> None:
        fig, ax = plt.subplots(figsize=self.figsize)
        
        im = ax.imshow(data, cmap='RdYlGn', aspect='auto')
        
        ax.set_xticks(np.arange(len(x_labels)))
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_xticklabels(x_labels)
        ax.set_yticklabels(y_labels)
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        for i in range(len(y_labels)):
            for j in range(len(x_labels)):
                text = ax.text(j, i, f'{data[i, j]:.2f}',
                              ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, format=self.save_format, bbox_inches='tight')
        plt.show()
