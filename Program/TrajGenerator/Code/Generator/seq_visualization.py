import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np
class SequenceVisualizer:
    def __init__(self, cluster_results):
        self.cluster_results = cluster_results

    @staticmethod
    def create_sequence_comparison_visualization(sequences, title="Sequence Visualization", max_sequences=168, save_path=None):
        """
        创建序列对比可视化
        H=黑色, W=白色, 数字=灰色
        """
        
        # 限制序列数量以避免图形过大
        sequences = sequences[:max_sequences]
        
        # 创建颜色映射
        def get_color(activity):
            if pd.isna(activity):
                return 'lightgray'
            activity = str(activity).strip()
            if activity == 'H':
                return 'black'
            elif activity == 'W':
                return 'white'
            else:  # 数字
                return 'gray'
        
        # 创建图形
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        
        # 计算最大序列长度
        max_length = max(len([item for item in seq if pd.notna(item)]) for seq in sequences)
        
        # 绘制序列
        for i, seq in enumerate(sequences):
            clean_seq = [item for item in seq if pd.notna(item)]
            for j, activity in enumerate(clean_seq[:max_length]):
                color = get_color(activity)
                rect = patches.Rectangle((j, i), 1, 1, 
                                    linewidth=0.5, edgecolor='lightgray', 
                                    facecolor=color)
                ax.add_patch(rect)
        
        ax.set_xlim(0, max_length)
        ax.set_ylim(0, len(sequences))
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Sequence Index', fontsize=12)
        ax.set_xlabel('Time Step', fontsize=12)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        
        # 设置x轴刻度，每24个时间步显示一个刻度
        x_ticks = np.arange(0, max_length + 1, 24)  # 每24个单位设置一个刻度
        ax.set_xticks(x_ticks)
        
        # 创建图例
        legend_elements = [
            patches.Patch(facecolor='black', edgecolor='black', label='H (Home)'),
            patches.Patch(facecolor='white', edgecolor='black', label='W (Work)'),
            patches.Patch(facecolor='gray', edgecolor='black', label='Other Activities (Numbers)')
        ]
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=12)
        
        plt.tight_layout()
        
        # 保存图像或显示
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
