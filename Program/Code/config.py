"""
配置管理模块
统一管理所有配置参数
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class Traj2SeqConfig:
    """轨迹转序列配置"""
    home_start_time: str = '21:00'
    home_end_time: str = '06:00'
    work_start_time: str = '09:00'
    work_end_time: str = '18:00'
    location_column: str = 'location_id_clustered'
    datetime_column: str = 'datetime'
    sequence_length: int = 24 * 7  # 一周168小时


@dataclass
class ClusterConfig:
    """聚类配置"""
    max_clusters: int = 15
    gpu_available: bool = True
    use_gpu: bool = False
    distance_threshold: float = 5.0


@dataclass
class GeneratorConfig:
    """生成器配置"""
    device: str = 'cuda'
    max_epochs: int = 10
    batch_size: int = 32
    sequence_length: int = 167
    d_model: int = 512
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.2


@dataclass
class VisualizationConfig:
    """可视化配置"""
    figsize: tuple = (20, 12)
    max_sequences: int = 168
    h_color: str = 'black'
    w_color: str = 'white'
    other_color: str = 'gray'


class ConfigManager:
    """配置管理器"""
    def __init__(self):
        self.traj2seq = Traj2SeqConfig()
        self.cluster = ClusterConfig()
        self.generator = GeneratorConfig()
        self.visualization = VisualizationConfig()
    
    def update_device(self, device: str):
        """更新设备配置"""
        self.generator.device = device
        if device == 'cpu':
            self.cluster.use_gpu = False