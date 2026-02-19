#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可视化配置文件
统一管理所有可视化脚本的数据文件路径和参数
"""

import os

# 数据文件路径配置
DATA_CONFIG = {
    # 输入数据路径
    'TRAJECTORY_DATA_PATH': '../../Result/traj/synthetic_trajectories_2_row_col.csv',  # 轨迹数据文件
    'TRIP_DATA_PATH': '../../Result/trip_data.csv',  # 出行数据文件（备用）
    
    # 输出结果路径
    'OUTPUT_DIR': '../../Result/visual_result/traj_2',
    
    # 地图相关数据（如果需要）
    'GRID_DEFINITION_PATH': '../../Data/grid_definition.csv',  # 网格定义文件
    'BOUNDARY_SHAPEFILE_PATH': '../../Data/boundary.shp',  # 边界文件
}

# 可视化参数配置
VISUAL_CONFIG = {
    # 热力图参数
    'HEATMAP_GRID_SIZE': 100,
    'HEATMAP_COLOR_MAP': 'viridis',
    
    # 聚类参数
    'CLUSTER_EPS': 1.0,
    'CLUSTER_MIN_SAMPLES': 3,
    'NUM_ACTIVITY_CLUSTERS': 5,
    
    # 动画参数
    'ANIMATION_FRAMES_PER_SECOND': 10,
    'ANIMATION_GRID_SIZE': 50,
    
    # 统计图表参数
    'TOP_N_LOCATIONS': 20,
    'HISTOGRAM_BINS': 30,
    
    # 图表通用参数
    'FIGURE_SIZE': (12, 8),
    'DPI': 300,
    'FONT_SIZE': 12,
}

# 确保输出目录存在
os.makedirs(DATA_CONFIG['OUTPUT_DIR'], exist_ok=True)

def get_input_file_path(filename=None):
    """
    获取输入文件路径
    
    参数:
        filename: 文件名，如果不提供则返回默认轨迹数据路径
        
    返回:
        str: 完整的文件路径
    """
    if filename:
        return os.path.join(os.path.dirname(DATA_CONFIG['TRAJECTORY_DATA_PATH']), filename)
    else:
        return DATA_CONFIG['TRAJECTORY_DATA_PATH']

def get_output_file_path(filename):
    """
    获取输出文件路径
    
    参数:
        filename: 输出文件名
        
    返回:
        str: 完整的输出文件路径
    """
    return os.path.join(DATA_CONFIG['OUTPUT_DIR'], filename)

def update_config(new_config):
    """
    更新配置
    
    参数:
        new_config: 新的配置字典
    """
    for key, value in new_config.items():
        if key in DATA_CONFIG:
            DATA_CONFIG[key] = value
        elif key in VISUAL_CONFIG:
            VISUAL_CONFIG[key] = value