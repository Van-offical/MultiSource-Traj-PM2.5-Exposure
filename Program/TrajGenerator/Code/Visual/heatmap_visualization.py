#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
空间热力图可视化模块
用于生成轨迹数据的空间访问密度热力图
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
import os
from config import DATA_CONFIG, VISUAL_CONFIG, get_input_file_path, get_output_file_path
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']

def load_trajectory_data(file_path):
    """
    加载轨迹数据
    
    参数:
        file_path: 轨迹数据文件路径
        
    返回:
        pandas.DataFrame: 轨迹数据
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"轨迹数据文件不存在: {file_path}")
    
    # 读取轨迹数据
    df = pd.read_csv(file_path)
    return df

def create_spatial_heatmap(trajectory_df, output_path, grid_size=100):
    """
    创建空间访问密度热力图
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        output_path: 输出图片路径
        grid_size: 网格大小
    """
    # 解析所有row_col格式的数据点
    all_points = []
    for idx, row in trajectory_df.iterrows():
        for val in row.dropna():  # 遍历每行的非空值
            if isinstance(val, str) and '_' in val:
                # 如果是"row_col"格式的字符串，如"1_1", "2_3"
                try:
                    r, c = map(int, val.split('_'))
                    all_points.append([r, c])
                except:
                    continue
            elif isinstance(val, str) and ',' in val:
                # 如果是"row,col"格式的字符串
                try:
                    r, c = map(int, val.split(','))
                    all_points.append([r, c])
                except:
                    continue
            elif isinstance(val, (int, float)):
                # 如果是单一数字，可能是索引
                all_points.append([val, idx])
    
    if not all_points:
        raise ValueError("无法从数据中提取坐标信息")
    
    points_array = np.array(all_points)
    x_data = points_array[:, 0]
    y_data = points_array[:, 1]
    
    # 创建网格
    x_min, x_max = int(x_data.min()), int(x_data.max())
    y_min, y_max = int(y_data.min()), int(y_data.max())
    
    # 创建网格
    xi, yi = np.mgrid[x_min:x_max:complex(grid_size), y_min:y_max:complex(grid_size)]
    
    # 计算密度
    coords = np.vstack([x_data, y_data])
    kernel = gaussian_kde(coords)
    zi = kernel(np.vstack([xi.flatten(), yi.flatten()]))
    
    # 创建热力图
    plt.figure(figsize=(12, 10))
    plt.contourf(xi, yi, zi.reshape(xi.shape), cmap='viridis', levels=20)
    plt.colorbar(label='访问密度')
    plt.title('轨迹数据空间访问密度热力图')
    plt.xlabel('行 (Row)')
    plt.ylabel('列 (Col)')
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"空间热力图已保存至: {output_path}")

def create_visit_frequency_heatmap(trajectory_df, output_path):
    """
    创建访问频次热力图
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        output_path: 输出图片路径
    """
    # 统计每个位置的访问频次
    position_freq = {}
    
    for idx, row in trajectory_df.iterrows():
        for col_val in row.dropna():
            if pd.notna(col_val):
                pos = str(col_val)
                # 检查是否为"row_col"格式
                if '_' in pos:
                    try:
                        r, c = map(int, pos.split('_'))
                        position_freq[(r, c)] = position_freq.get((r, c), 0) + 1
                    except:
                        continue
                # 检查是否为"row,col"格式
                elif ',' in pos:
                    try:
                        r, c = pos.split(',')
                        r, c = int(r.strip()), int(c.strip())
                        position_freq[(r, c)] = position_freq.get((r, c), 0) + 1
                    except:
                        continue
                else:
                    # 如果是单一位置索引，需要转换为行列坐标
                    pos_idx = int(pos) if pos.isdigit() else hash(pos) % 10000
                    # 假设这是一个简单的坐标映射（实际情况可能需要根据具体数据格式调整）
                    r, c = divmod(pos_idx, 100)  # 假设每行最多100列
                    position_freq[(r, c)] = position_freq.get((r, c), 0) + 1
    
    if not position_freq:
        raise ValueError("未能从数据中提取有效的访问频次信息")
    
    # 转换为矩阵形式
    rows = [pos[0] for pos in position_freq.keys()]
    cols = [pos[1] for pos in position_freq.keys()]
    r_min, r_max = min(rows), max(rows)
    c_min, c_max = min(cols), max(cols)
    
    # 创建热力图矩阵
    heatmap_matrix = np.zeros((r_max - r_min + 1, c_max - c_min + 1))
    
    for (r, c), freq in position_freq.items():
        heatmap_matrix[r - r_min, c - c_min] = freq
    
    # 绘制热力图
    plt.figure(figsize=(12, 8))
    sns.heatmap(heatmap_matrix, annot=False, cmap='YlOrRd', cbar_kws={'label': '访问频次'})
    plt.title('轨迹数据访问频次热力图')
    plt.xlabel('列 (Col)')
    plt.ylabel('行 (Row)')
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"访问频次热力图已保存至: {output_path}")

def main():
    """
    主函数：执行热力图可视化
    """
    # 使用配置文件中的路径
    input_path = get_input_file_path()
    output_dir = DATA_CONFIG['OUTPUT_DIR']
    
    try:
        # 加载数据
        traj_data = load_trajectory_data(input_path)
        print(f"成功加载轨迹数据，共 {len(traj_data)} 行")
        
        # 创建空间热力图
        spatial_heatmap_path = get_output_file_path("spatial_density_heatmap.png")
        create_spatial_heatmap(traj_data, spatial_heatmap_path, grid_size=VISUAL_CONFIG['HEATMAP_GRID_SIZE'])
        
        # 创建访问频次热力图
        freq_heatmap_path = get_output_file_path("visit_frequency_heatmap.png")
        create_visit_frequency_heatmap(traj_data, freq_heatmap_path)
        
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    main()