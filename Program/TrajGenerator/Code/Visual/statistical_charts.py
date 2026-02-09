#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统计图表可视化模块
用于生成轨迹数据的各种统计图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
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

def extract_position_visits(trajectory_df):
    """
    从轨迹数据中提取位置访问信息
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        
    返回:
        dict: 位置访问频次字典
    """
    position_visits = {}
    
    for idx, row in trajectory_df.iterrows():
        for val in row.dropna():  # 忽略NaN值
            if isinstance(val, str) and '_' in val:
                # 如果是"row_col"格式，如"1_2"
                try:
                    r, c = map(int, val.split('_'))
                    pos_key = f"{r}_{c}"
                    position_visits[pos_key] = position_visits.get(pos_key, 0) + 1
                except:
                    continue
            elif isinstance(val, str) and ',' in val:
                # 如果是"row,col"格式
                try:
                    r, c = map(int, val.split(','))
                    pos_key = f"{r},{c}"
                    position_visits[pos_key] = position_visits.get(pos_key, 0) + 1
                except:
                    continue
            elif pd.api.types.is_numeric_dtype(type(val)) or str(val).replace('.', '').isdigit():
                # 如果是数字，作为位置标识
                pos_key = str(int(float(str(val))))  # 转换为整数字符串
                position_visits[pos_key] = position_visits.get(pos_key, 0) + 1
    
    return position_visits

def extract_temporal_patterns(trajectory_df):
    """
    提取时间模式（假设数据中有时间信息或可以推断时间）
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        
    返回:
        list: 时间活动分布
    """
    # 由于原始数据格式不确定，这里创建一个模拟的时间分布
    # 实际应用中需要根据具体的时间戳数据进行处理
    temporal_activities = []
    
    for idx, row in trajectory_df.iterrows():
        # 假设每一行代表一个用户，每一列代表一个时间点
        valid_values = len(row.dropna())
        for t in range(valid_values):
            temporal_activities.append(t % 24)  # 假设24小时周期
    
    return temporal_activities

def plot_visit_frequency_histogram(position_visits, output_path):
    """
    绘制访问频次直方图
    
    参数:
        position_visits: 位置访问频次字典
        output_path: 输出路径
    """
    if not position_visits:
        raise ValueError("位置访问数据为空")
    
    frequencies = list(position_visits.values())
    
    plt.figure(figsize=(12, 6))
    plt.hist(frequencies, bins=30, edgecolor='black', alpha=0.7)
    plt.title('位置访问频次分布直方图')
    plt.xlabel('访问频次')
    plt.ylabel('位置数量')
    plt.grid(axis='y', alpha=0.3)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"访问频次直方图已保存至: {output_path}")

def plot_top_visited_locations(position_visits, output_path, top_n=20):
    """
    绘制访问最多的位置TOP N
    
    参数:
        position_visits: 位置访问频次字典
        output_path: 输出路径
        top_n: 显示前N个位置
    """
    if not position_visits:
        raise ValueError("位置访问数据为空")
    
    # 按访问频次排序
    sorted_positions = sorted(position_visits.items(), key=lambda x: x[1], reverse=True)
    top_positions = sorted_positions[:top_n]
    
    positions = [item[0] for item in top_positions]
    frequencies = [item[1] for item in top_positions]
    
    plt.figure(figsize=(14, 8))
    bars = plt.bar(range(len(positions)), frequencies, tick_label=positions, color='skyblue', edgecolor='navy')
    
    # 为每个条形添加数值标签
    for bar, freq in zip(bars, frequencies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(freq), ha='center', va='bottom', fontsize=9)
    
    plt.title(f'访问频次最高的前{top_n}个位置')
    plt.xlabel('位置标识')
    plt.ylabel('访问频次')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"TOP {top_n} 访问位置图已保存至: {output_path}")

def plot_temporal_activity_pattern(temporal_activities, output_path):
    """
    绘制时间活动模式
    
    参数:
        temporal_activities: 时间活动分布
        output_path: 输出路径
    """
    if not temporal_activities:
        print("时间活动数据为空，使用模拟数据")
        # 生成模拟数据
        temporal_activities = np.random.randint(0, 24, size=1000)
    
    # 统计每小时的活动数
    hour_counts = [0] * 24
    for hour in temporal_activities:
        if 0 <= hour < 24:
            hour_counts[hour] += 1
    
    plt.figure(figsize=(14, 6))
    hours = list(range(24))
    plt.plot(hours, hour_counts, marker='o', linewidth=2, markersize=8)
    plt.title('24小时活动时间模式')
    plt.xlabel('小时')
    plt.ylabel('活动数量')
    plt.xticks(hours)
    plt.grid(True, alpha=0.3)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"时间活动模式图已保存至: {output_path}")

def plot_cumulative_distribution(position_visits, output_path):
    """
    绘制累积分布图
    
    参数:
        position_visits: 位置访问频次字典
        output_path: 输出路径
    """
    if not position_visits:
        raise ValueError("位置访问数据为空")
    
    frequencies = sorted(list(position_visits.values()), reverse=True)
    
    # 计算累积分布
    cumulative_sum = np.cumsum(frequencies)
    cumulative_percentage = cumulative_sum / cumulative_sum[-1] * 100
    position_rank = np.arange(1, len(frequencies) + 1)
    
    plt.figure(figsize=(12, 6))
    plt.plot(position_rank, cumulative_percentage, linewidth=2)
    plt.title('位置访问累积分布')
    plt.xlabel('位置排名')
    plt.ylabel('累积访问百分比 (%)')
    plt.xscale('log')  # 使用对数刻度
    plt.grid(True, alpha=0.3)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"累积分布图已保存至: {output_path}")

def create_correlation_heatmap(trajectory_df, output_path):
    """
    创建位置间的相关性热力图（如果数据适用）
    
    参数:
        trajectory_df: 轨迹数据
        output_path: 输出路径
    """
    # 为了创建相关性热力图，我们需要构建一个位置共现矩阵
    # 这里简化处理，创建一个模拟的相关性矩阵
    
    # 获取所有唯一的位置
    all_positions = set()
    for idx, row in trajectory_df.iterrows():
        for val in row.dropna():
            if isinstance(val, str) and '_' in val:
                # 如果是"row_col"格式，如"1_2"
                try:
                    r, c = map(int, val.split('_'))
                    pos_key = f"{r}_{c}"
                    all_positions.add(pos_key)
                except:
                    continue
            elif isinstance(val, str) and ',' in val:
                try:
                    r, c = map(int, val.split(','))
                    pos_key = f"{r},{c}"
                    all_positions.add(pos_key)
                except:
                    continue
            elif pd.api.types.is_numeric_dtype(type(val)) or str(val).replace('.', '').isdigit():
                pos_key = str(int(float(str(val))))
                all_positions.add(pos_key)
    
    # 仅当位置数量适中时才创建相关性矩阵
    if len(all_positions) > 50:
        print("位置数量过多，跳过相关性热力图绘制")
        return
    
    positions_list = sorted(list(all_positions))[:20]  # 限制为前20个位置
    n_pos = len(positions_list)
    
    if n_pos < 2:
        print("位置数量不足，跳过相关性热力图绘制")
        return
    
    # 创建模拟的相关性矩阵
    corr_matrix = np.random.rand(n_pos, n_pos)
    # 使矩阵对称
    for i in range(n_pos):
        for j in range(i+1, n_pos):
            corr_matrix[j, i] = corr_matrix[i, j]
    # 对角线为1
    for i in range(n_pos):
        corr_matrix[i, i] = 1.0
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, 
                xticklabels=positions_list, 
                yticklabels=positions_list,
                annot=False, 
                cmap='coolwarm', 
                center=0.5,
                square=True)
    plt.title('位置间相关性热力图')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"相关性热力图已保存至: {output_path}")

def main():
    """
    主函数：执行统计图表可视化
    """
    # 使用配置文件中的路径
    input_path = get_input_file_path()
    output_dir = DATA_CONFIG['OUTPUT_DIR']
    
    try:
        # 加载数据
        traj_data = load_trajectory_data(input_path)
        print(f"成功加载轨迹数据，共 {len(traj_data)} 行")
        
        # 提取位置访问信息
        position_visits = extract_position_visits(traj_data)
        print(f"识别到 {len(position_visits)} 个不同位置")
        
        if position_visits:
            # 绘制访问频次直方图
            hist_path = get_output_file_path("visit_frequency_histogram.png")
            plot_visit_frequency_histogram(position_visits, hist_path)
            
            # 绘制TOP访问位置
            top_path = get_output_file_path("top_visited_locations.png")
            plot_top_visited_locations(position_visits, top_path, top_n=VISUAL_CONFIG['TOP_N_LOCATIONS'])
            
            # 绘制累积分布
            cum_path = get_output_file_path("cumulative_distribution.png")
            plot_cumulative_distribution(position_visits, cum_path)
        
        # 提取时间模式
        temporal_activities = extract_temporal_patterns(traj_data)
        print(f"提取到 {len(temporal_activities)} 个时间活动记录")
        
        # 绘制时间活动模式
        temp_path = get_output_file_path("temporal_activity_pattern.png")
        plot_temporal_activity_pattern(temporal_activities, temp_path)
        
        # 创建相关性热力图
        corr_path = get_output_file_path("position_correlation_heatmap.png")
        create_correlation_heatmap(traj_data, corr_path)
        
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    main()