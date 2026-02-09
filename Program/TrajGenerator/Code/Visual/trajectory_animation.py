#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
轨迹动画可视化模块
用于生成轨迹数据的动态动画效果
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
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

def extract_individual_trajectories(trajectory_df):
    """
    从轨迹数据中提取个体轨迹
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        
    返回:
        list: 每个个体的轨迹列表
    """
    trajectories = []
    
    for idx, row in trajectory_df.iterrows():
        # 提取单个个体的轨迹
        individual_traj = []
        for val in row.dropna():  # 忽略NaN值
            if isinstance(val, str) and '_' in val:
                # 如果是"row_col"格式，如"1_2"
                try:
                    r, c = map(float, val.split('_'))
                    individual_traj.append((r, c))
                except:
                    continue
            elif isinstance(val, str) and ',' in val:
                # 如果是"row,col"格式
                try:
                    r, c = map(float, val.split(','))
                    individual_traj.append((r, c))
                except:
                    continue
            elif pd.api.types.is_numeric_dtype(type(val)) or str(val).replace('.', '').isdigit():
                # 如果是数字，假定是某种索引
                # 这里需要根据实际数据格式调整
                # 为了演示目的，我们简单地将其转换为坐标
                coord = float(val) if pd.notna(val) else 0
                # 假设坐标是基于某种映射规则
                r = int(coord) // 100  # 示例转换
                c = int(coord) % 100
                individual_traj.append((r, c))
        
        if individual_traj:  # 只添加非空轨迹
            trajectories.append(individual_traj)
    
    return trajectories

def create_trajectory_animation(trajectory_list, output_path, frames_per_second=10):
    """
    创建轨迹动画
    
    参数:
        trajectory_list: 个体轨迹列表
        output_path: 输出动画路径
        frames_per_second: 每秒帧数
    """
    if not trajectory_list:
        raise ValueError("轨迹列表为空，无法创建动画")
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 确定坐标范围
    all_x, all_y = [], []
    for traj in trajectory_list:
        for x, y in traj:
            all_x.append(x)
            all_y.append(y)
    
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    
    # 设置坐标轴范围
    ax.set_xlim(x_min - 1, x_max + 1)
    ax.set_ylim(y_min - 1, y_max + 1)
    ax.set_title('轨迹动画')
    ax.set_xlabel('X 坐标')
    ax.set_ylabel('Y 坐标')
    ax.grid(True)
    
    # 为每个个体创建线条和点
    lines = []
    points = []
    colors = plt.cm.tab10(np.linspace(0, 1, min(len(trajectory_list), 10)))
    
    for i in range(min(len(trajectory_list), 20)):  # 限制为前20个个体以避免过度拥挤
        line, = ax.plot([], [], '-', lw=1, alpha=0.6, color=colors[i % len(colors)])
        point, = ax.plot([], [], 'o', markersize=5, color=colors[i % len(colors)])
        lines.append(line)
        points.append(point)
    
    # 动画更新函数
    def animate(frame):
        for i in range(len(lines)):
            if i < len(trajectory_list):
                traj = trajectory_list[i]
                if frame < len(traj):
                    # 更新轨迹线
                    xs = [traj[j][0] for j in range(min(frame+1, len(traj)))]
                    ys = [traj[j][1] for j in range(min(frame+1, len(traj)))]
                    lines[i].set_data(xs, ys)
                    
                    # 更新当前位置点
                    points[i].set_data([traj[frame][0]], [traj[frame][1]])
                else:
                    # 如果轨迹结束，保持最后位置
                    if len(traj) > 0:
                        points[i].set_data([traj[-1][0]], [traj[-1][1]])
        
        ax.set_title(f'轨迹动画 - 时间步: {frame}')
        return lines + points
    
    # 计算最大轨迹长度作为总帧数
    max_length = max(len(traj) for traj in trajectory_list) if trajectory_list else 100
    
    # 创建动画
    anim = FuncAnimation(fig, animate, frames=max_length, interval=1000//frames_per_second, blit=True)
    
    # 保存动画
    anim.save(output_path, writer='pillow', fps=frames_per_second)
    plt.close()
    print(f"轨迹动画已保存至: {output_path}")

def create_population_flow_animation(trajectory_list, output_path, grid_size=50):
    """
    创建群体流动动画（热力图动画）
    
    参数:
        trajectory_list: 个体轨迹列表
        output_path: 输出动画路径
        grid_size: 网格大小
    """
    if not trajectory_list:
        raise ValueError("轨迹列表为空，无法创建动画")
    
    # 确定坐标范围
    all_x, all_y = [], []
    for traj in trajectory_list:
        for x, y in traj:
            all_x.append(x)
            all_y.append(y)
    
    x_min, x_max = int(min(all_x)), int(max(all_x))
    y_min, y_max = int(min(all_y)), int(max(all_y))
    
    # 计算最大轨迹长度
    max_length = max(len(traj) for traj in trajectory_list) if trajectory_list else 100
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    def animate(frame):
        ax.clear()
        
        # 收集当前时间步的所有位置
        current_positions = []
        for traj in trajectory_list:
            if frame < len(traj):
                current_positions.append(traj[frame])
        
        if current_positions:
            # 创建热力图数据
            xs = [pos[0] for pos in current_positions]
            ys = [pos[1] for pos in current_positions]
            
            # 创建网格
            xi = np.linspace(x_min, x_max, grid_size)
            yi = np.linspace(y_min, y_max, grid_size)
            Xi, Yi = np.meshgrid(xi, yi)
            
            # 计算每个网格点的密度
            Zi = np.zeros_like(Xi)
            for x, y in zip(xs, ys):
                # 找到最近的网格点并增加计数
                x_idx = min(int((x - x_min) / (x_max - x_min) * (grid_size - 1)), grid_size - 1)
                y_idx = min(int((y - y_min) / (y_max - y_min) * (grid_size - 1)), grid_size - 1)
                Zi[y_idx, x_idx] += 1
            
            # 绘制热力图
            im = ax.contourf(Xi, Yi, Zi, levels=20, cmap='hot', alpha=0.7)
            ax.set_title(f'群体流动热力图 - 时间步: {frame}')
            ax.set_xlabel('X 坐标')
            ax.set_ylabel('Y 坐标')
            
            # 添加颜色条（只在第一次添加）
            if frame == 0:
                plt.colorbar(im, ax=ax, label='人数密度')
        else:
            ax.set_title(f'群体流动热力图 - 时间步: {frame}')
            ax.set_xlabel('X 坐标')
            ax.set_ylabel('Y 坐标')
    
    # 创建动画
    anim = FuncAnimation(fig, animate, frames=min(max_length, 100), interval=200, blit=False)
    
    # 保存动画
    anim.save(output_path, writer='pillow', fps=5)
    plt.close()
    print(f"群体流动动画已保存至: {output_path}")

def main():
    """
    主函数：执行轨迹动画可视化
    """
    # 使用配置文件中的路径
    input_path = get_input_file_path()
    output_dir = DATA_CONFIG['OUTPUT_DIR']
    
    try:
        # 加载数据
        traj_data = load_trajectory_data(input_path)
        print(f"成功加载轨迹数据，共 {len(traj_data)} 行")
        
        # 提取个体轨迹
        trajectories = extract_individual_trajectories(traj_data)
        print(f"提取到 {len(trajectories)} 个个体的轨迹")
        
        if trajectories:
            # 创建个体轨迹动画
            traj_anim_path = get_output_file_path("individual_trajectories.gif")
            create_trajectory_animation(trajectories, traj_anim_path, frames_per_second=VISUAL_CONFIG['ANIMATION_FRAMES_PER_SECOND'])
            
            # 创建群体流动动画
            flow_anim_path = get_output_file_path("population_flow.gif")
            create_population_flow_animation(trajectories, flow_anim_path, grid_size=VISUAL_CONFIG['ANIMATION_GRID_SIZE'])
        else:
            print("未能从数据中提取到有效的轨迹信息")
        
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    main()