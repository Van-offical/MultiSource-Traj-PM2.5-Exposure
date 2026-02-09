#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
聚类分析可视化模块
用于识别轨迹数据中的模式和热点区域
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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

def preprocess_trajectory_data(trajectory_df):
    """
    预处理轨迹数据，提取特征
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        
    返回:
        numpy.ndarray: 特征数组
        list: 每个轨迹的坐标列表
    """
    coordinates = []
    
    for idx, row in trajectory_df.iterrows():
        individual_coords = []
        for val in row.dropna():  # 忽略NaN值
            if isinstance(val, str) and '_' in val:
                # 如果是"row_col"格式，如"1_2"
                try:
                    r, c = map(float, val.split('_'))
                    individual_coords.append([r, c])
                except:
                    continue
            elif isinstance(val, str) and ',' in val:
                # 如果是"row,col"格式
                try:
                    r, c = map(float, val.split(','))
                    individual_coords.append([r, c])
                except:
                    continue
            elif pd.api.types.is_numeric_dtype(type(val)) or str(val).replace('.', '').isdigit():
                # 如果是数字，假定是某种索引
                coord = float(val) if pd.notna(val) else 0
                # 假设坐标是基于某种映射规则
                r = int(coord) // 100  # 示例转换
                c = int(coord) % 100
                individual_coords.append([r, c])
        
        if individual_coords:  # 只添加非空轨迹
            coordinates.extend(individual_coords)  # 展平所有坐标点
    
    if not coordinates:
        raise ValueError("无法从数据中提取坐标信息")
    
    return np.array(coordinates), coordinates

def identify_hotspots(coordinates, eps=0.5, min_samples=5):
    """
    使用DBSCAN识别热点区域
    
    参数:
        coordinates: 坐标数组
        eps: DBSCAN的邻域半径
        min_samples: 最小样本数
        
    返回:
        numpy.ndarray: 聚类标签
        numpy.ndarray: 热点中心坐标
    """
    # 标准化数据
    scaler = StandardScaler()
    scaled_coords = scaler.fit_transform(coordinates)
    
    # 使用DBSCAN聚类
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(scaled_coords)
    
    # 计算每个聚类的中心
    unique_labels = set(cluster_labels)
    hotspots = []
    
    for label in unique_labels:
        if label != -1:  # -1表示噪声点
            mask = cluster_labels == label
            cluster_coords = coordinates[mask]
            center = np.mean(cluster_coords, axis=0)
            hotspots.append(center)
    
    return cluster_labels, np.array(hotspots)

def cluster_activity_patterns(trajectory_df, n_clusters=5):
    """
    根据活动模式聚类用户
    
    参数:
        trajectory_df: 轨迹数据DataFrame
        n_clusters: 聚类数量
        
    返回:
        numpy.ndarray: 聚类标签
        numpy.ndarray: 聚类中心
    """
    # 提取每个用户的轨迹特征
    features = []
    user_ids = []
    
    for idx, row in trajectory_df.iterrows():
        # 计算轨迹的统计特征
        valid_vals = row.dropna()
        
        if len(valid_vals) > 0:
            # 特征包括：轨迹长度、平均值、标准差等
            numeric_vals = []
            for val in valid_vals:
                if isinstance(val, str) and ',' in val:
                    try:
                        # 提取坐标值
                        parts = val.split(',')
                        for part in parts:
                            if part.replace('.', '').replace('-', '').isdigit():
                                numeric_vals.append(float(part))
                    except:
                        continue
                elif pd.api.types.is_numeric_dtype(type(val)) or str(val).replace('.', '').isdigit():
                    try:
                        numeric_vals.append(float(val))
                    except:
                        continue
            
            if numeric_vals:
                # 构造特征向量
                feature_vector = [
                    len(numeric_vals),           # 轨迹长度
                    np.mean(numeric_vals),       # 平均值
                    np.std(numeric_vals),        # 标准差
                    np.min(numeric_vals),        # 最小值
                    np.max(numeric_vals),        # 最大值
                    np.median(numeric_vals)      # 中位数
                ]
                features.append(feature_vector)
                user_ids.append(idx)
    
    if not features:
        raise ValueError("无法从数据中提取有效特征")
    
    features = np.array(features)
    
    # 标准化特征
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # 使用KMeans聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(scaled_features)
    
    return np.array(cluster_labels), kmeans.cluster_centers_

def visualize_hotspots(coordinates, cluster_labels, hotspots, output_path):
    """
    可视化热点区域
    
    参数:
        coordinates: 坐标数组
        cluster_labels: 聚类标签
        hotspots: 热点中心坐标
        output_path: 输出路径
    """
    plt.figure(figsize=(12, 10))
    
    # 绘制所有点
    scatter = plt.scatter(coordinates[:, 0], coordinates[:, 1], c=cluster_labels, 
                        cmap='viridis', alpha=0.6, s=20)
    
    # 绘制热点中心
    if len(hotspots) > 0:
        plt.scatter(hotspots[:, 0], hotspots[:, 1], c='red', marker='x', s=200, linewidths=3, label='Hotspots')
    
    plt.title('轨迹热点区域识别 (DBSCAN聚类)')
    plt.xlabel('X 坐标')
    plt.ylabel('Y 坐标')
    plt.legend()
    plt.colorbar(scatter, label='Cluster Label')
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"热点区域可视化已保存至: {output_path}")

def visualize_activity_patterns(cluster_labels, cluster_centers, output_path):
    """
    可视化活动模式聚类
    
    参数:
        cluster_labels: 聚类标签
        cluster_centers: 聚类中心
        output_path: 输出路径
    """
    plt.figure(figsize=(12, 8))
    
    # 使用PCA降维到2D以便可视化
    pca = PCA(n_components=2)
    reduced_centers = pca.fit_transform(cluster_centers)
    
    # 绘制聚类中心
    plt.scatter(reduced_centers[:, 0], reduced_centers[:, 1], 
               c=range(len(reduced_centers)), cmap='tab10', s=300, 
               edgecolors='black', linewidth=2)
    
    # 添加聚类标签
    for i, (x, y) in enumerate(reduced_centers):
        plt.annotate(f'Cluster {i}', (x, y), xytext=(5, 5), textcoords='offset points')
    
    plt.title('用户活动模式聚类 (KMeans)')
    plt.xlabel('第一主成分')
    plt.ylabel('第二主成分')
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"活动模式聚类可视化已保存至: {output_path}")

def plot_cluster_statistics(trajectory_df, cluster_labels, output_path):
    """
    绘制聚类统计信息
    
    参数:
        trajectory_df: 轨迹数据
        cluster_labels: 聚类标签
        output_path: 输出路径
    """
    # 计算每个聚类的大小
    unique, counts = np.unique(cluster_labels, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(unique)), counts, tick_label=unique)
    
    # 为每个条形添加数值标签
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(count), ha='center', va='bottom')
    
    plt.title('聚类大小分布')
    plt.xlabel('聚类标签')
    plt.ylabel('用户数量')
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"聚类统计信息已保存至: {output_path}")

def main():
    """
    主函数：执行聚类分析可视化
    """
    # 使用配置文件中的路径
    input_path = get_input_file_path()
    output_dir = DATA_CONFIG['OUTPUT_DIR']
    
    try:
        # 加载数据
        traj_data = load_trajectory_data(input_path)
        print(f"成功加载轨迹数据，共 {len(traj_data)} 行")
        
        # 预处理数据
        coordinates, all_coords = preprocess_trajectory_data(traj_data)
        print(f"提取到 {len(coordinates)} 个坐标点")
        
        # 识别热点区域
        cluster_labels, hotspots = identify_hotspots(coordinates, 
                                                   eps=VISUAL_CONFIG['CLUSTER_EPS'], 
                                                   min_samples=VISUAL_CONFIG['CLUSTER_MIN_SAMPLES'])
        print(f"识别到 {len(hotspots)} 个热点区域")
        
        # 可视化热点区域
        hotspot_path = get_output_file_path("hotspot_identification.png")
        visualize_hotspots(coordinates, cluster_labels, hotspots, hotspot_path)
        
        # 根据活动模式聚类用户
        try:
            pattern_labels, pattern_centers = cluster_activity_patterns(traj_data, 
                                                                      n_clusters=VISUAL_CONFIG['NUM_ACTIVITY_CLUSTERS'])
            print(f"完成用户活动模式聚类，分为 {len(pattern_centers)} 个群组")
            
            # 可视化活动模式聚类
            pattern_path = get_output_file_path("activity_pattern_clustering.png")
            visualize_activity_patterns(pattern_labels, pattern_centers, pattern_path)
            
            # 绘制聚类统计信息
            stats_path = get_output_file_path("clustering_statistics.png")
            plot_cluster_statistics(traj_data, pattern_labels, stats_path)
            
        except Exception as e:
            print(f"活动模式聚类出现错误，跳过此步骤: {e}")
        
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    main()