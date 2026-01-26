#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
序列生成主程序
整合轨迹预处理、活动序列转换、聚类和序列生成的完整流程
"""

import os
import pandas as pd
import numpy as np
import datetime
import csv
import torch
from tqdm import tqdm

def load_and_preprocess_data(data_path):
    """
    加载并预处理轨迹数据
    """
    print("正在加载轨迹数据...")
    s_df = pd.read_csv(data_path)
    print(f"数据加载完成，共 {s_df['uid'].nunique()} 个用户")
    print(s_df.head())
    
    return s_df

def cluster_trajectory_points(df, distance_threshold=2.0):
    """
    对轨迹中距离较近的点进行聚类处理
    """
    print("正在进行轨迹点聚类处理...")
    from traj2seq import TrajDataInit
    
    clustered_df = TrajDataInit.process_yjmob_data_with_strict_clustering(df, distance_threshold)
    print("轨迹点聚类处理完成")
    print(clustered_df.head())
    
    # 保存聚类后的数据
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"..\\Data\\yjmob100k-dataset1-subset-10000x7-filled-fin-{timestamp}.csv"
    clustered_df.to_csv(output_file, index=False)
    print(f"聚类后的数据已保存至: {output_file}")
    
    return clustered_df

def convert_trajectory_to_activity(df, uid_column='uid', location_column='location_id_clustered', datetime_column='datetime'):
    """
    将聚类后的原始轨迹抽象为活动序列
    """
    print("正在将轨迹转换为活动序列...")
    from traj2seq import TrajectoryToActivityConverter
    
    converter = TrajectoryToActivityConverter()
    activity_sequences = converter.convert_trajectory_to_activity(
        df,
        uid_column=uid_column,
        location_column=location_column,
        datetime_column=datetime_column
    )
    
    print("轨迹转活动序列完成")
    activity_sequences_df = pd.DataFrame(activity_sequences)
    
    # 保存活动序列
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"..\\Data\\activity-sequences-{timestamp}.csv"
    activity_sequences_df.to_csv(output_file, index=False)
    print(f"活动序列已保存至: {output_file}")
    
    return activity_sequences_df

def cluster_activity_sequences(activity_sequences_df, max_clusters=10, target_cluster=3, use_gpu=True):
    """
    对活动序列进行聚类
    """
    print("正在对活动序列进行聚类...")
    from seq_clusterer import ActivitySequenceClusterer
    
    # 初始化聚类器
    clusterer = ActivitySequenceClusterer(use_gpu)
    
    # 计算距离矩阵
    print("正在计算距离矩阵...")
    dist_matrix = clusterer.calculate_distance_matrix(activity_sequences_df.values.tolist())
    dist_matrix_df = pd.DataFrame(dist_matrix)
    
    # 保存距离矩阵
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dist_matrix_file = f"..\\Data\\dist_matrix_{timestamp}.csv"
    dist_matrix_df.to_csv(dist_matrix_file, index=False)
    print(f"距离矩阵已保存至: {dist_matrix_file}")
    
    # 执行聚类
    print("正在执行聚类...")
    cluster_results, best_cluster_nums, all_scores = clusterer.cluster(
        activity_sequences_df.values.tolist(), 
        max_clusters=max_clusters, 
        precomputed_dist=dist_matrix_df.values,
        target_cluster=target_cluster  # 可根据需要调整
    )
    
    print(f"最佳聚类数量: {best_cluster_nums}")
    
    # 显示各聚类结果
    for cluster_id, sequences in cluster_results.items():
        print(f"聚类 {cluster_id}: {len(sequences)} 个序列")
    
    # 保存聚类结果
    os.makedirs("..\\Result\\cluster_result", exist_ok=True)
    for cluster_id, sequences in cluster_results.items():
        sequences_df = pd.DataFrame(sequences)
        cluster_output_file = f"..\\Result\\cluster_result\\activity_sequences_{cluster_id}.csv"
        sequences_df.to_csv(cluster_output_file, index=False)
        print(f"聚类 {cluster_id} 的结果已保存至: {cluster_output_file}")
    
    return cluster_results

def generate_sequences_from_clusters(cluster_results):
    """
    根据聚类结果生成新的活动序列
    """
    print("正在根据聚类结果生成新序列...")
    from seq_generator import SequenceGenerator
    import random
    
    generated_sequences = []
    
    for cluster_id, sequences in tqdm(cluster_results.items(), desc="生成各聚类的序列"):
        # 提取活动序列（去除第一个ID列）
        activity_sequences = [seq[1:] for seq in sequences]
        
        # 创建序列生成器
        generator = SequenceGenerator(activity_sequences)
        
        # 生成新序列
        generated_seq = generator.generate(max_epochs=100, batch_size=64)
        generated_sequences.append(generated_seq)
        
        print(f"已完成聚类 {cluster_id} 的序列生成")
    
    # 保存生成的序列
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("..\\Result", exist_ok=True)
    
    for idx, item in enumerate(generated_sequences):
        filename = f"..\\Result\\generated_sequence_{idx}_{timestamp}.csv"
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(item[0])  # 注意嵌套结构
        
        print(f"生成的序列 {idx} 已保存至: {filename}")
    
    return generated_sequences

def visualize_sequences(cluster_results):
    """
    可视化序列（如果需要）
    """
    try:
        from seq_visualization import SequenceVisualizer
        
        for cluster_id, sequences in cluster_results.items():
            SequenceVisualizer.create_sequence_comparison_visualization(
                sequences, 
                title=f"Cluster {cluster_id} Visualization"
            )
        print("序列可视化完成")
    except ImportError:
        print("可视化模块未找到，跳过可视化步骤")

def main():
    """
    主流程
    """
    print("开始执行活动序列生成主流程...")
    
    # 步骤1: 加载数据
    data_path = "..\\Data\\yjmob100k-dataset1-subset-10000x7-filled-8000user.csv"
    if not os.path.exists(data_path):
        print(f"警告: 数据文件不存在: {data_path}")
        return
    
    df = load_and_preprocess_data(data_path)
    
    # 步骤2: 轨迹点聚类
    clustered_df = cluster_trajectory_points(df, distance_threshold=2.0)
    
    # 步骤3: 转换为活动序列
    activity_sequences_df = convert_trajectory_to_activity(clustered_df)
    
    # 步骤4: 活动序列聚类
    cluster_results = cluster_activity_sequences(activity_sequences_df, max_clusters=10, target_cluster=3, use_gpu=True)
    
    # 步骤5: 可视化（可选）
    visualize_sequences(cluster_results)
    
    # 步骤6: 生成新序列
    generated_sequences = generate_sequences_from_clusters(cluster_results)
    
    print("所有流程执行完成！")
    print(f"共生成 {len(generated_sequences)} 个聚类的序列")

if __name__ == "__main__":
    main()