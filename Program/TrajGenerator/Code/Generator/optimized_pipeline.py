#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
优化后的序列生成主程序
整合轨迹预处理、活动序列转换、聚类和序列生成的完整流程
使用优化后的模块和统一配置管理，支持数据缓存以避免重复计算
"""

import os
import pandas as pd
import numpy as np
import datetime
import csv
import torch
from tqdm import tqdm
from typing import Optional


# 定义路径常量
DATA_DIR = "..\\..\\Data"
RESULT_DIR = "..\\..\\Result"
CLUSTER_RESULT_DIR = os.path.join(RESULT_DIR, "cluster_result")
LOGS_DIR = "..\\..\\logs"


class ActivitySequencePipeline:
    """
    活动序列处理流水线
    整合轨迹预处理、活动序列转换、聚类和序列生成的完整流程
    支持数据缓存以避免重复计算
    """
    
    def __init__(self, config_manager=None):
        from config import ConfigManager
        from logger import setup_logger
        
        self.config_manager = config_manager or ConfigManager()
        self.logger = setup_logger("pipeline")
        
        # 创建必要的目录
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(RESULT_DIR, exist_ok=True)
        os.makedirs(CLUSTER_RESULT_DIR, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)
    
    def _generate_timestamp(self) -> str:
        """生成时间戳"""
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _find_latest_file(self, prefix: str, directory: str) -> Optional[str]:
        """查找指定目录下具有指定前缀的最新文件"""
        import glob
        pattern = os.path.join(directory, f"{prefix}*")
        files = glob.glob(pattern)
        if files:
            return max(files, key=os.path.getmtime)  # 使用getmtime而不是getctime
        return None
    
    def load_and_preprocess_data(self, data_path: str) -> pd.DataFrame:
        """
        加载并预处理轨迹数据
        """
        self.logger.info(f"正在加载轨迹数据: {data_path}")
        s_df = pd.read_csv(data_path)
        self.logger.info(f"数据加载完成，共 {s_df['uid'].nunique()} 个用户")
        
        return s_df

    def cluster_trajectory_points(self, df: pd.DataFrame, distance_threshold: float = 2.0, force_recompute: bool = False) -> pd.DataFrame:
        """
        对轨迹中距离较近的点进行聚类处理
        """
        # 检查是否存在已缓存的聚类结果
        cached_file = self._find_latest_file("yjmob100k-dataset1-subset-10000x7-filled-fin-", DATA_DIR)
        
        if cached_file and not force_recompute:
            self.logger.info(f"发现缓存的聚类数据: {cached_file}, 直接加载")
            return pd.read_csv(cached_file)
        
        self.logger.info("正在进行轨迹点聚类处理...")
        
        from optimized_traj2seq import TrajDataInit
        clustered_df = TrajDataInit.process_yjmob_data_with_strict_clustering(df, distance_threshold)
        self.logger.info("轨迹点聚类处理完成")
        
        # 保存聚类后的数据
        timestamp = self._generate_timestamp()
        output_file = os.path.join(DATA_DIR, f"yjmob100k-dataset1-subset-10000x7-filled-fin-{timestamp}.csv")
        clustered_df.to_csv(output_file, index=False)
        self.logger.info(f"聚类后的数据已保存至: {output_file}")
        
        return clustered_df

    def convert_trajectory_to_activity(self, df: pd.DataFrame, 
                                     uid_column: str = 'uid', 
                                     location_column: str = 'location_id_clustered', 
                                     datetime_column: str = 'datetime',
                                     force_recompute: bool = False) -> pd.DataFrame:
        """
        将聚类后的原始轨迹抽象为活动序列
        """
        # 检查是否存在已缓存的活动序列
        cached_file = self._find_latest_file("activity-sequences-", DATA_DIR)
        
        if cached_file and not force_recompute:
            self.logger.info(f"发现缓存的活动序列: {cached_file}, 直接加载")
            return pd.read_csv(cached_file)
        
        self.logger.info("正在将轨迹转换为活动序列...")
        
        from optimized_traj2seq import TrajectoryToActivityConverter
        converter = TrajectoryToActivityConverter(self.config_manager)
        activity_sequences = converter.convert_trajectory_to_activity(
            df,
            uid_column=uid_column,
            location_column=location_column,
            datetime_column=datetime_column
        )
        
        self.logger.info("轨迹转活动序列完成")
        activity_sequences_df = pd.DataFrame(activity_sequences)
        
        # 保存活动序列
        timestamp = self._generate_timestamp()
        output_file = os.path.join(DATA_DIR, f"activity-sequences-{timestamp}.csv")
        activity_sequences_df.to_csv(output_file, index=False)
        self.logger.info(f"活动序列已保存至: {output_file}")
        
        return activity_sequences_df

    def cluster_activity_sequences(self, activity_sequences_df: pd.DataFrame, 
                                 max_clusters: int = 10, 
                                 target_cluster: Optional[int] = None,
                                 force_recompute: bool = False) -> dict:
        """
        对活动序列进行聚类
        """
        # 检查是否存在已缓存的聚类结果
        import glob
        cluster_files = glob.glob(os.path.join(CLUSTER_RESULT_DIR, "activity_sequences_*.csv"))
        if cluster_files and not force_recompute:
            self.logger.info(f"发现缓存的聚类结果，尝试加载")
            # 尝试从缓存中重建cluster_results
            cluster_results = {}
            for file in cluster_files:
                cluster_id = int(os.path.basename(file).split('_')[2].split('.')[0])
                cluster_data = pd.read_csv(file)
                cluster_results[cluster_id] = cluster_data.values.tolist()
            
            # 加载聚类评分等信息
            cached_dist_matrix = self._find_latest_file("dist_matrix_", DATA_DIR)
            if cached_dist_matrix:
                self.logger.info(f"发现缓存的距离矩阵: {cached_dist_matrix}")
            
            self.logger.info("使用缓存的聚类结果")
            return cluster_results

        self.logger.info("正在对活动序列进行聚类...")
        
        from optimized_clusterer import ActivitySequenceClusterer
        # 初始化聚类器
        clusterer = ActivitySequenceClusterer(self.config_manager)
        
        # 检查是否存在已缓存的距离矩阵
        cached_dist_matrix = self._find_latest_file("dist_matrix_", DATA_DIR)
        if cached_dist_matrix and not force_recompute:
            self.logger.info(f"发现缓存的距离矩阵: {cached_dist_matrix}, 直接加载")
            dist_matrix_df = pd.read_csv(cached_dist_matrix)
        else:
            # 计算距离矩阵
            self.logger.info("正在计算距离矩阵...")
            dist_matrix = clusterer.calculate_distance_matrix(activity_sequences_df.values.tolist())
            dist_matrix_df = pd.DataFrame(dist_matrix)
            
            # 保存距离矩阵
            timestamp = self._generate_timestamp()
            dist_matrix_file = os.path.join(DATA_DIR, f"dist_matrix_{timestamp}.csv")
            dist_matrix_df.to_csv(dist_matrix_file, index=False)
            self.logger.info(f"距离矩阵已保存至: {dist_matrix_file}")
        
        # 执行聚类
        self.logger.info("正在执行聚类...")
        cluster_results, best_cluster_nums, all_scores = clusterer.cluster(
            activity_sequences_df.values.tolist(), 
            max_clusters=max_clusters, 
            precomputed_dist=dist_matrix_df.values,
            target_cluster=target_cluster
        )
        
        self.logger.info(f"最佳聚类数量: {best_cluster_nums}")
        
        # 显示各聚类结果
        for cluster_id, sequences in cluster_results.items():
            self.logger.info(f"聚类 {cluster_id}: {len(sequences)} 个序列")
        
        # 保存聚类结果
        for cluster_id, sequences in cluster_results.items():
            sequences_df = pd.DataFrame(sequences)
            cluster_output_file = os.path.join(CLUSTER_RESULT_DIR, f"activity_sequences_{cluster_id}.csv")
            sequences_df.to_csv(cluster_output_file, index=False)
            self.logger.info(f"聚类 {cluster_id} 的结果已保存至: {cluster_output_file}")
        
        return cluster_results

    def generate_sequences_from_clusters(self, cluster_results: dict, force_recompute: bool = False) -> list:
        """
        根据聚类结果生成新的活动序列
        """
        # 检查是否存在已缓存的生成序列
        cached_file = self._find_latest_file("generated_sequence_", RESULT_DIR)
        if cached_file and not force_recompute:
            self.logger.info(f"发现缓存的生成序列: {cached_file}, 直接加载")
            # 由于生成的序列可能结构复杂，这里我们重新生成
            pass

        self.logger.info("正在根据聚类结果生成新序列...")
        
        generated_sequences = []
        
        for cluster_id, sequences in tqdm(cluster_results.items(), desc="生成各聚类的序列"):
            # 提取活动序列（去除第一个ID列）
            activity_sequences = [seq[1:] for seq in sequences]
            
            # 创建序列生成器
            from optimized_generator import SequenceGenerator
            ravel = np.ravel(np.array(activity_sequences))
            vocab = set(np.unique(ravel))
            n_vocab = len(vocab)
            generator = SequenceGenerator(activity_sequences, n_vocab, self.config_manager)
            
            # 生成新序列
            generated_seq = generator.generate(self.config_manager)
            generated_sequences.append(generated_seq)
            
            self.logger.info(f"已完成聚类 {cluster_id} 的序列生成")
        
        # 保存生成的序列
        timestamp = self._generate_timestamp()
        for idx, item in enumerate(generated_sequences):
            filename = os.path.join(RESULT_DIR, f"generated_sequence_{idx}_{timestamp}.csv")
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerows(item[0])  # 注意嵌套结构
            
            self.logger.info(f"生成的序列 {idx} 已保存至: {filename}")
        
        return generated_sequences

    def visualize_sequences(self, cluster_results: dict):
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
            self.logger.info("序列可视化完成")
        except ImportError:
            self.logger.warning("可视化模块未找到，跳过可视化步骤")

    def run_pipeline(self, data_path: str = os.path.join(DATA_DIR, "yjmob100k-dataset1-subset-10000x7-filled-8000user.csv"),
                   distance_threshold: float = 2.0,
                   max_clusters: int = 10,
                   target_cluster: Optional[int] = 3,
                   force_recompute: bool = False):
        """
        运行完整的处理流水线
        """
        self.logger.info("开始执行活动序列生成主流程...")
        
        # 检查数据文件是否存在
        if not os.path.exists(data_path):
            self.logger.error(f"错误: 数据文件不存在: {data_path}")
            # 尝试其他可能的路径
            alt_data_path = os.path.join(DATA_DIR, "yjmob100k-dataset1-subset-10000x7-filled-fin-8000user.csv")
            if os.path.exists(alt_data_path):
                data_path = alt_data_path
                self.logger.info(f"使用替代数据路径: {data_path}")
            else:
                self.logger.error(f"错误: 替代数据文件也不存在: {alt_data_path}")
                return None
        
        # 步骤1: 加载数据
        df = self.load_and_preprocess_data(data_path)
        
        # 步骤2: 轨迹点聚类
        clustered_df = self.cluster_trajectory_points(df, distance_threshold=distance_threshold, force_recompute=force_recompute)
        
        # 步骤3: 转换为活动序列
        activity_sequences_df = self.convert_trajectory_to_activity(clustered_df, force_recompute=force_recompute)
        
        # 步骤4: 活动序列聚类
        cluster_results = self.cluster_activity_sequences(
            activity_sequences_df, 
            max_clusters=max_clusters, 
            target_cluster=target_cluster,
            force_recompute=force_recompute
        )
        
        # 步骤5: 可视化（可选）
        self.visualize_sequences(cluster_results)
        
        # 步骤6: 生成新序列
        generated_sequences = self.generate_sequences_from_clusters(cluster_results, force_recompute=force_recompute)
        
        self.logger.info("所有流程执行完成！")
        self.logger.info(f"共生成 {len(generated_sequences)} 个聚类的序列")
        
        return {
            'cluster_results': cluster_results,
            'generated_sequences': generated_sequences
        }


def main():
    """
    主函数
    """
    from config import ConfigManager
    
    # 创建配置管理器
    config_manager = ConfigManager()
    
    # 创建流水线
    pipeline = ActivitySequencePipeline(config_manager)
    
    # 运行流水线
    results = pipeline.run_pipeline(
        data_path=os.path.join(DATA_DIR, "yjmob100k-dataset1-subset-10000x7-filled-8000user.csv"),
        distance_threshold=2.0,
        max_clusters=10,
        target_cluster=3,
        force_recompute=False  # 设置为True可强制重新计算所有步骤
    )
    
    if results:
        print("流水线执行成功！")
        print(f"生成了 {len(results['generated_sequences'])} 个聚类的序列")


if __name__ == "__main__":
    main()