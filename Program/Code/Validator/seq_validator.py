"""
序列验证器模块
用于评估生成序列的准确度与合理性
比较原始活动序列与生成序列的相似度
"""

import os
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from scipy.spatial.distance import cosine
from scipy.stats import entropy
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class SequenceValidator:
    """
    序列验证器类
    评估生成序列与原始序列的相似度和合理性
    """
    
    def __init__(self):
        self.results = {}
    
    def load_sequences(self, original_path: str, generated_paths: List[str]) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
        """
        加载原始序列和生成的序列
        
        Args:
            original_path: 原始序列文件路径
            generated_paths: 生成序列文件路径列表
        
        Returns:
            original_df: 原始序列DataFrame
            generated_dfs: 生成序列DataFrame列表
        """
        print(f"加载原始序列: {original_path}")
        original_df = pd.read_csv(original_path, header=None)
        
        generated_dfs = []
        for path in generated_paths:
            print(f"加载生成序列: {path}")
            df = pd.read_csv(path, header=None)
            generated_dfs.append(df)
        
        return original_df, generated_dfs
    
    def calculate_distribution_similarity(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算活动类型分布相似度
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            distribution_similarity: 分布相似度（余弦相似度）
        """
        # 统计活动类型分布
        orig_counter = Counter(orig_seq.flatten())
        gen_counter = Counter(gen_seq.flatten())
        
        # 获取所有唯一活动类型
        all_activities = set(orig_counter.keys()).union(set(gen_counter.keys()))
        
        # 构建向量
        orig_vec = np.array([orig_counter.get(act, 0) for act in all_activities], dtype=float)
        gen_vec = np.array([gen_counter.get(act, 0) for act in all_activities], dtype=float)
        
        # 计算余弦相似度，添加小的epsilon防止除零
        epsilon = 1e-10
        norm_orig = np.linalg.norm(orig_vec) + epsilon
        norm_gen = np.linalg.norm(gen_vec) + epsilon
        
        if norm_orig == 0 or norm_gen == 0:
            return 0.0
        
        dot_product = np.dot(orig_vec, gen_vec)
        similarity = max(-1.0, min(1.0, dot_product / (norm_orig * norm_gen)))  # 限制在[-1, 1]范围内
        
        return max(0, similarity)  # 确保非负
    
    def calculate_transition_similarity(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算状态转移相似度
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            transition_similarity: 转移相似度
        """
        def get_transitions(seq):
            transitions = Counter()
            for row in seq:
                for i in range(len(row)-1):
                    trans = (row[i], row[i+1])
                    transitions[trans] += 1
            return transitions
        
        orig_transitions = get_transitions(orig_seq)
        gen_transitions = get_transitions(gen_seq)
        
        # 获取所有唯一转移
        all_transitions = set(orig_transitions.keys()).union(set(gen_transitions.keys()))
        
        # 构建向量
        orig_vec = np.array([orig_transitions.get(trans, 0) for trans in all_transitions], dtype=float)
        gen_vec = np.array([gen_transitions.get(trans, 0) for trans in all_transitions], dtype=float)
        
        # 计算余弦相似度，添加小的epsilon防止除零
        epsilon = 1e-10
        norm_orig = np.linalg.norm(orig_vec) + epsilon
        norm_gen = np.linalg.norm(gen_vec) + epsilon
        
        if norm_orig == 0 or norm_gen == 0:
            return 0.0
        
        dot_product = np.dot(orig_vec, gen_vec)
        similarity = max(-1.0, min(1.0, dot_product / (norm_orig * norm_gen)))  # 限制在[-1, 1]范围内
        
        return max(0, similarity)  # 确保非负
    
    def calculate_entropy_similarity(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算熵值相似度
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            entropy_similarity: 熵值相似度
        """
        # 计算活动类型的概率分布
        orig_flat = orig_seq.flatten()
        gen_flat = gen_seq.flatten()
        
        orig_counter = Counter(orig_flat)
        gen_counter = Counter(gen_flat)
        
        # 获取所有唯一活动类型
        all_activities = set(orig_counter.keys()).union(set(gen_counter.keys()))
        
        # 计算概率分布
        orig_total = len(orig_flat)
        gen_total = len(gen_flat)
        
        if orig_total == 0 or gen_total == 0:
            return 0.0
        
        orig_probs = np.array([orig_counter.get(act, 0) / orig_total for act in all_activities], dtype=float)
        gen_probs = np.array([gen_counter.get(act, 0) / gen_total for act in all_activities], dtype=float)
        
        # 确保概率和为1
        orig_probs = orig_probs / orig_probs.sum() if orig_probs.sum() > 0 else orig_probs
        gen_probs = gen_probs / gen_probs.sum() if gen_probs.sum() > 0 else gen_probs
        
        # 确保没有零概率，添加平滑
        epsilon = 1e-10
        orig_probs = orig_probs + epsilon
        gen_probs = gen_probs + epsilon
        orig_probs = orig_probs / orig_probs.sum()
        gen_probs = gen_probs / gen_probs.sum()
        
        # 计算相对熵（KL散度）
        kl_div = entropy(orig_probs, gen_probs)
        max_entropy = np.log(len(all_activities)) if len(all_activities) > 0 else 1
        
        # 转换为相似度（越小越好，所以用1减去归一化的KL散度）
        similarity = max(0, 1 - kl_div / max_entropy if max_entropy > 0 else 0)
        return similarity
    
    def calculate_jaccard_similarity(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算Jaccard相似度
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            jaccard_similarity: Jaccard相似度
        """
        orig_unique = set(orig_seq.flatten())
        gen_unique = set(gen_seq.flatten())
        
        intersection = len(orig_unique.intersection(gen_unique))
        union = len(orig_unique.union(gen_unique))
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def calculate_pattern_preservation(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算模式保持度
        检查重要的活动模式是否在生成序列中得到保持
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            pattern_preservation: 模式保持度
        """
        # 统计H（家）和W（工作）的出现频率
        orig_h_count = np.sum(orig_seq == 'H') + np.sum(orig_seq == 'h')
        orig_w_count = np.sum(orig_seq == 'W') + np.sum(orig_seq == 'w')
        
        gen_h_count = np.sum(gen_seq == 'H') + np.sum(gen_seq == 'h')
        gen_w_count = np.sum(gen_seq == 'W') + np.sum(gen_seq == 'w')
        
        total_orig = orig_seq.size
        total_gen = gen_seq.size
        
        if total_orig == 0 or total_gen == 0:
            return 0.0
        
        # 计算H和W的比例
        orig_h_ratio = orig_h_count / total_orig
        orig_w_ratio = orig_w_count / total_orig
        gen_h_ratio = gen_h_count / total_gen
        gen_w_ratio = gen_w_count / total_gen
        
        # 计算比例差异的相似度
        h_similarity = 1 - abs(orig_h_ratio - gen_h_ratio)
        w_similarity = 1 - abs(orig_w_ratio - gen_w_ratio)
        
        # 平均相似度
        avg_similarity = (h_similarity + w_similarity) / 2
        return max(0, avg_similarity)
    
    def calculate_sequence_accuracy(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算序列准确度（逐位置比较）
        
        Args:
            orig_seq: 原始序列
            gen_seq: 生成序列
        
        Returns:
            accuracy: 序列准确度
        """
        # 确保两个序列有相同的形状
        min_rows = min(orig_seq.shape[0], gen_seq.shape[0])
        min_cols = min(orig_seq.shape[1], gen_seq.shape[1])
        
        orig_trimmed = orig_seq[:min_rows, :min_cols]
        gen_trimmed = gen_seq[:min_rows, :min_cols]
        
        # 计算准确度
        matches = (orig_trimmed == gen_trimmed)
        accuracy = np.mean(matches.astype(float))
        
        return accuracy
    
    def validate_cluster_sequences(self, original_df: pd.DataFrame, generated_dfs: List[pd.DataFrame]) -> Dict:
        """
        验证聚类后的序列
        
        Args:
            original_df: 原始序列DataFrame
            generated_dfs: 生成序列DataFrame列表
        
        Returns:
            validation_results: 验证结果字典
        """
        print("开始验证序列相似度...")
        
        results = {
            'overall_metrics': {},
            'per_cluster_metrics': [],
            'detailed_analysis': {}
        }
        
        # 将原始数据转换为numpy数组
        orig_array = original_df.values
        
        cluster_metrics = []
        
        for i, gen_df in enumerate(generated_dfs):
            print(f"正在验证聚类 {i} 的生成序列...")
            
            # 将生成数据转换为numpy数组
            gen_array = gen_df.values
            
            # 计算各种相似度指标
            distribution_sim = self.calculate_distribution_similarity(orig_array, gen_array)
            transition_sim = self.calculate_transition_similarity(orig_array, gen_array)
            entropy_sim = self.calculate_entropy_similarity(orig_array, gen_array)
            jaccard_sim = self.calculate_jaccard_similarity(orig_array, gen_array)
            pattern_pres = self.calculate_pattern_preservation(orig_array, gen_array)
            sequence_acc = self.calculate_sequence_accuracy(orig_array, gen_array)
            
            cluster_metric = {
                'cluster_id': i,
                'distribution_similarity': distribution_sim,
                'transition_similarity': transition_sim,
                'entropy_similarity': entropy_sim,
                'jaccard_similarity': jaccard_sim,
                'pattern_preservation': pattern_pres,
                'sequence_accuracy': sequence_acc,
                'overall_score': (distribution_sim + transition_sim + entropy_sim + 
                                jaccard_sim + pattern_pres + sequence_acc) / 6
            }
            
            cluster_metrics.append(cluster_metric)
            print(f"聚类 {i} 的综合得分为: {cluster_metric['overall_score']:.4f}")
        
        results['per_cluster_metrics'] = cluster_metrics
        
        # 计算总体指标
        if cluster_metrics:
            avg_distribution_sim = np.mean([m['distribution_similarity'] for m in cluster_metrics])
            avg_transition_sim = np.mean([m['transition_similarity'] for m in cluster_metrics])
            avg_entropy_sim = np.mean([m['entropy_similarity'] for m in cluster_metrics])
            avg_jaccard_sim = np.mean([m['jaccard_similarity'] for m in cluster_metrics])
            avg_pattern_pres = np.mean([m['pattern_preservation'] for m in cluster_metrics])
            avg_sequence_acc = np.mean([m['sequence_accuracy'] for m in cluster_metrics])
            avg_overall_score = np.mean([m['overall_score'] for m in cluster_metrics])
            
            results['overall_metrics'] = {
                'avg_distribution_similarity': avg_distribution_sim,
                'avg_transition_similarity': avg_transition_sim,
                'avg_entropy_similarity': avg_entropy_sim,
                'avg_jaccard_similarity': avg_jaccard_sim,
                'avg_pattern_preservation': avg_pattern_pres,
                'avg_sequence_accuracy': avg_sequence_acc,
                'avg_overall_score': avg_overall_score
            }
        
        return results
    
    def print_validation_report(self, validation_results: Dict):
        """
        打印验证报告
        
        Args:
            validation_results: 验证结果字典
        """
        print("\n" + "="*60)
        print("序列验证报告")
        print("="*60)
        
        # 总体指标
        print("\n【总体指标】")
        overall = validation_results.get('overall_metrics', {})
        if overall:
            print(f"平均分布相似度: {overall.get('avg_distribution_similarity', 0):.4f}")
            print(f"平均转移相似度: {overall.get('avg_transition_similarity', 0):.4f}")
            print(f"平均熵值相似度: {overall.get('avg_entropy_similarity', 0):.4f}")
            print(f"平均Jaccard相似度: {overall.get('avg_jaccard_similarity', 0):.4f}")
            print(f"平均模式保持度: {overall.get('avg_pattern_preservation', 0):.4f}")
            print(f"平均序列准确度: {overall.get('avg_sequence_accuracy', 0):.4f}")
            print(f"平均综合得分: {overall.get('avg_overall_score', 0):.4f}")
        
        # 各聚类指标
        print("\n【各聚类详细指标】")
        for metric in validation_results.get('per_cluster_metrics', []):
            print(f"\n聚类 {metric['cluster_id']}:")
            print(f"  分布相似度: {metric['distribution_similarity']:.4f}")
            print(f"  转移相似度: {metric['transition_similarity']:.4f}")
            print(f"  熵值相似度: {metric['entropy_similarity']:.4f}")
            print(f"  Jaccard相似度: {metric['jaccard_similarity']:.4f}")
            print(f"  模式保持度: {metric['pattern_preservation']:.4f}")
            print(f"  序列准确度: {metric['sequence_accuracy']:.4f}")
            print(f"  综合得分: {metric['overall_score']:.4f}")
        
        print("\n" + "="*60)
        print("验证完成")
        print("="*60)


def main():
    """
    主函数：执行序列验证
    """
    validator = SequenceValidator()
    
    # 定义文件路径
    original_path = r"..\..\Data\activity-sequences-8000user.csv"
    generated_paths = [
        r"..\..\Result\generated_sequence_0_20260126_021004.csv",
        r"..\..\Result\generated_sequence_1_20260126_021004.csv",
        r"..\..\Result\generated_sequence_2_20260126_021004.csv"
    ]
    
    # 检查文件是否存在
    if not os.path.exists(original_path):
        print(f"错误: 原始序列文件不存在: {original_path}")
        return
    
    valid_generated_paths = []
    for path in generated_paths:
        if os.path.exists(path):
            valid_generated_paths.append(path)
        else:
            print(f"警告: 生成序列文件不存在: {path}")
    
    if not valid_generated_paths:
        print("错误: 没有找到任何生成的序列文件")
        return
    
    try:
        # 加载序列数据
        original_df, generated_dfs = validator.load_sequences(original_path, valid_generated_paths)
        
        print(f"原始序列形状: {original_df.shape}")
        for i, df in enumerate(generated_dfs):
            print(f"生成序列 {i} 形状: {df.shape}")
        
        # 执行验证
        results = validator.validate_cluster_sequences(original_df, generated_dfs)
        
        # 打印验证报告
        validator.print_validation_report(results)
        
    except Exception as e:
        print(f"验证过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()