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

# 导入NLTK用于BLEU分数计算
try:
    from nltk.translate.bleu_score import sentence_bleu
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("警告: NLTK未安装，BLEU分数计算功能不可用。请运行 'pip install nltk' 来启用此功能")


class SequenceValidator:
    """
    序列验证器类
    评估生成序列与原始序列的相似度和合理性
    """
    
    def __init__(self):
        self.results = {}
    
    def load_sequences(self, original_path: str, generated_paths: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        加载原始序列和生成的序列，并进行数据预处理
        
        Args:
            original_path: 原始序列文件路径
            generated_paths: 生成序列文件路径列表
        
        Returns:
            original_df: 预处理后的原始序列DataFrame（仅包含在生成数据中存在的用户ID）
            generated_df: 预处理后的生成序列DataFrame（合并所有生成文件，按ID排序）
        """
        print(f"加载原始序列: {original_path}")
        original_df = pd.read_csv(original_path, header=None)
        
        # 原始文件第一行是列标题，从第二行开始才是数据
        original_df = original_df.iloc[1:].reset_index(drop=True)
        
        print(f"原始数据加载完成，形状: {original_df.shape}")
        
        # 加载并合并所有生成序列文件
        generated_dfs = []
        for path in generated_paths:
            print(f"加载生成序列: {path}")
            df = pd.read_csv(path, header=None)
            generated_dfs.append(df)
        
        # 合并所有生成序列文件
        print("合并所有生成序列文件...")
        combined_generated_df = pd.concat(generated_dfs, ignore_index=True)
        print(f"合并后生成数据形状: {combined_generated_df.shape}")
        
        # 按用户ID排序（第一列）
        print("按用户ID排序...")
        combined_generated_df = combined_generated_df.sort_values(by=0).reset_index(drop=True)
        print(f"排序后生成数据形状: {combined_generated_df.shape}")
        
        # 获取生成数据中的用户ID集合
        generated_user_ids = set(combined_generated_df.iloc[:, 0])
        print(f"生成数据中包含 {len(generated_user_ids)} 个不同的用户ID")
        
        # 从原始数据中筛选出在生成数据中存在的用户ID
        original_user_ids = set(original_df.iloc[:, 0])
        common_user_ids = generated_user_ids.intersection(original_user_ids)
        print(f"原始数据和生成数据的共同用户ID数量: {len(common_user_ids)}")
        
        # 筛选原始数据
        mask = original_df.iloc[:, 0].isin(common_user_ids)
        filtered_original_df = original_df[mask].sort_values(by=0).reset_index(drop=True)
        print(f"过滤后原始数据形状: {filtered_original_df.shape}")
        
        # 筛选生成数据，确保只包含共同的用户ID
        mask = combined_generated_df.iloc[:, 0].isin(common_user_ids)
        filtered_generated_df = combined_generated_df[mask].sort_values(by=0).reset_index(drop=True)
        print(f"过滤后生成数据形状: {filtered_generated_df.shape}")
        
        return filtered_original_df, filtered_generated_df
    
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
    
    def calculate_bleu_score(self, orig_seq: np.ndarray, gen_seq: np.ndarray) -> float:
        """
        计算BLEU-1分数（针对序列数据的适应版本）
        BLEU是一种评估生成序列与参考序列相似度的指标，常用于自然语言处理
        
        Args:
            orig_seq: 原始序列（作为参考）
            gen_seq: 生成序列（待评估）
        
        Returns:
            bleu_score: BLEU-1分数 (0-1之间，越高越好)
        """
        global NLTK_AVAILABLE
        if not NLTK_AVAILABLE:
            print("NLTK不可用，无法计算BLEU分数")
            return 0.0
        
        try:
            # 将numpy数组转换为字符串列表形式，适配NLTK的BLEU计算
            # 将每一行作为一个"句子"来处理
            orig_sentences = []
            gen_sentences = []
            
            # 如果是二维数组，按行处理
            if len(orig_seq.shape) > 1:
                for i in range(orig_seq.shape[0]):
                    orig_sentence = [str(x) for x in orig_seq[i]]
                    gen_sentence = [str(x) for x in gen_seq[i]] if i < gen_seq.shape[0] else []
                    
                    # 确保长度一致
                    min_len = min(len(orig_sentence), len(gen_sentence))
                    if min_len > 0:
                        orig_sentences.append(orig_sentence[:min_len])
                        gen_sentences.append(gen_sentence[:min_len])
            else:
                # 如果是一维数组
                orig_sentence = [str(x) for x in orig_seq]
                gen_sentence = [str(x) for x in gen_seq]
                min_len = min(len(orig_sentence), len(gen_sentence))
                if min_len > 0:
                    orig_sentences.append(orig_sentence[:min_len])
                    gen_sentences.append(gen_sentence[:min_len])
            
            if not orig_sentences or not gen_sentences:
                return 0.0
            
            # 计算BLEU分数
            bleu_scores = []
            for ref, hyp in zip(orig_sentences, gen_sentences):
                # 使用BLEU-1 (1-gram)，权重为(1, 0, 0, 0)
                try:
                    bleu = sentence_bleu([ref], hyp, weights=(1, 0, 0, 0))
                    bleu_scores.append(bleu)
                except:
                    # 如果计算失败，跳过这一行
                    continue
            
            if not bleu_scores:
                return 0.0
            
            # 返回平均BLEU分数
            avg_bleu = sum(bleu_scores) / len(bleu_scores)
            return avg_bleu
            
        except Exception as e:
            print(f"计算BLEU分数时发生错误: {str(e)}")
            return 0.0
    
    def validate_cluster_sequences(self, original_df: pd.DataFrame, generated_df: pd.DataFrame) -> Dict:
        """
        验证合并后的序列
        
        Args:
            original_df: 预处理后的原始序列DataFrame
            generated_df: 预处理后的生成序列DataFrame
        
        Returns:
            validation_results: 验证结果字典
        """
        print("开始验证序列相似度...")
        
        results = {
            'overall_metrics': {},
            'detailed_analysis': {}
        }
        
        print(f"原始数据形状: {original_df.shape}")
        print(f"生成数据形状: {generated_df.shape}")
        
        # 提取序列数据（去除ID列）
        orig_seq_data = original_df.iloc[:, 1:].values  # 去除ID列的原始序列数据
        gen_seq_data = generated_df.iloc[:, 1:].values  # 去除ID列的生成序列数据
        
        print(f"序列数据形状 - 原始: {orig_seq_data.shape}, 生成: {gen_seq_data.shape}")
        
        # 验证数据维度是否匹配
        if orig_seq_data.shape != gen_seq_data.shape:
            print(f"警告: 原始数据和生成数据形状不匹配 - 原始: {orig_seq_data.shape}, 生成: {gen_seq_data.shape}")
            # 取较小的维度进行比较
            min_rows = min(orig_seq_data.shape[0], gen_seq_data.shape[0])
            min_cols = min(orig_seq_data.shape[1], gen_seq_data.shape[1])
            
            orig_seq_data = orig_seq_data[:min_rows, :min_cols]
            gen_seq_data = gen_seq_data[:min_rows, :min_cols]
            print(f"调整后序列数据形状 - 原始: {orig_seq_data.shape}, 生成: {gen_seq_data.shape}")
        
        # 计算各种相似度指标
        distribution_sim = self.calculate_distribution_similarity(orig_seq_data, gen_seq_data)
        transition_sim = self.calculate_transition_similarity(orig_seq_data, gen_seq_data)
        entropy_sim = self.calculate_entropy_similarity(orig_seq_data, gen_seq_data)
        jaccard_sim = self.calculate_jaccard_similarity(orig_seq_data, gen_seq_data)
        pattern_pres = self.calculate_pattern_preservation(orig_seq_data, gen_seq_data)
        sequence_acc = self.calculate_sequence_accuracy(orig_seq_data, gen_seq_data)
        bleu_score = self.calculate_bleu_score(orig_seq_data, gen_seq_data)
        
        # 构建指标结果
        metric_result = {
            'total_users': orig_seq_data.shape[0],
            'sequence_length': orig_seq_data.shape[1],
            'distribution_similarity': distribution_sim,
            'transition_similarity': transition_sim,
            'entropy_similarity': entropy_sim,
            'jaccard_similarity': jaccard_sim,
            'pattern_preservation': pattern_pres,
            'sequence_accuracy': sequence_acc,
            'bleu_score': bleu_score,
            'overall_score': (distribution_sim + transition_sim + entropy_sim + 
                            jaccard_sim + pattern_pres + sequence_acc + bleu_score) / 7
        }
        
        print(f"综合得分为: {metric_result['overall_score']:.4f}")
        
        results['metrics'] = metric_result
        
        # 计算总体指标
        results['overall_metrics'] = {
            'avg_distribution_similarity': distribution_sim,
            'avg_transition_similarity': transition_sim,
            'avg_entropy_similarity': entropy_sim,
            'avg_jaccard_similarity': jaccard_sim,
            'avg_pattern_preservation': pattern_pres,
            'avg_sequence_accuracy': sequence_acc,
            'avg_bleu_score': bleu_score,
            'avg_overall_score': metric_result['overall_score']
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
            print(f"平均BLEU分数: {overall.get('avg_bleu_score', 0):.4f}")
            print(f"平均综合得分: {overall.get('avg_overall_score', 0):.4f}")
        
        # 单一指标（因为现在是合并数据）
        print("\n【合并数据详细指标】")
        metrics = validation_results.get('metrics', {})
        if metrics:
            print(f"总用户数: {metrics.get('total_users', 0)}")
            print(f"序列长度: {metrics.get('sequence_length', 0)}")
            print(f"分布相似度: {metrics.get('distribution_similarity', 0):.4f}")
            print(f"转移相似度: {metrics.get('transition_similarity', 0):.4f}")
            print(f"熵值相似度: {metrics.get('entropy_similarity', 0):.4f}")
            print(f"Jaccard相似度: {metrics.get('jaccard_similarity', 0):.4f}")
            print(f"模式保持度: {metrics.get('pattern_preservation', 0):.4f}")
            print(f"序列准确度: {metrics.get('sequence_accuracy', 0):.4f}")
            print(f"BLEU分数: {metrics.get('bleu_score', 0):.4f}")
            print(f"综合得分: {metrics.get('overall_score', 0):.4f}")
        
        print("\n" + "="*60)
        print("验证完成")
        print("="*60)


def main():
    """
    主函数：执行序列验证
    """
    validator = SequenceValidator()
    
    # 定义文件路径
    original_path = r"../../Data/activity-sequences-8000user.csv"
    # generated_paths = [
    #     r"../../Result/generated_sequence_0_20260126_021004.csv",
    #     r"../../Result/generated_sequence_1_20260126_021004.csv",
    #     r"../../Result/generated_sequence_2_20260126_021004.csv"
    # ]
    generated_paths = [
        r"../../Data/activity_sequences_7200_standard.csv"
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
        original_df, generated_df = validator.load_sequences(original_path, valid_generated_paths)
        
        print(f"原始序列形状: {original_df.shape}")
        print(f"生成序列形状: {generated_df.shape}")
        
        # 执行验证
        results = validator.validate_cluster_sequences(original_df, generated_df)
        
        # 打印验证报告
        validator.print_validation_report(results)
        
    except Exception as e:
        print(f"验证过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()