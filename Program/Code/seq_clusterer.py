import numpy as np
from kmedoids import KMedoids
from sklearn.metrics import silhouette_score
from tqdm import tqdm

# GPU加速支持
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("CuPy已安装，GPU加速可用")
except ImportError:
    GPU_AVAILABLE = False
    print("CuPy未安装，将使用CPU计算")


class ActivitySequenceClusterer:
    """
    活动序列聚类器模块
    负责对活动序列进行聚类，支持自动确定最佳聚类数量
    """

    def __init__(self, use_gpu=False):
        self.best_cluster = None
        self.cluster_results = None
        self.model = None
        self.use_gpu = use_gpu and GPU_AVAILABLE
        if self.use_gpu:
            print("使用GPU加速计算")
        else:
            print("使用CPU计算")

    def calculate_distance_matrix(self, activity_sequences):
        """
        计算活动序列之间的距离矩阵
        支持GPU加速计算

        Args:
            activity_sequences: 活动序列列表

        Returns:
            dist_matrix: 距离矩阵
        """
        if self.use_gpu:
            return self._calculate_distance_matrix_gpu(activity_sequences)
        else:
            return self._calculate_distance_matrix_optimized(activity_sequences)
    
    def _calculate_distance_matrix_gpu(self, activity_sequences):
        """
        使用GPU加速计算距离矩阵（CuPy实现）
        跳过第一列（user_id），只计算活动序列的距离
        """
        n = len(activity_sequences)
        
        # 找到最大序列长度（跳过第一列的user_id）
        max_len = max(len(seq) - 1 for seq in activity_sequences)  # 减去user_id列
        
        # 创建CuPy数组存储填充后的序列
        padded_sequences = cp.zeros((n, max_len), dtype=cp.int32)
        
        # 将序列数据填充到数组中（跳过第一列user_id）
        for i, seq in enumerate(activity_sequences):
            # 使用简单的字符串映射避免哈希值过大，跳过第一列user_id
            seq_hashes = []
            for x in seq[1:]:  # 跳过第一列user_id
                # 使用字符串的简单整数表示，限制在int32范围内
                str_x = str(x)
                # 使用字符串的前几个字符的ASCII值之和，确保不会超出范围
                hash_val = sum(ord(c) for c in str_x[:10]) % (2**31 - 1)  # 限制在int32范围内
                seq_hashes.append(hash_val)
            
            # 填充到固定长度
            padded_seq = seq_hashes + [0] * (max_len - len(seq_hashes))
            padded_sequences[i] = cp.array(padded_seq, dtype=cp.int32)
        
        # 使用GPU并行计算距离矩阵
        dist_matrix = cp.zeros((n, n))
        
        # 批量计算所有序列对的距离
        for i in tqdm(range(n), desc="GPU计算距离矩阵"):
            # 计算序列i与其他所有序列的距离
            seq_i = padded_sequences[i:i+1, :]  # 形状为(1, max_len)
            seq_i_expanded = cp.repeat(seq_i, n, axis=0)  # 扩展为(n, max_len)
            
            # 计算差异
            diff_matrix = seq_i_expanded != padded_sequences
            dist_vector = cp.sum(diff_matrix, axis=1).astype(cp.float32) / max_len
            
            dist_matrix[i, :] = dist_vector
            dist_matrix[:, i] = dist_vector  # 确保对称性
        
        return cp.asnumpy(dist_matrix)
    
    def _calculate_distance_matrix_optimized(self, activity_sequences):
        """
        优化的CPU计算（向量化NumPy实现）
        跳过第一列（user_id），只计算活动序列的距离
        """
        n = len(activity_sequences)
        max_len = max(len(seq) - 1 for seq in activity_sequences)  # 减去user_id列
        
        # 创建NumPy数组存储填充后的序列
        padded_sequences = np.zeros((n, max_len), dtype=np.int32)
        
        for i, seq in enumerate(activity_sequences):
            # 使用与GPU版本相同的哈希函数确保一致性，跳过第一列user_id
            seq_hashes = []
            for x in seq[1:]:  # 跳过第一列user_id
                str_x = str(x)
                hash_val = sum(ord(c) for c in str_x[:10]) % (2**31 - 1)
                seq_hashes.append(hash_val)
            padded_seq = seq_hashes + [0] * (max_len - len(seq_hashes))
            padded_sequences[i] = np.array(padded_seq, dtype=np.int32)
        
        # 向量化计算距离矩阵
        dist_matrix = np.zeros((n, n))
        
        for i in tqdm(range(n), desc="CPU计算距离矩阵"):
            # 向量化计算序列i与其他序列的距离
            seq_i = padded_sequences[i:i+1, :]
            diff_matrix = seq_i != padded_sequences
            dist_vector = np.sum(diff_matrix, axis=1) / max_len
            
            dist_matrix[i, :] = dist_vector
            dist_matrix[:, i] = dist_vector  # 确保对称性
        
        return dist_matrix

    def _sequence_distance(self, seq1, seq2):
        """
        计算两个序列之间的编辑距离（简化版）
        支持GPU加速计算

        Args:
            seq1: 第一个序列
            seq2: 第二个序列

        Returns:
            distance: 两个序列之间的距离
        """
        # 如果长度不同，先进行填充
        max_len = max(len(seq1), len(seq2))

        if self.use_gpu:
            # GPU加速版本
            return self._sequence_distance_gpu(seq1, seq2, max_len)
        else:
            # CPU版本
            return self._sequence_distance_cpu(seq1, seq2, max_len)
    
    def _sequence_distance_gpu(self, seq1, seq2, max_len):
        """
        GPU加速的序列距离计算
        跳过第一列（user_id），只计算活动序列的距离
        """
        # 使用简单的字符串映射避免哈希值过大
        def safe_hash(x):
            str_x = str(x)
            return sum(ord(c) for c in str_x[:10]) % (2**31 - 1)
        
        # 将序列转换为CuPy数组（跳过第一列user_id）
        seq1_hashes = cp.array([safe_hash(x) for x in seq1[1:]], dtype=cp.int32)  # 跳过第一列
        seq2_hashes = cp.array([safe_hash(x) for x in seq2[1:]], dtype=cp.int32)  # 跳过第一列
        
        # 填充到相同长度
        if len(seq1_hashes) < max_len:
            seq1_hashes = cp.pad(seq1_hashes, (0, max_len - len(seq1_hashes)))
        if len(seq2_hashes) < max_len:
            seq2_hashes = cp.pad(seq2_hashes, (0, max_len - len(seq2_hashes)))
        
        # 计算差异
        diff_count = cp.sum(seq1_hashes != seq2_hashes)
        
        return float(diff_count / max_len)
    
    def _sequence_distance_cpu(self, seq1, seq2, max_len):
        """
        CPU版本的序列距离计算（优化版）
        跳过第一列（user_id），只计算活动序列的距离
        """
        # 使用与GPU版本相同的哈希函数确保一致性
        def safe_hash(x):
            str_x = str(x)
            return sum(ord(c) for c in str_x[:10]) % (2**31 - 1)
        
        # 使用NumPy数组提高性能（跳过第一列user_id）
        seq1_hashes = np.array([safe_hash(x) for x in seq1[1:]], dtype=np.int32)  # 跳过第一列
        seq2_hashes = np.array([safe_hash(x) for x in seq2[1:]], dtype=np.int32)  # 跳过第一列
        
        # 填充到相同长度
        if len(seq1_hashes) < max_len:
            seq1_hashes = np.pad(seq1_hashes, (0, max_len - len(seq1_hashes)))
        if len(seq2_hashes) < max_len:
            seq2_hashes = np.pad(seq2_hashes, (0, max_len - len(seq2_hashes)))
        
        # 计算差异
        diff_count = np.sum(seq1_hashes != seq2_hashes)
        
        return diff_count / max_len

    def cluster(self, activity_sequences, max_clusters=15, precomputed_dist=None, target_cluster=None):
        """
        对活动序列进行聚类，自动确定最佳聚类数量
        支持GPU加速计算

        Args:
            activity_sequences: 活动序列列表
            max_clusters: 最大聚类数量
            precomputed_dist: 预计算的距离矩阵（可选）
            target_cluster: 指定的聚类数量（如果需要指定特定数量的聚类结果）

        Returns:
            cluster_results: 聚类结果字典
            best_cluster: 最佳聚类数量（如果target_cluster为None）或指定的聚类数量
            all_scores: 所有尝试的聚类数的评分（包括指定的聚类数）
        """
        scores = []
        cluster_results = {}
        all_scores = {}

        # 如果没有提供距离矩阵，则计算
        if precomputed_dist is None:
            print(f"开始计算距离矩阵，序列数量: {len(activity_sequences)}")
            dist_matrix = self.calculate_distance_matrix(activity_sequences)
            print("距离矩阵计算完成")
        else:
            dist_matrix = precomputed_dist

        # 尝试不同数量的聚类
        cluster_range = range(2, max_clusters)
        if target_cluster is not None and target_cluster not in cluster_range:
            cluster_range = list(cluster_range) + [target_cluster]

        for num_cluster in tqdm(cluster_range, desc="聚类进度"):
            # 使用KMedoids算法进行聚类
            km = KMedoids(n_clusters=num_cluster, metric='precomputed', init='build')

            try:
                # 拟合模型
                km.fit(dist_matrix)

                # 获取聚类标签
                y_pred = km.labels_

                # 计算轮廓系数
                if len(set(y_pred)) > 1:
                    score = silhouette_score(dist_matrix, y_pred, metric="precomputed")
                    scores.append(score)
                    all_scores[num_cluster] = score
                    print(f"聚类数量: {num_cluster}, 轮廓系数: {score:.4f}")
                else:
                    score = -1
                    all_scores[num_cluster] = score
                    print(f"聚类数量: {num_cluster}, 轮廓系数: 无法计算（少于2个聚类）")

                # 保存聚类结果
                cluster_results[num_cluster] = y_pred

            except Exception as e:
                 print(f"聚类数量 {num_cluster} 时出错: {e}")
                 # 如果当前聚类数量出错，尝试使用其他初始化方法
                 try:
                     km = KMedoids(n_clusters=num_cluster, metric='precomputed', init='random')
                     km.fit(dist_matrix)
                     y_pred = km.labels_
                     
                     # 计算轮廓系数
                     if len(set(y_pred)) > 1:
                         score = silhouette_score(dist_matrix, y_pred, metric="precomputed")
                         scores.append(score)
                         all_scores[num_cluster] = score
                         print(f"聚类数量 {num_cluster} (使用random初始化), 轮廓系数: {score:.4f}")
                     else:
                         score = -1
                         all_scores[num_cluster] = score
                         print(f"聚类数量 {num_cluster} (使用random初始化), 轮廓系数: 无法计算（少于2个聚类）")
                     
                     # 保存聚类结果
                     cluster_results[num_cluster] = y_pred
                     
                 except Exception as e2:
                     print(f"聚类数量 {num_cluster} 使用random初始化也出错: {e2}")
                     scores.append(-1)  # 添加一个无效分数
                     all_scores[num_cluster] = -1
                     cluster_results[num_cluster] = None  # 标记为失败
                     continue

        # 如果指定了特定的聚类数，直接返回该聚类数的结果
        if target_cluster is not None and target_cluster in cluster_results and cluster_results[target_cluster] is not None:
            print(f"返回指定的聚类数量: {target_cluster}, 评分为: {all_scores.get(target_cluster, 'N/A')}")
            
            # 使用指定的聚类数量组织聚类结果
            y_pred = cluster_results[target_cluster]
            final_cluster_results = {}
            for cluster_index in range(target_cluster):
                cluster_list = []
                for activity in np.array(activity_sequences)[y_pred == cluster_index]:
                    cluster_list.append(activity.tolist())
                final_cluster_results[cluster_index] = cluster_list

            self.cluster_results = final_cluster_results
            self.best_cluster = target_cluster
            self.model = KMedoids(n_clusters=target_cluster, metric='precomputed', init='build')
            self.model.fit(dist_matrix)  # 保存模型

            return final_cluster_results, target_cluster, all_scores

        # 否则，确定最佳聚类数量
        valid_scores = {k: v for k, v in all_scores.items() if v != -1}  # 过滤掉无效分数
        if valid_scores:
            best_cluster = max(valid_scores, key=valid_scores.get)  # 找到评分最高的聚类数
            best_score = valid_scores[best_cluster]
            print(f"有效聚类结果数量: {len(valid_scores)}, 最佳聚类数量: {best_cluster}, 最高评分: {best_score:.4f}")

            # 使用最佳聚类数量重新聚类
            y_pred = cluster_results[best_cluster]

            # 组织聚类结果
            final_cluster_results = {}
            for cluster_index in range(best_cluster):
                cluster_list = []
                for activity in np.array(activity_sequences)[y_pred == cluster_index]:
                    cluster_list.append(activity.tolist())
                final_cluster_results[cluster_index] = cluster_list

            self.cluster_results = final_cluster_results
            self.best_cluster = best_cluster

            return final_cluster_results, best_cluster, all_scores
        else:
            best_cluster = 2  # 默认值
            print("没有有效的聚类结果，使用默认聚类数量: 2")
            return {}, best_cluster, all_scores

    def get_cluster_stats(self):
        """
        获取每个聚类的统计信息

        Returns:
            stats: 聚类统计信息字典
        """
        if self.cluster_results is None:
            raise ValueError("尚未进行聚类，请先调用cluster方法")

        stats = {}
        for cluster_id, sequences in self.cluster_results.items():
            stats[cluster_id] = {
                'size': len(sequences),
                'average_length': np.mean([len(seq) for seq in sequences]) if sequences else 0
            }

        return stats

    def visualize_clusters(self, output_file=None):
        """
        可视化聚类结果（简单文本输出）

        Args:
            output_file: 输出文件路径（可选）
        """
        if self.cluster_results is None:
            raise ValueError("尚未进行聚类，请先调用cluster方法")

        # 获取统计信息
        stats = self.get_cluster_stats()

        # 生成可视化信息
        visualization = "聚类结果统计：\n"
        visualization += "-" * 50 + "\n"
        visualization += f"{'聚类ID':<10} {'样本数量':<10} {'平均长度':<10}\n"
        visualization += "-" * 50 + "\n"

        for cluster_id in sorted(stats.keys()):
            visualization += f"{cluster_id:<10} {stats[cluster_id]['size']:<10} {stats[cluster_id]['average_length']:<10.2f}\n"

        total_samples = sum(stat['size'] for stat in stats.values())
        visualization += "-" * 50 + "\n"
        visualization += f"{'总计':<10} {total_samples:<10}\n"

        print(visualization)

        # 保存到文件
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(visualization)
            print(f"聚类统计已保存到: {output_file}")


# 示例用法
if __name__ == "__main__":
    # 示例数据
    sample_sequences = [
        ['H', 'W', 'H', '1', 'H'],
        ['H', 'W', 'H', '2', 'H'],
        ['H', 'W', 'W', 'H'],
        ['H', '3', 'H', '4', 'H'],
        ['H', '5', 'H', '6', 'H']
    ]

    # 创建并使用聚类器（启用GPU加速）
    clusterer = ActivitySequenceClusterer(use_gpu=False)  # 先使用CPU版本测试

    # 计算距离矩阵
    print("开始计算距离矩阵...")
    import time
    start_time = time.time()
    dist_matrix = clusterer.calculate_distance_matrix(sample_sequences)
    end_time = time.time()
    print(f"距离矩阵计算完成，耗时: {end_time - start_time:.4f}秒")
    print("距离矩阵:")
    print(dist_matrix)

    # 进行聚类
    cluster_results, best_cluster = clusterer.cluster(sample_sequences, max_clusters=5)

    # 显示结果
    print(f"最佳聚类数量: {best_cluster}")
    print("聚类结果:")
    for cluster_id, sequences in cluster_results.items():
        print(f"聚类 {cluster_id}: {len(sequences)} 个序列")

    # 可视化统计信息
    clusterer.visualize_clusters()
    
    # 性能对比测试
    print("\n性能对比测试:")
    print("=" * 50)
    
    # GPU版本
    gpu_clusterer = ActivitySequenceClusterer(use_gpu=True)
    start_time = time.time()
    dist_matrix_gpu = gpu_clusterer.calculate_distance_matrix(sample_sequences * 20)  # 放大测试数据
    gpu_time = time.time() - start_time
    
    # CPU版本
    cpu_clusterer = ActivitySequenceClusterer(use_gpu=False)
    start_time = time.time()
    dist_matrix_cpu = cpu_clusterer.calculate_distance_matrix(sample_sequences * 20)  # 放大测试数据
    cpu_time = time.time() - start_time
    
    print(f"GPU版本耗时: {gpu_time:.4f}秒")
    print(f"CPU版本耗时: {cpu_time:.4f}秒")
    print(f"加速比: {cpu_time/gpu_time:.2f}x")
    
    # 验证结果一致性
    if np.allclose(dist_matrix_gpu, dist_matrix_cpu, rtol=1e-5):
        print("GPU和CPU计算结果一致 ✓")
    else:
        print("GPU和CPU计算结果存在差异 ⚠")