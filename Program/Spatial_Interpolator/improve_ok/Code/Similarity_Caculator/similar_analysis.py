import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import jensenshannon, euclidean
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

def calculate_entropy_weights(land_sim_matrix, env_sim_matrix):
    """
    基于熵值法计算土地利用和环境变量的自适应权重
    
    Parameters:
    - land_sim_matrix: 土地利用相似度矩阵
    - env_sim_matrix: 环境变量相似度矩阵
    
    Returns:
    - weights: 包含土地利用和环境变量权重的字典
    """
    # 将相似度矩阵转换为概率分布
    def similarity_to_prob(sim_matrix):
        # 首先将相似度归一化到[0,1]区间
        normalized = (sim_matrix - np.min(sim_matrix)) / (np.max(sim_matrix) - np.min(sim_matrix) + 1e-10)
        # 然后转换为概率分布
        prob = normalized / (np.sum(normalized) + 1e-10)
        return prob
    
    # 计算概率分布
    land_prob = similarity_to_prob(land_sim_matrix)
    env_prob = similarity_to_prob(env_sim_matrix)
    
    # 计算熵值
    def calculate_entropy(prob_matrix):
        # 避免log(0)
        prob_matrix = np.where(prob_matrix > 0, prob_matrix, 1e-10)
        entropy = -np.sum(prob_matrix * np.log(prob_matrix))
        return entropy
    
    land_entropy = calculate_entropy(land_prob)
    env_entropy = calculate_entropy(env_prob)
    
    # 计算权重
    total_entropy = land_entropy + env_entropy
    weight_land = (1 - land_entropy) / (2 - total_entropy)
    weight_env = (1 - env_entropy) / (2 - total_entropy)
    
    return {'land_use': weight_land, 'environment': weight_env}

def load_and_prepare_data(csv_path):
    """加载数据并分离土地利用与环境特征"""
    df = pd.read_csv(csv_path)
    grid_ids = df['grid_id'].values
    
    # 获取土地利用列，排除全零列
    land_use_cols = ['class_1', 'class_2', 'class_4', 'class_5', 'class_7', 'class_8']
    land_use = df[land_use_cols].values.astype(float)
    
    # 获取环境变量列
    env_var_cols = ['building_value', 'elevation_value','human_density_value','ndvi_value','road_density_value','light_value']
    env_vars = df[env_var_cols].values.astype(float)
    
    # 将土地利用转为比例（处理全零行）
    total_land = land_use.sum(axis=1, keepdims=True)
    # 避免除零：若总和为0，保持为0向量（后续JS会处理）
    prop_land = np.divide(land_use, total_land, 
                         out=np.zeros_like(land_use), 
                         where=total_land != 0)
    
    return df, grid_ids, prop_land, env_vars

def compute_pairwise_similarity(csv_path, weights=None, output_matrix_path=None):
    """
    计算所有网格两两之间的综合相似度
    
    Parameters:
    - csv_path: 输入CSV路径
    - weights: 权重字典，包含'land_use'和'environment'的权重，若为None则使用熵权法自动计算
    - output_matrix_path: 可选，保存相似度矩阵为CSV
    
    Returns:
    - sim_matrix: (n, n) 相似度矩阵
    - grid_ids: 网格ID列表
    """
    df, grid_ids, prop_land, env_vars = load_and_prepare_data(csv_path)
    n = len(grid_ids)
    
    # === 1. 土地利用相似度（Hellinger距离）===
    land_sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                sim = 1.0
            else:
                # 处理全零向量：若任一向量全零，相似度=0
                if prop_land[i].sum() == 0 or prop_land[j].sum() == 0:
                    sim = 0.0
                else:
                    # 计算Hellinger距离
                    h_distance = np.linalg.norm(np.sqrt(prop_land[i]) - np.sqrt(prop_land[j])) / np.sqrt(2)
                    # 转换为相似度
                    sim = 1 - h_distance
            land_sim_matrix[i, j] = sim
            land_sim_matrix[j, i] = sim  # 对称矩阵
    
    # === 2. 环境变量相似度（加权欧氏距离）===
    # 定义环境变量权重
    env_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])  # 初始权重设为相等
    
    # 标准化环境变量
    scaler = StandardScaler()
    env_scaled = scaler.fit_transform(env_vars)
    
    # 计算加权欧氏距离相似度
    env_sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                sim = 1.0
            else:
                # 计算加权欧氏距离
                weighted_diff = (env_scaled[i] - env_scaled[j]) * env_weights
                distance = np.linalg.norm(weighted_diff)
                # 转换为相似度：使用指数衰减函数，使相似度在[0,1]之间
                sim = np.exp(-distance)
            env_sim_matrix[i, j] = sim
            env_sim_matrix[j, i] = sim
    
    # === 3. 融合相似度 ===
    if weights is None:
        # 使用熵权法自动计算权重
        weights = calculate_entropy_weights(land_sim_matrix, env_sim_matrix)
    
    weight_land = weights['land_use']
    weight_env = weights['environment']
    total_sim_matrix = weight_land * land_sim_matrix + weight_env * env_sim_matrix
    
    # 可选：保存相似度矩阵
    if output_matrix_path:
        sim_df = pd.DataFrame(total_sim_matrix, index=grid_ids, columns=grid_ids)
        sim_df.to_csv(output_matrix_path)
        print(f"相似度矩阵已保存至: {output_matrix_path}")
    
    return total_sim_matrix, grid_ids

def get_similarity_between_two(csv_path, id1, id2, weights=None):
    """
    计算两个指定网格ID之间的相似度
    
    Parameters:
    - csv_path: CSV路径
    - id1, id2: 网格ID字符串，如 '1_1', '洪山地大'（但你的数据是 grid_cell 如 1_1）
    - weights: 权重字典，包含'land_use'和'environment'的权重，若为None则使用熵权法自动计算
    
    Returns:
    - dict with total, land, env similarity
    """
    df, grid_ids, prop_land, env_vars = load_and_prepare_data(csv_path)
    
    try:
        idx1 = list(grid_ids).index(id1)
        idx2 = list(grid_ids).index(id2)
    except ValueError:
        raise ValueError(f"ID not found: {id1} or {id2}")
    
    # 土地利用相似度（使用Hellinger距离）
    if prop_land[idx1].sum() == 0 or prop_land[idx2].sum() == 0:
        land_sim = 0.0
    else:
        # 计算Hellinger距离
        h_distance = np.linalg.norm(np.sqrt(prop_land[idx1]) - np.sqrt(prop_land[idx2])) / np.sqrt(2)
        # 转换为相似度
        land_sim = 1 - h_distance
    
    # 环境相似度（使用加权欧氏距离）
    # 定义环境变量权重
    env_weights = np.array([1/6, 1/6, 1/6, 1/6, 1/6, 1/6])  # 初始权重设为相等
    
    # 标准化环境变量
    scaler = StandardScaler()
    env_scaled = scaler.fit_transform(env_vars)
    
    # 计算加权欧氏距离
    weighted_diff = (env_scaled[idx1] - env_scaled[idx2]) * env_weights
    distance = np.linalg.norm(weighted_diff)
    # 转换为相似度：使用指数衰减函数，使相似度在[0,1]之间
    env_sim = np.exp(-distance)
    
    # 融合相似度
    if weights is None:
        # 为两个单独的相似度值创建矩阵以计算熵权
        # 这里简化处理，使用预设权重
        weights = {'land_use': 0.5, 'environment': 0.5}
    
    weight_land = weights['land_use']
    weight_env = weights['environment']
    total_sim = weight_land * land_sim + weight_env * env_sim
    
    return {
        'grid1': id1,
        'grid2': id2,
        'land_use_similarity': round(land_sim, 4),
        'environment_similarity': round(env_sim, 4),
        'total_similarity': round(total_sim, 4)
    }

def get_all_similarities_for_grid_gpu(csv_path, target_id, weights=None, exclude_target=True):
    """
    使用GPU加速计算指定网格与所有其他网格的相似度，并返回最高相似度的网格ID
    
    Parameters:
    - csv_path: CSV路径
    - target_id: 目标网格ID，如 '1_1'
    - weights: 权重字典，包含'land_use'和'environment'的权重，若为None则使用默认值
    - exclude_target: 是否排除目标网格自身（通常设为True）
    
    Returns:
    - dict with target_grid, max_sim_grid, max_similarity, and all_similarities
    """
    try:
        import cupy as cp
        from tqdm import tqdm
    except ImportError:
        raise ImportError("需要安装cupy和tqdm库: pip install cupy-cudaXX tqdm (其中XX是CUDA版本)")
    
    df, grid_ids, prop_land, env_vars = load_and_prepare_data(csv_path)
    
    try:
        target_idx = list(grid_ids).index(target_id)
    except ValueError:
        raise ValueError(f"Target ID not found: {target_id}")
    
    # 将数据复制到GPU
    prop_land_gpu = cp.asarray(prop_land)
    env_vars_gpu = cp.asarray(env_vars)
    
    # 标准化环境变量（在GPU上进行）
    mean_env = cp.mean(env_vars_gpu, axis=0)
    std_env = cp.std(env_vars_gpu, axis=0)
    std_env = cp.where(std_env == 0, 1, std_env)  # 避免除零
    env_scaled_gpu = (env_vars_gpu - mean_env) / std_env
    
    # 获取目标网格的数据（在GPU上）
    target_prop_land_gpu = prop_land_gpu[target_idx]
    target_env_scaled_gpu = env_scaled_gpu[target_idx]
    
    # 定义环境变量权重
    env_weights = cp.array([1/6, 1/6, 1/6, 1/6, 1/6, 1/6])
    
    # 融合权重
    if weights is None:
        weights = {'land_use': 0.5, 'environment': 0.5}
    weight_land = weights['land_use']
    weight_env = weights['environment']
    
    # 初始化结果数组
    similarities = []
    
    # 计算所有网格的相似度（带进度条）
    for i, grid_id in enumerate(tqdm(grid_ids, desc=f"计算 {target_id} 与其他网格的相似度")):
        if exclude_target and i == target_idx:
            continue  # 跳过目标网格自身
        
        # 土地利用相似度（使用Hellinger距离）
        current_prop_land_gpu = prop_land_gpu[i]
        if cp.sum(target_prop_land_gpu) == 0 or cp.sum(current_prop_land_gpu) == 0:
            land_sim = 0.0
        else:
            # 计算Hellinger距离
            sqrt_target = cp.sqrt(target_prop_land_gpu)
            sqrt_current = cp.sqrt(current_prop_land_gpu)
            h_distance = cp.linalg.norm(sqrt_target - sqrt_current) / cp.sqrt(2)
            # 转换为相似度
            land_sim = 1 - h_distance
        
        # 环境相似度（使用加权欧氏距离）
        current_env_scaled_gpu = env_scaled_gpu[i]
        # 计算加权欧氏距离
        weighted_diff = (target_env_scaled_gpu - current_env_scaled_gpu) * env_weights
        distance = cp.linalg.norm(weighted_diff)
        # 转换为相似度：使用指数衰减函数，使相似度在[0,1]之间
        env_sim = cp.exp(-distance)
        
        # 融合相似度
        total_sim = weight_land * land_sim + weight_env * env_sim
        
        # 将结果移到CPU内存并添加到列表
        similarity_result = {
            'grid1': target_id,
            'grid2': grid_id,
            'land_use_similarity': float(cp.round(land_sim, 4)),
            'environment_similarity': float(cp.round(env_sim, 4)),
            'total_similarity': float(cp.round(total_sim, 4))
        }
        
        similarities.append(similarity_result)
    
    # 找到最大相似度
    if similarities:
        max_result = max(similarities, key=lambda x: x['total_similarity'])
        max_sim_grid = max_result['grid2']
        max_similarity = max_result['total_similarity']
    else:
        max_sim_grid = None
        max_similarity = 0.0
    
    return {
        'target_grid': target_id,
        'max_sim_grid': max_sim_grid,
        'max_similarity': round(max_similarity, 4),
        'all_similarities': similarities
    }

# ======================
# 使用示例
# ======================

if __name__ == "__main__":
    CSV_FILE = "../result/land_use_statistics.csv"  # 替换为你的文件路径
    
    # 示例1: 计算两个特定网格的相似度
    weights = {'land_use': 0.7, 'environment': 0.3}
    result = get_similarity_between_two(CSV_FILE, '1_1', '1_2', weights=weights)
    print("两网格相似度:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    
    print("\n" + "="*50 + "\n")
    
    # 示例2: 计算全部网格的相似度矩阵（可选保存）
    # weights = {'land_use': 0.5, 'environment': 0.5}
    # sim_matrix, ids = compute_pairwise_similarity(
    #     CSV_FILE, 
    #     weights=weights, 
    #     output_matrix_path="similarity_matrix.csv"
    # )
    
    # print(f"已计算 {len(ids)} 个网格的两两相似度。")
    # print(f"前3x3相似度子矩阵:\n{sim_matrix[:3, :3]}")
    
    # 示例3: 计算一个网格与所有其他网格的相似度
    print("计算一个网格与所有其他网格的相似度:")
    try:
        all_sims_result = get_all_similarities_for_grid(CSV_FILE, '1_1', weights=weights)
        print(f"目标网格: {all_sims_result['target_grid']}")
        print(f"最高相似度网格: {all_sims_result['max_sim_grid']}")
        print(f"最高相似度: {all_sims_result['max_similarity']}")
        print(f"总共计算了 {len(all_sims_result['all_similarities'])} 个相似度")
        
        # 显示前5个最相似的网格
        top_5 = sorted(all_sims_result['all_similarities'], 
                      key=lambda x: x['total_similarity'], 
                      reverse=True)[:5]
        print("\n前5个最相似的网格:")
        for sim in top_5:
            print(f"  {sim['grid2']}: {sim['total_similarity']}")
    except Exception as e:
        print(f"计算所有相似度时出错: {e}")
        print("这可能是由于CSV文件路径或内容格式不正确导致的。")
    
    print("\n" + "="*50 + "\n")
    
    # 示例4: 使用并行计算一个网格与所有其他网格的相似度
    print("使用并行计算一个网格与所有其他网格的相似度:")
    try:
        import joblib  # 检查是否安装了joblib
        parallel_result = get_all_similarities_for_grid_parallel(CSV_FILE, '1_1', weights=weights)
        print(f"目标网格: {parallel_result['target_grid']}")
        print(f"最高相似度网格: {parallel_result['max_sim_grid']}")
        print(f"最高相似度: {parallel_result['max_similarity']}")
        print(f"总共计算了 {len(parallel_result['all_similarities'])} 个相似度")
    except ImportError:
        print("joblib未安装，无法运行并行计算示例")
    except Exception as e:
        print(f"并行计算时出错: {e}")
    
    print("\n" + "="*50 + "\n")
    
    # 示例5: 使用GPU加速计算一个网格与所有其他网格的相似度
    print("使用GPU加速计算一个网格与所有其他网格的相似度:")
    try:
        gpu_result = get_all_similarities_for_grid_gpu(CSV_FILE, '1_1', weights=weights)
        print(f"目标网格: {gpu_result['target_grid']}")
        print(f"最高相似度网格: {gpu_result['max_sim_grid']}")
        print(f"最高相似度: {gpu_result['max_similarity']}")
        print(f"总共计算了 {len(gpu_result['all_similarities'])} 个相似度")
    except ImportError as e:
        print(f"GPU加速需要额外库: {e}")
        print("请安装: pip install cupy-cudaXX tqdm (其中XX是您的CUDA版本号)")
    except Exception as e:
        print(f"GPU加速计算时出错: {e}")