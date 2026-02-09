"""
优化版本的辐射模型OD矩阵计算函数
包含多种优化策略：向量化、并行化和GPU加速
"""

import numpy as np
import numba
from numba import jit, prange
from tqdm import tqdm
import operator
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

def id_distance(point1, point2):
    """计算ID距离的占位函数，实际使用时请替换为具体实现"""
    # 这里假设是欧几里得距离，根据实际需要调整
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


# 原始函数（供对比参考）
def radiation_od_matrix_original(spatial_tessellation, M, alpha=0, beta=1):
    print('Computing origin-destination matrix via radiation model\n')

    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in tqdm(spatial_tessellation):  # original
        row_i, col_i, m_i = spatial_tessellation[id_i]['row'], spatial_tessellation[id_i]['col'], spatial_tessellation[id_i]['relevance']

        edges = []
        probs = []

        # 计算归一化因子
        normalization_factor = 1.0 / (1.0 - m_i / M)

        destinations_and_distances = []
        for id_j in spatial_tessellation:  # destination
            if id_j != id_i:
                row_j, col_j, m_j = spatial_tessellation[id_j]['row'], spatial_tessellation[id_j]['col'], \
                                    spatial_tessellation[id_j]['relevance']
                destinations_and_distances += [(id_j, id_distance((row_i, col_i), (row_j, col_j)))]

        # 根据距离排序目的地
        destinations_and_distances.sort(key=operator.itemgetter(1))

        sij = 0.0
        for id_j, _ in destinations_and_distances:
            m_j = spatial_tessellation[id_j]['relevance']

            if (m_i + sij) * (m_i + sij + m_j) != 0:
                prob_origin_destination = normalization_factor * \
                                          ((m_i + alpha * sij) * m_j) / \
                                          ((m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j))
            else:
                prob_origin_destination = 0

            sij += m_j
            edges += [[id_i, id_j]]
            probs.append(prob_origin_destination)

        probs = np.array(probs)

        for i, p_ij in enumerate(probs):
            id_i = edges[i][0]
            id_j = edges[i][1]
            od_matrix[id_i][id_j] = p_ij

        # 行归一化
        sum_odm = np.sum(od_matrix[id_i])  # free constrained
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm  # balanced factor

    return od_matrix


# 优化版本1：纯NumPy向量化优化
def radiation_od_matrix_vectorized(spatial_tessellation, M, alpha=0.13, beta=0.61):
    print('Computing origin-destination matrix via radiation model (vectorized)\n')

    # 提取所有空间要素信息
    ids = list(spatial_tessellation.keys())
    n = len(ids)
    
    # 预先提取所有坐标和相关性值
    rows = np.array([spatial_tessellation[i]['row'] for i in ids])
    cols = np.array([spatial_tessellation[i]['col'] for i in ids])
    relevances = np.array([spatial_tessellation[i]['relevance'] for i in ids])

    # 计算所有点对之间的距离矩阵
    coords = np.column_stack((rows, cols))
    dist_matrix = np.zeros((n, n))
    
    # 使用向量化方式计算距离矩阵
    for i in range(n):
        dx = coords[i, 0] - coords[:, 0]
        dy = coords[i, 1] - coords[:, 1]
        dist_matrix[i, :] = np.sqrt(dx**2 + dy**2)
    
    od_matrix = np.zeros((n, n))

    for idx_i in tqdm(range(n)):
        id_i = ids[idx_i]
        m_i = relevances[idx_i]
        
        # 计算归一化因子
        normalization_factor = 1.0 / (1.0 - m_i / M) if M != 0 else 1.0
        
        # 获取除自身外的所有目的地索引
        dest_indices = np.arange(n)[np.arange(n) != idx_i]
        distances = dist_matrix[idx_i, dest_indices]
        
        # 按距离排序
        sorted_order = np.argsort(distances)
        sorted_dest_indices = dest_indices[sorted_order]
        
        # 计算累积相关性
        sorted_relevances = relevances[sorted_dest_indices]
        cumulative_sums = np.cumsum(sorted_relevances)
        
        # 计算概率
        sij_prev = 0.0
        for k, dest_idx in enumerate(sorted_dest_indices):
            m_j = relevances[dest_idx]
            sij = cumulative_sums[k]
            
            denominator = (m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j)
            if denominator != 0:
                prob_origin_destination = normalization_factor * ((m_i + alpha * sij_prev) * m_j) / denominator
            else:
                prob_origin_destination = 0.0
                
            od_matrix[idx_i, dest_idx] = prob_origin_destination
            sij_prev = sij
        
        # 行归一化
        row_sum = np.sum(od_matrix[idx_i])
        if row_sum > 0.0:
            od_matrix[idx_i] /= row_sum

    return od_matrix


# 优化版本2：使用Numba JIT编译优化
@jit(nopython=True)
def compute_radiation_probs_numba(m_i, relevances_sorted, M, alpha, beta, normalization_factor):
    """
    Numba JIT编译的辐射模型概率计算函数
    """
    n_dest = len(relevances_sorted)
    probs = np.zeros(n_dest)
    
    sij = 0.0
    for k in range(n_dest):
        m_j = relevances_sorted[k]
        
        if (m_i + sij) * (m_i + sij + m_j) != 0:
            prob = normalization_factor * ((m_i + alpha * sij) * m_j) / \
                   ((m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j))
        else:
            prob = 0.0
            
        probs[k] = prob
        sij += m_j
        
    return probs

def radiation_od_matrix_numba(spatial_tessellation, M, alpha=0.13, beta=0.61):
    print('Computing origin-destination matrix via radiation model (numba optimized)\n')

    # 提取所有空间要素信息
    ids = list(spatial_tessellation.keys())
    n = len(ids)
    
    # 预先提取所有坐标和相关性值
    rows = np.array([spatial_tessellation[i]['row'] for i in ids])
    cols = np.array([spatial_tessellation[i]['col'] for i in ids])
    relevances = np.array([spatial_tessellation[i]['relevance'] for i in ids])

    od_matrix = np.zeros((n, n))

    for idx_i in tqdm(range(n)):
        m_i = relevances[idx_i]
        
        # 计算归一化因子
        normalization_factor = 1.0 / (1.0 - m_i / M) if M != 0 else 1.0
        
        # 创建距离数组
        dx = rows[idx_i] - rows
        dy = cols[idx_i] - cols
        distances = np.sqrt(dx**2 + dy**2)
        
        # 排除自身，按距离排序
        mask = np.arange(n) != idx_i
        valid_distances = distances[mask]
        valid_relevances = relevances[mask]
        
        sort_idx = np.argsort(valid_distances)
        sorted_relevances = valid_relevances[sort_idx]
        
        # 使用JIT编译的函数计算概率
        probs = compute_radiation_probs_numba(m_i, sorted_relevances, M, alpha, beta, normalization_factor)
        
        # 填充到od_matrix
        valid_ids = np.arange(n)[mask][sort_idx]
        od_matrix[idx_i, valid_ids] = probs
        
        # 行归一化
        row_sum = np.sum(od_matrix[idx_i])
        if row_sum > 0.0:
            od_matrix[idx_i] /= row_sum

    return od_matrix


# 优化版本3：并行化处理
def radiation_od_matrix_parallel(spatial_tessellation, M, alpha=0.13, beta=0.61, n_jobs=None):
    print('Computing origin-destination matrix via radiation model (parallelized)\n')
    
    if n_jobs is None:
        n_jobs = min(mp.cpu_count(), 4)  # 限制并发数避免内存问题

    # 提取所有空间要素信息
    ids = list(spatial_tessellation.keys())
    n = len(ids)
    
    # 预先提取所有坐标和相关性值
    rows = np.array([spatial_tessellation[i]['row'] for i in ids])
    cols = np.array([spatial_tessellation[i]['col'] for i in ids])
    relevances = np.array([spatial_tessellation[i]['relevance'] for i in ids])

    # 计算距离矩阵
    coords = np.column_stack((rows, cols))
    dist_matrix = np.zeros((n, n))
    
    for i in range(n):
        dx = coords[i, 0] - coords[:, 0]
        dy = coords[i, 1] - coords[:, 1]
        dist_matrix[i, :] = np.sqrt(dx**2 + dy**2)

    od_matrix = np.zeros((n, n))

    def compute_row(idx_i):
        id_i = ids[idx_i]
        m_i = relevances[idx_i]
        
        # 计算归一化因子
        normalization_factor = 1.0 / (1.0 - m_i / M) if M != 0 else 1.0
        
        # 获取除自身外的所有目的地索引
        dest_indices = np.arange(n)[np.arange(n) != idx_i]
        distances = dist_matrix[idx_i, dest_indices]
        
        # 按距离排序
        sorted_order = np.argsort(distances)
        sorted_dest_indices = dest_indices[sorted_order]
        
        # 计算累积相关性
        sorted_relevances = relevances[sorted_dest_indices]
        cumulative_sums = np.cumsum(sorted_relevances)
        
        # 计算概率
        sij_prev = 0.0
        row_probs = np.zeros(n)
        for k, dest_idx in enumerate(sorted_dest_indices):
            m_j = relevances[dest_idx]
            sij = cumulative_sums[k]
            
            denominator = (m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j)
            if denominator != 0:
                prob_origin_destination = normalization_factor * ((m_i + alpha * sij_prev) * m_j) / denominator
            else:
                prob_origin_destination = 0.0
                
            row_probs[dest_idx] = prob_origin_destination
            sij_prev = sij
        
        # 行归一化
        row_sum = np.sum(row_probs)
        if row_sum > 0.0:
            row_probs /= row_sum
            
        return idx_i, row_probs

    # 并行处理每一行
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        futures = [executor.submit(compute_row, idx_i) for idx_i in range(n)]
        
        for future in tqdm(as_completed(futures), total=n):
            idx_i, row_probs = future.result()
            od_matrix[idx_i] = row_probs

    return od_matrix


# 优化版本4：GPU加速 (使用CuPy，如果可用)
def radiation_od_matrix_gpu(spatial_tessellation, M, alpha=0.13, beta=0.61):
    """
    GPU加速版本的辐射模型OD矩阵计算
    注意：此函数需要cupy库支持
    """
    try:
        import cupy as cp
        print('Computing origin-destination matrix via radiation model (GPU accelerated)\n')

        # 提取所有空间要素信息
        ids = list(spatial_tessellation.keys())
        n = len(ids)
        
        # 预先提取所有坐标和相关性值并转移到GPU
        rows = cp.array([spatial_tessellation[i]['row'] for i in ids])
        cols = cp.array([spatial_tessellation[i]['col'] for i in ids])
        relevances = cp.array([spatial_tessellation[i]['relevance'] for i in ids])

        # 计算距离矩阵
        coords = cp.column_stack((rows, cols))
        dist_matrix = cp.zeros((n, n))
        
        for i in range(n):
            dx = coords[i, 0] - coords[:, 0]
            dy = coords[i, 1] - coords[:, 1]
            dist_matrix[i, :] = cp.sqrt(dx**2 + dy**2)

        od_matrix = cp.zeros((n, n))

        for idx_i in tqdm(range(n)):
            m_i = relevances[idx_i]
            
            # 计算归一化因子
            normalization_factor = 1.0 / (1.0 - m_i / M) if M != 0 else 1.0
            
            # 创建掩码排除自身
            mask = cp.arange(n) != idx_i
            valid_distances = dist_matrix[idx_i, mask]
            valid_relevances = relevances[mask]
            
            # 按距离排序
            sort_idx = cp.argsort(valid_distances)
            sorted_relevances = valid_relevances[sort_idx]
            
            # 计算累积相关性
            cumulative_sums = cp.cumsum(sorted_relevances)
            
            # 计算概率
            sij_shifted = cp.concatenate([cp.array([0]), cumulative_sums[:-1]])
            sij = sij_shifted
            
            numerator = normalization_factor * ((m_i + alpha * sij) * sorted_relevances)
            denominator = (m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + sorted_relevances)
            probs = cp.where(denominator != 0, numerator / denominator, 0.0)
            
            # 填充到od_matrix
            valid_ids = cp.arange(n, dtype=cp.int32)[mask][sort_idx]
            od_matrix[idx_i, valid_ids] = probs
            
            # 行归一化
            row_sum = cp.sum(od_matrix[idx_i])
            if row_sum > 0.0:
                od_matrix[idx_i] /= row_sum

        # 转换回CPU内存
        result = cp.asnumpy(od_matrix)
        return result
        
    except ImportError:
        print("CuPy not available, falling back to CPU version")
        return radiation_od_matrix_vectorized(spatial_tessellation, M, alpha, beta)


# 推荐使用的优化函数
def radiation_od_matrix_optimized(spatial_tessellation, M, alpha=0.13, beta=0.61, method='numba'):
    """
    推荐的优化版辐射模型OD矩阵计算函数
    
    Parameters:
    - spatial_tessellation: 空间镶嵌字典
    - M: 总相关性
    - alpha, beta: 辐射模型参数
    - method: 优化方法 ('vectorized', 'numba', 'parallel', 'gpu')
    """
    if method == 'vectorized':
        return radiation_od_matrix_vectorized(spatial_tessellation, M, alpha, beta)
    elif method == 'numba':
        return radiation_od_matrix_numba(spatial_tessellation, M, alpha, beta)
    elif method == 'parallel':
        return radiation_od_matrix_parallel(spatial_tessellation, M, alpha, beta)
    elif method == 'gpu':
        return radiation_od_matrix_gpu(spatial_tessellation, M, alpha, beta)
    else:
        raise ValueError("Method must be one of: 'vectorized', 'numba', 'parallel', 'gpu'")