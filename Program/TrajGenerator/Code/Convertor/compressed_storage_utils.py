"""
多种压缩存储方案，用于减小numpy数组的存储空间
"""

import numpy as np
import pickle
import gzip
import bz2
import lzma
from scipy.sparse import csr_matrix, coo_matrix
import h5py
import os
from typing import Union, Tuple


def save_compressed_npy(data: np.ndarray, filename: str, method: str = 'gzip', precision: str = 'float32') -> str:
    """
    使用不同方法压缩保存numpy数组
    
    Parameters:
    - data: 要保存的numpy数组
    - filename: 文件名（不需要扩展名）
    - method: 压缩方法 ('gzip', 'bz2', 'lzma', 'pickle', 'sparse', 'hdf5', 'float16')
    - precision: 数据精度 ('float64', 'float32', 'float16')
    
    Returns:
    - 保存的文件路径
    """
    
    # 根据精度要求转换数据
    if precision == 'float16':
        data = data.astype(np.float16)
    elif precision == 'float32':
        data = data.astype(np.float32)
    # float64保持不变
    
    if method == 'gzip':
        compressed_filename = f"{filename}.npy.gz"
        with gzip.GzipFile(compressed_filename, 'w') as f:
            np.save(f, data)
        return compressed_filename
    
    elif method == 'bz2':
        compressed_filename = f"{filename}.npy.bz2"
        with bz2.BZ2File(compressed_filename, 'w') as f:
            np.save(f, data)
        return compressed_filename
    
    elif method == 'lzma':
        compressed_filename = f"{filename}.npy.xz"
        with lzma.LZMAFile(compressed_filename, 'w') as f:
            np.save(f, data)
        return compressed_filename
    
    elif method == 'pickle':
        compressed_filename = f"{filename}.pkl.gz"
        with gzip.GzipFile(compressed_filename, 'w') as f:
            pickle.dump(data, f)
        return compressed_filename
    
    elif method == 'sparse':
        # 如果矩阵是稀疏的，转换为稀疏格式
        sparse_filename = f"{filename}.npz"
        # 转换为CSR稀疏矩阵（适用于稀疏矩阵）
        sparse_matrix = csr_matrix(data)
        np.savez_compressed(sparse_filename, data=sparse_matrix.data, 
                           indices=sparse_matrix.indices, indptr=sparse_matrix.indptr,
                           shape=sparse_matrix.shape)
        return sparse_filename
    
    elif method == 'hdf5':
        hdf5_filename = f"{filename}.h5"
        with h5py.File(hdf5_filename, 'w') as f:
            f.create_dataset("matrix", data=data, compression='gzip', compression_opts=9)
        return hdf5_filename
    
    else:
        # 默认使用numpy的压缩保存
        compressed_filename = f"{filename}.npz"
        np.savez_compressed(compressed_filename, data=data)
        return compressed_filename


def load_compressed_npy(filename: str, method: str = 'auto') -> np.ndarray:
    """
    加载压缩的numpy数组
    
    Parameters:
    - filename: 压缩文件的完整路径
    - method: 解压方法 ('auto', 'gzip', 'bz2', 'lzma', 'pickle', 'sparse', 'hdf5')
    
    Returns:
    - 解压后的numpy数组
    """
    
    if method == 'auto':
        if filename.endswith('.npy.gz'):
            method = 'gzip'
        elif filename.endswith('.npy.bz2'):
            method = 'bz2'
        elif filename.endswith('.npy.xz'):
            method = 'lzma'
        elif filename.endswith('.pkl.gz'):
            method = 'pickle'
        elif filename.endswith('.npz'):
            method = 'npz'
        elif filename.endswith('.h5'):
            method = 'hdf5'
        else:
            method = 'npz'
    
    if method == 'gzip':
        with gzip.GzipFile(filename, 'r') as f:
            return np.load(f)
    
    elif method == 'bz2':
        with bz2.BZ2File(filename, 'r') as f:
            return np.load(f)
    
    elif method == 'lzma':
        with lzma.LZMAFile(filename, 'r') as f:
            return np.load(f)
    
    elif method == 'pickle':
        with gzip.GzipFile(filename, 'r') as f:
            return pickle.load(f)
    
    elif method == 'sparse':
        # 加载稀疏矩阵
        data = np.load(filename)
        sparse_matrix = csr_matrix((data['data'], data['indices'], data['indptr']), 
                                  shape=data['shape'])
        return sparse_matrix.toarray()
    
    elif method == 'hdf5':
        with h5py.File(filename, 'r') as f:
            return f['matrix'][:]
    
    elif method == 'npz':
        data = np.load(filename)
        return data['data']
    
    else:
        raise ValueError(f"Unsupported method: {method}")


def analyze_compression_ratio(original_data: np.ndarray, methods: list = None) -> dict:
    """
    分析不同压缩方法的压缩效果
    
    Parameters:
    - original_data: 原始数据
    - methods: 要测试的压缩方法列表
    
    Returns:
    - 包含各方法压缩比和文件大小的字典
    """
    if methods is None:
        methods = ['gzip', 'bz2', 'lzma', 'pickle', 'npz', 'hdf5', 'float16', 'float32']
    
    results = {}
    temp_filename = "_temp_analysis"
    
    # 原始文件大小
    original_size = original_data.nbytes
    results['original'] = {
        'size_bytes': original_size,
        'compression_ratio': 1.0,
        'method': 'uncompressed'
    }
    
    for method in methods:
        try:
            # 保存压缩文件
            comp_filename = save_compressed_npy(original_data, temp_filename, method=method)
            comp_size = os.path.getsize(comp_filename)
            
            # 计算压缩比
            ratio = original_size / comp_size if comp_size > 0 else float('inf')
            
            results[method] = {
                'size_bytes': comp_size,
                'compression_ratio': ratio,
                'file_path': comp_filename
            }
            
            # 清理临时文件
            os.remove(comp_filename)
            
        except Exception as e:
            results[method] = {
                'error': str(e),
                'size_bytes': 0,
                'compression_ratio': 0
            }
    
    return results


def save_matrices_efficiently(work_matrix: np.ndarray, other_matrix: np.ndarray, 
                             date_part: str, compression_method: str = 'npz', 
                             precision: str = 'float32') -> Tuple[str, str]:
    """
    高效保存矩阵的函数
    
    Parameters:
    - work_matrix: 工作矩阵
    - other_matrix: 其他矩阵
    - date_part: 日期部分，用于文件名
    - compression_method: 压缩方法
    - precision: 数据精度
    
    Returns:
    - 保存的两个文件路径
    """
    print(f"原始矩阵形状: work_matrix={work_matrix.shape}, other_matrix={other_matrix.shape}")
    print(f"原始矩阵大小: work_matrix={work_matrix.nbytes/1024/1024:.2f}MB, other_matrix={other_matrix.nbytes/1024/1024:.2f}MB")
    
    # 保存压缩的工作矩阵
    work_file = save_compressed_npy(
        work_matrix, 
        f"work_matrix_{date_part}", 
        method=compression_method,
        precision=precision
    )
    
    # 保存压缩的其他矩阵
    other_file = save_compressed_npy(
        other_matrix, 
        f"other_matrix_{date_part}", 
        method=compression_method,
        precision=precision
    )
    
    print(f"压缩后文件大小: {os.path.getsize(work_file)/1024/1024:.2f}MB, {os.path.getsize(other_file)/1024/1024:.2f}MB")
    print(f"保存的文件: {work_file}, {other_file}")
    
    return work_file, other_file


# 示例用法
if __name__ == "__main__":
    # 示例：创建测试矩阵
    test_matrix = np.random.rand(1000, 1000).astype(np.float64)
    
    print("分析不同压缩方法的效果:")
    analysis_results = analyze_compression_ratio(test_matrix)
    
    for method, stats in analysis_results.items():
        if 'compression_ratio' in stats:
            print(f"{method}: 压缩比 {stats['compression_ratio']:.2f}, "
                  f"文件大小 {stats['size_bytes']/1024/1024:.2f} MB")
    
    # 保存示例
    work_file, other_file = save_matrices_efficiently(
        test_matrix, test_matrix*0.8, "test_date", 
        compression_method='npz', precision='float32'
    )
    
    print(f"保存的文件: {work_file}, {other_file}")
    
    # 加载示例
    loaded_work = load_compressed_npy(work_file)
    print(f"加载的矩阵形状: {loaded_work.shape}")