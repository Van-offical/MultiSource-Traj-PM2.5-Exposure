import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from similar_analysis import get_similarity_between_two

def calculate_all_grid_pairs_similarity(input_csv_path, output_dir, weights=None, batch_size=1000):
    """
    分批计算所有网格对的相似度
    
    Parameters:
    - input_csv_path: 输入CSV路径，包含网格环境数据
    - output_dir: 输出目录，用于保存结果
    - weights: 权重字典，包含'land_use'和'environment'的权重
    - batch_size: 每次处理的网格对数量
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载网格ID列表
    df = pd.read_csv(input_csv_path)
    grid_ids = df['grid_id'].tolist()
    n_grids = len(grid_ids)
    
    print(f"总共 {n_grids} 个网格，需要计算 C({n_grids}, 2) = {n_grids*(n_grids-1)//2} 个网格对的相似度")
    
    # 计算所有网格对的相似度
    results = []
    
    # 计算总的网格对数量
    total_pairs = n_grids * (n_grids - 1) // 2
    
    # 创建输出文件
    output_file_path = os.path.join(output_dir, "all_grid_similarity_pairs.csv")
    
    # 使用分批处理
    batch_results = []
    
    # 使用嵌套循环计算所有网格对的相似度
    with tqdm(total=total_pairs, desc="计算网格对相似度") as pbar:
        for i in range(n_grids):
            for j in range(i + 1, n_grids):  # 避免重复计算和自我比较
                try:
                    result = get_similarity_between_two(
                        input_csv_path, 
                        grid_ids[i], 
                        grid_ids[j], 
                        weights=weights
                    )
                    
                    batch_results.append(result)
                    
                    # 当批次达到指定大小时，写入部分结果
                    if len(batch_results) >= batch_size:
                        # 将批次结果写入CSV文件（追加模式）
                        temp_df = pd.DataFrame(batch_results)
                        
                        # 如果文件不存在，写入带header的完整数据；否则只写入不带header的数据
                        if not os.path.exists(output_file_path):
                            temp_df.to_csv(output_file_path, index=False)
                        else:
                            temp_df.to_csv(output_file_path, mode='a', header=False, index=False)
                        
                        # 清空批次结果
                        batch_results = []
                    
                except Exception as e:
                    print(f"计算网格 {grid_ids[i]} 和 {grid_ids[j]} 相似度时出错: {e}")
                
                pbar.update(1)
    
    # 写入最后一批结果
    if batch_results:
        temp_df = pd.DataFrame(batch_results)
        if not os.path.exists(output_file_path):
            temp_df.to_csv(output_file_path, index=False)
        else:
            temp_df.to_csv(output_file_path, mode='a', header=False, index=False)
    
    print(f"所有网格对相似度计算完成！")
    print(f"结果已保存至: {output_file_path}")
    
    # 读取并显示部分统计信息
    try:
        partial_df = pd.read_csv(output_file_path, nrows=1000)  # 只读取前1000行用于统计
        print(f"前1000个网格对相似度统计信息:")
        print(f"  土地利用相似度 - 最小值: {partial_df['land_use_similarity'].min():.4f}, 最大值: {partial_df['land_use_similarity'].max():.4f}, 平均值: {partial_df['land_use_similarity'].mean():.4f}")
        print(f"  环境相似度 - 最小值: {partial_df['environment_similarity'].min():.4f}, 最大值: {partial_df['environment_similarity'].max():.4f}, 平均值: {partial_df['environment_similarity'].mean():.4f}")
        print(f"  总相似度 - 最小值: {partial_df['total_similarity'].min():.4f}, 最大值: {partial_df['total_similarity'].max():.4f}, 平均值: {partial_df['total_similarity'].mean():.4f}")
    except Exception as e:
        print(f"读取结果文件时出错: {e}")
    
    return output_file_path

def calculate_small_subset_matrix(input_csv_path, output_dir, subset_size=50, weights=None):
    """
    计算一个小子集的完整相似度矩阵，用于验证算法
    
    Parameters:
    - input_csv_path: 输入CSV路径
    - output_dir: 输出目录
    - subset_size: 子集大小
    - weights: 权重字典
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载网格ID列表
    df = pd.read_csv(input_csv_path)
    grid_ids = df['grid_id'].tolist()
    n_grids = min(subset_size, len(grid_ids))
    grid_ids = grid_ids[:n_grids]
    
    print(f"计算 {n_grids} 个网格的完整相似度矩阵...")
    
    # 初始化相似度矩阵
    similarity_matrix = np.zeros((n_grids, n_grids))
    
    # 计算相似度矩阵
    total_comparisons = n_grids * (n_grids + 1) // 2  # 上三角矩阵
    pbar = tqdm(total=total_comparisons, desc="计算相似度矩阵")
    
    for i in range(n_grids):
        for j in range(i, n_grids):  # 只计算上三角矩阵
            try:
                result = get_similarity_between_two(input_csv_path, grid_ids[i], grid_ids[j], weights=weights)
                similarity_value = result['total_similarity']
                
                # 填充对称位置
                similarity_matrix[i, j] = similarity_value
                similarity_matrix[j, i] = similarity_value
                
            except Exception as e:
                print(f"计算网格 {grid_ids[i]} 和 {grid_ids[j]} 相似度时出错: {e}")
                similarity_matrix[i, j] = 0.0
                similarity_matrix[j, i] = 0.0
            
            pbar.update(1)
    
    pbar.close()
    
    # 创建DataFrame
    similarity_df = pd.DataFrame(similarity_matrix, index=grid_ids, columns=grid_ids)
    
    # 保存矩阵
    matrix_file_path = os.path.join(output_dir, f"similarity_matrix_{n_grids}x{n_grids}.csv")
    similarity_df.to_csv(matrix_file_path)
    
    print(f"子集相似度矩阵已保存至: {matrix_file_path}")
    
    return similarity_df

def main():
    """主函数"""
    # 定义输入和输出路径
    input_csv_path = r"..\..\Data\environmental_similarity\grid_environmental_data.csv"
    output_dir = r"..\..\Result\environmental_similarity_matrix"
    
    # 可选：定义权重
    weights = {'land_use': 0.6, 'environment': 0.4}
    
    print("开始计算网格环境相似度...")
    print(f"输入文件: {input_csv_path}")
    print(f"输出目录: {output_dir}")
    
    print("\n由于网格数量庞大(10800)，计算所有网格对的相似度需要很长时间。")
    print("请选择计算模式:")
    print("1. 计算一个小子集的完整相似度矩阵 (推荐用于验证)")
    print("2. 计算所有网格对的相似度 (需要很长时间和大量磁盘空间)")
    
    choice = input("请选择模式 (1 或 2): ").strip()
    
    if choice == "1":
        # 计算小规模矩阵
        print("\n计算小规模相似度矩阵...")
        subset_size = int(input("请输入子集大小 (默认50): ") or "50")
        similarity_matrix_df = calculate_small_subset_matrix(
            input_csv_path, output_dir, subset_size=subset_size, weights=weights
        )
        print("小规模矩阵计算完成！")
    else:
        # 计算所有网格对的相似度
        print("\n计算所有网格对的相似度...")
        print("注意：这将需要很长时间和大量磁盘空间！")
        confirm = input("是否确认继续？(y/N): ")
        if confirm.lower() == 'y':
            output_path = calculate_all_grid_pairs_similarity(
                input_csv_path, output_dir, weights=weights, batch_size=1000
            )
            print("所有网格对相似度计算完成！")
        else:
            print("操作已取消。")

if __name__ == "__main__":
    main()