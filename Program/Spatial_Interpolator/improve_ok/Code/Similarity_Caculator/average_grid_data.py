import pandas as pd
import numpy as np
import os
from collections import Counter

def aggregate_grid_data(input_file, output_file, original_rows=3000, original_cols=4000, new_rows=90, new_cols=120):
    """
    将大网格数据聚合为小网格数据，统计每个小网格平均值
    
    参数:
    input_file: 输入CSV文件路径
    output_file: 输出CSV文件路径
    original_rows: 原始数据行数 (默认3000)
    original_cols: 原始数据列数 (默认4000)
    new_rows: 新网格行数 (默认90)
    new_cols: 新网格列数 (默认120)
    """
    
    # 计算每个新网格单元包含多少原始网格单元
    row_ratio = original_rows // new_rows  # 每个新行包含的原始行数
    col_ratio = original_cols // new_cols  # 每个新列包含的原始列数
    
    print(f"原始网格大小: {original_rows} x {original_cols}")
    print(f"新网格大小: {new_rows} x {new_cols}")
    print(f"聚合比例: {row_ratio} x {col_ratio}")
    
    # 读取数据
    print("正在读取数据...")
    df = pd.read_csv(input_file, header=None)
    print(f"数据形状: {df.shape}")
    
    # 创建结果列表
    results = []
    
    # 遍历新网格的每个单元
    for i in range(new_rows):
        for j in range(new_cols):
            # 计算在原始网格中的范围
            start_row = i * row_ratio
            end_row = (i + 1) * row_ratio
            start_col = j * col_ratio
            end_col = (j + 1) * col_ratio
            
            # 提取子区域数据
            sub_data = df.iloc[start_row:end_row, start_col:end_col]

            # 填充缺失值为0
            sub_data = sub_data.fillna(0)
            # 将小于0的值设为0
            sub_data = sub_data.applymap(lambda x: max(0, x))
            
            # 展平数据
            flattened_data = sub_data.values.flatten()
            
            # 计算平均值
            avg_value = np.mean(flattened_data)
            
            # 创建结果行，ID格式为"x_y"
            row_data = [f"{i+1}_{j+1}"]
            
            # 添加平均值
            row_data.append(avg_value)
            
            results.append(row_data)
            
            # 显示进度
            if (i * new_cols + j + 1) % 1000 == 0:
                print(f"已处理 {i * new_cols + j + 1}/{new_rows * new_cols} 个网格单元")
    
    # 创建结果DataFrame
    columns = ['grid_id', 'road_density_value']
    result_df = pd.DataFrame(results, columns=columns)
    
    # 保存结果
    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到: {output_file}")
    print(f"结果形状: {result_df.shape}")

if __name__ == "__main__":
    # 设置输入和输出路径
    input_file = r"improve_ok\data\environmental_similarity\csv\road_density_clipped_realigned.csv"
    output_file = r"improve_ok\data\environmental_similarity\grid_data\road_density_90_120.csv"
    
    # 执行聚合
    aggregate_grid_data(input_file, output_file)