import os
import pandas as pd
import numpy as np
import glob

def clean_data_file(file_path):
    """
    清洗单个数据文件
    """
    print(f"正在处理文件: {file_path}")
    
    # 读取CSV文件
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"  文件读取成功，数据形状: {df.shape}")
    except Exception as e:
        print(f"  文件读取失败: {e}")
        return False
    
    # 保存原始列名
    original_columns = df.columns.tolist()
    
    # 识别数值列和非数值列
    numeric_columns = []
    non_numeric_columns = []
    
    # 第一列通常是日期，第二列是站点名称，我们保留这两列
    date_column = df.columns[0] if len(df.columns) > 0 else None
    station_column = df.columns[1] if len(df.columns) > 1 else None
    
    print(f"  日期列: {date_column}")
    print(f"  站点列: {station_column}")
    
    # 处理每一列的数据
    for col in df.columns:
        # 跳过日期列和站点列，它们应该是非数值列
        if col == date_column or col == station_column:
            non_numeric_columns.append(col)
            continue
        
        # 将数据转换为字符串进行检查
        original_series = df[col].astype(str)
        
        # 检查并替换特殊字符
        # 替换单独的"-"为NaN
        df[col] = df[col].replace('-', np.nan)
        # 替换其他可能的缺失值表示法
        df[col] = df[col].replace('', np.nan)
        
        # 尝试转换为数值类型
        try:
            # 先尝试直接转换
            df[col] = pd.to_numeric(df[col], errors='raise')
            numeric_columns.append(col)
        except (ValueError, TypeError):
            # 如果直接转换失败，先替换特殊字符再尝试
            series_cleaned = original_series.replace(['-', '', 'None', 'null', 'NULL', 'N/A'], np.nan)
            
            # 尝试转换为数值
            try:
                df[col] = pd.to_numeric(series_cleaned, errors='coerce')
                numeric_columns.append(col)
                print(f"  列 '{col}' 已转换为数值列")
            except:
                non_numeric_columns.append(col)
                print(f"  列 '{col}' 保持为非数值列")
    
    print(f"  数值列数量: {len(numeric_columns)}")
    print(f"  非数值列数量: {len(non_numeric_columns)}")
    
    # 对数值列进行进一步处理
    for col in numeric_columns:
        if col in [date_column, station_column]:
            continue
            
        # 确保列为数值类型
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 检查是否有无效值（如无穷大）
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    
    # 显示处理前后的缺失值情况
    print(f"  处理前缺失值总数: {df.isnull().sum().sum()}")
    
    # 对数值列进行缺失值填充
    for col in numeric_columns:
        if col in [date_column, station_column]:
            continue
            
        # 使用线性插值填充数值列的缺失值
        df[col] = df[col].interpolate(method='linear')
        # 如果仍有缺失值，使用前向填充和后向填充
        df[col] = df[col].ffill().bfill()
    
    print(f"  处理后缺失值总数: {df.isnull().sum().sum()}")
    
    # 保存回原文件
    try:
        df.to_csv(file_path, index=False, encoding='utf-8')
        print(f"  文件已保存: {file_path}")
        return True
    except Exception as e:
        print(f"  文件保存失败: {e}")
        return False

def main():
    """
    主函数：遍历所有数据文件并进行清洗
    """
    # 设置数据目录路径
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    
    print(f"数据目录: {data_dir}")
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        print("未找到任何CSV文件")
        return
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    # 处理每个文件
    success_count = 0
    for file_path in csv_files:
        if clean_data_file(file_path):
            success_count += 1
    
    print(f"\n处理完成: {success_count}/{len(csv_files)} 个文件处理成功")

if __name__ == "__main__":
    main()