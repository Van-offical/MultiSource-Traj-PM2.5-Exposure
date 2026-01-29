import pandas as pd
import numpy as np

def validate_aggregation_result(original_file, aggregated_file, original_rows=3000, original_cols=4000, new_rows=90, new_cols=120):
    """
    验证聚合结果的准确性
    
    参数:
    original_file: 原始CSV文件路径
    aggregated_file: 聚合后的CSV文件路径
    original_rows: 原始数据行数
    original_cols: 原始数据列数
    new_rows: 新网格行数
    new_cols: 新网格列数
    """
    
    # 计算聚合比例
    row_ratio = original_rows // new_rows
    col_ratio = original_cols // new_cols
    
    print(f"验证聚合结果:")
    print(f"原始网格大小: {original_rows} x {original_cols}")
    print(f"新网格大小: {new_rows} x {new_cols}")
    print(f"聚合比例: {row_ratio} x {col_ratio}")
    
    # 读取原始数据和聚合数据
    print("正在读取数据...")
    original_df = pd.read_csv(original_file, header=None)
    aggregated_df = pd.read_csv(aggregated_file)
    
    print(f"原始数据形状: {original_df.shape}")
    print(f"聚合数据形状: {aggregated_df.shape}")
    
    # 验证聚合数据的行数是否正确
    expected_rows = new_rows * new_cols
    if len(aggregated_df) != expected_rows:
        print(f"错误: 聚合数据行数不正确。期望 {expected_rows}，实际 {len(aggregated_df)}")
        return False
    
    # 验证列数是否正确
    if len(aggregated_df.columns) != 9:  # grid_id + value_1 to value_8
        print(f"错误: 聚合数据列数不正确。期望 9，实际 {len(aggregated_df.columns)}")
        return False
    
    # 验证几个随机网格单元的聚合结果
    print("正在验证随机网格单元...")
    validation_passed = True
    
    # 测试5个随机网格单元
    np.random.seed(42)  # 固定随机种子以确保结果可重现
    for _ in range(5):
        # 随机选择一个网格单元
        i = np.random.randint(0, new_rows)
        j = np.random.randint(0, new_cols)
        
        # 获取聚合数据中的结果
        grid_id = f"{i+1}_{j+1}"
        aggregated_row = aggregated_df[aggregated_df['grid_id'] == grid_id]
        
        if len(aggregated_row) == 0:
            print(f"错误: 未找到网格单元 {grid_id}")
            validation_passed = False
            continue
            
        # 计算原始数据中对应区域的统计结果
        start_row = i * row_ratio
        end_row = (i + 1) * row_ratio
        start_col = j * col_ratio
        end_col = (j + 1) * col_ratio
        
        sub_data = original_df.iloc[start_row:end_row, start_col:end_col]
        flattened_data = sub_data.values.flatten()
        
        # 统计1-8的出现次数
        unique, counts = np.unique(flattened_data, return_counts=True)
        manual_count = dict(zip(unique, counts))
        
        # 验证每个值的计数是否匹配
        for val in range(1, 9):
            manual_val_count = manual_count.get(val, 0)
            aggregated_val_count = aggregated_row[f'value_{val}'].values[0]
            
            if manual_val_count != aggregated_val_count:
                print(f"错误: 网格单元 {grid_id} 中值 {val} 的计数不匹配。手动计算: {manual_val_count}, 聚合结果: {aggregated_val_count}")
                validation_passed = False
                
        # 验证总计数是否匹配
        manual_total = sum(manual_count.values())
        expected_total = row_ratio * col_ratio
        
        if manual_total != expected_total:
            print(f"错误: 网格单元 {grid_id} 中总计数不匹配。手动计算: {manual_total}, 期望: {expected_total}")
            validation_passed = False
    
    # 验证所有聚合数据的总计数
    total_sum = aggregated_df[['value_1', 'value_2', 'value_3', 'value_4', 'value_5', 'value_6', 'value_7', 'value_8']].sum().sum()
    expected_total_sum = original_rows * original_cols
    
    if total_sum != expected_total_sum:
        print(f"错误: 总计数不匹配。聚合结果总计: {total_sum}, 原始数据总计: {expected_total_sum}")
        validation_passed = False
    else:
        print(f"总计数验证通过: {total_sum}")
    
    if validation_passed:
        print("所有验证通过！聚合结果准确。")
    else:
        print("验证失败！聚合结果存在错误。")
        
    return validation_passed

# 使用示例:
result = validate_aggregation_result(
    r"d:\MyProgram\Python\IDW\improve_ok\data\environmental_similarity\csv\wuhan_2022_step3_realigned.csv",
    r"improve_ok\data\environmental_similarity\grid_data\land_used_90_120.csv"
)