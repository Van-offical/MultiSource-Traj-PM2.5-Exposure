import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import glob


def load_trajectory_data(traj_file_path):
    df = pd.read_csv(traj_file_path)
    return df


def load_pm25_data(pm25_folder_path, start_time=None, end_time=None):
    pm25_files = glob.glob(os.path.join(pm25_folder_path, "*.csv"))
    pm25_data = {}
    
    for file_path in pm25_files:
        filename = os.path.basename(file_path)
        time_str = None
        if filename.endswith('_idw.csv'):
            time_str = filename[:-8]  # 去掉 '_idw.csv'
        elif filename.endswith('_kriging.csv'):
            time_str = filename[:-12]  # 去掉 '_kriging.csv'
        else:
            continue  # 跳过不符合命名规则的文件
        
        try:
            time_obj = datetime.strptime(time_str, '%Y-%m-%d_%H-%M-%S')
        except ValueError:
            continue  # 解析失败则跳过
        
        if start_time is not None and time_obj < start_time:
            continue
        if end_time is not None and time_obj > end_time:
            continue
        
        pm25_matrix = pd.read_csv(file_path, header=None).values
        if pm25_matrix.shape != (90, 120):
            print(f"警告: {file_path} 的矩阵尺寸不是90x120，实际为 {pm25_matrix.shape}")
        pm25_data[time_obj] = pm25_matrix
    
    return pm25_data


def preprocess_trajectory_to_indices(traj_df):
    """
    将轨迹DataFrame（字符串格式 'row_col'）转换为两个整数矩阵（0-based索引）
    假设输入是 1-based（如 '1_1' 表示 [0,0]）
    """
    N, T = traj_df.shape
    flat_str = traj_df.values.astype(str).flatten()
    
    # 初始化行和列数组
    rows = np.zeros(flat_str.shape, dtype=np.int32)
    cols = np.zeros(flat_str.shape, dtype=np.int32)
    
    # 向量化分割字符串
    for i, s in enumerate(flat_str):
        parts = s.split('_')
        if len(parts) == 2:
            try:
                r = int(parts[0])
                c = int(parts[1])
                rows[i] = r - 1  # 转为 0-based
                cols[i] = c - 1
            except ValueError:
                rows[i] = -1
                cols[i] = -1
        else:
            rows[i] = -1
            cols[i] = -1

    rows = rows.reshape(N, T)
    cols = cols.reshape(N, T)
    return rows, cols


def calculate_exposure_vectorized(traj_file_path, pm25_folder_path, start_datetime=None, end_datetime=None):
    """
    向量化加速版：计算用户PM2.5暴露
    """
    # 加载数据
    traj_df = load_trajectory_data(traj_file_path)
    pm25_data = load_pm25_data(pm25_folder_path, start_datetime, end_datetime)
    
    all_time_points = sorted(pm25_data.keys())
    
    # 构建所需时间点列表
    if start_datetime is not None:
        required_time_points = []
        current = start_datetime
        for _ in range(traj_df.shape[1]):
            if end_datetime is not None and current > end_datetime:
                break
            required_time_points.append(current)
            current += timedelta(hours=1)
    else:
        required_time_points = all_time_points[:traj_df.shape[1]]
    
    if len(required_time_points) != traj_df.shape[1]:
        raise ValueError(f"所需时间点数量 ({len(required_time_points)}) 与轨迹列数 ({traj_df.shape[1]}) 不匹配")
    
    # 预处理轨迹为 0-based 整数索引矩阵
    rows, cols = preprocess_trajectory_to_indices(traj_df)  # 已经减1了！
    N, T = rows.shape
    
    # 初始化暴露矩阵
    exposure_matrix = np.full((N, T), np.nan, dtype=np.float32)
    
    # 对每个时间步批量处理
    for t, time_point in enumerate(required_time_points):
        # 获取对应时间的PM2.5矩阵（若缺失则找最近）
        if time_point in pm25_data:
            pm25_mat = pm25_data[time_point]
        else:
            # 找最近的时间点（使用所有可用时间点）
            closest = min(all_time_points, key=lambda x: abs(x - time_point))
            pm25_mat = pm25_data[closest]
            print(f"警告: 使用 {closest} 的数据替代缺失时间 {time_point}")
        
        # 当前时间步所有用户的行列索引
        r_t = rows[:, t]
        c_t = cols[:, t]
        
        # 创建有效掩码：确保在 [0, 89] 和 [0, 119] 范围内
        valid_mask = (
            (r_t >= 0) & (r_t < 90) &
            (c_t >= 0) & (c_t < 120)
        )
        
        # 向量化提取PM2.5值
        exposure_matrix[valid_mask, t] = pm25_mat[r_t[valid_mask], c_t[valid_mask]]
        
        # 可选：报告无效位置（调试用，正式运行可注释）
        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            print(f"时间步 {t}: {invalid_count} 个位置超出范围")
    
    # 构建结果DataFrame
    user_ids = [f"user_{i}" for i in range(N)]
    columns = ['user_id'] + [f'hour_{i}' for i in range(T)]
    exposure_df = pd.DataFrame(
        np.column_stack([user_ids, exposure_matrix]),
        columns=columns
    )
    
    return exposure_df