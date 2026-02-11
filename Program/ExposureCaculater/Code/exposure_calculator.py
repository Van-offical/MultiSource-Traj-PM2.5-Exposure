import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import glob


def load_trajectory_data(traj_file_path):
    """
    加载轨迹数据文件
    
    Parameters:
    traj_file_path (str): 轨迹数据文件路径
    
    Returns:
    DataFrame: 包含轨迹数据的DataFrame，每一行代表一个用户，每一列代表一个时间步
    """
    df = pd.read_csv(traj_file_path)
    return df


def load_pm25_data(pm25_folder_path, start_time=None, end_time=None):
    """
    加载指定时间范围内的PM2.5插值结果数据
    
    Parameters:
    pm25_folder_path (str): PM2.5插值结果文件夹路径
    start_time (datetime): 开始时间
    end_time (datetime): 结束时间
    
    Returns:
    dict: 时间戳作为键，对应的PM2.5数据矩阵作为值
    """
    # 获取所有PM2.5数据文件
    pm25_files = glob.glob(os.path.join(pm25_folder_path, "*_kriging.csv"))
    
    pm25_data = {}
    
    for file_path in pm25_files:
        # 从文件名解析时间
        filename = os.path.basename(file_path)
        time_str = filename.split('_kriging.csv')[0]
        time_obj = datetime.strptime(time_str, '%Y-%m-%d_%H-%M-%S')
        
        # 如果指定了时间范围，则检查是否在此范围内
        if start_time is not None and end_time is not None:
            if time_obj < start_time or time_obj > end_time:
                continue
        elif start_time is not None:
            # 只指定了开始时间
            if time_obj < start_time:
                continue
        elif end_time is not None:
            # 只指定了结束时间
            if time_obj > end_time:
                continue
        
        # 读取PM2.5数据矩阵
        pm25_matrix = pd.read_csv(file_path, header=None).values
        
        # 确保矩阵大小为90x120
        if pm25_matrix.shape != (90, 120):
            print(f"警告: {file_path} 的矩阵尺寸不是90x120，实际为 {pm25_matrix.shape}")
        
        pm25_data[time_obj] = pm25_matrix
    
    return pm25_data


def parse_location(location_str):
    """
    解析位置字符串，返回行和列索引
    
    Parameters:
    location_str (str): 位置字符串，格式为 "row_col"
    
    Returns:
    tuple: (row, col) 行列索引
    """
    parts = str(location_str).split('_')
    if len(parts) == 2:
        row = int(parts[0])
        col = int(parts[1])
        return row, col
    else:
        # 如果格式不正确，返回默认值
        return 0, 0


def calculate_exposure(traj_file_path, pm25_folder_path, start_time=None, end_time=None):
    """
    计算用户的PM2.5暴露情况
    
    Parameters:
    traj_file_path (str): 轨迹数据文件路径
    pm25_folder_path (str): PM2.5插值结果文件夹路径
    start_time (datetime): 开始时间
    end_time (datetime): 结束时间
    
    Returns:
    DataFrame: 包含每个用户每小时暴露情况的DataFrame
               列包括用户ID以及168小时的PM2.5暴露值
    """
    # 加载轨迹数据
    traj_df = load_trajectory_data(traj_file_path)
    
    # 加载PM2.5数据
    pm25_data = load_pm25_data(pm25_folder_path, start_time, end_time)
    
    # 如果没有指定时间范围，使用所有可用的时间点
    if start_time is None and end_time is None:
        time_points = sorted(pm25_data.keys())
    else:
        time_points = sorted([t for t in pm25_data.keys() if 
                              (start_time is None or t >= start_time) and 
                              (end_time is None or t <= end_time)])
    
    # 确保我们有足够的时间点
    if len(time_points) < traj_df.shape[1]:
        raise ValueError(f"时间点数量({len(time_points)})少于轨迹数据列数({traj_df.shape[1]})")
    
    # 创建结果DataFrame
    exposure_data = []
    
    for user_idx in range(len(traj_df)):
        user_exposures = [f"user_{user_idx}"]  # 用户ID
        
        for hour_idx in range(traj_df.shape[1]):
            # 获取用户在当前小时的位置
            location_str = traj_df.iloc[user_idx, hour_idx]
            
            # 解析位置
            row, col = parse_location(location_str)
            
            # 检查行列索引是否有效
            if row >= 90 or col >= 120 or row < 0 or col < 0:
                print(f"警告: 用户 {user_idx} 在第 {hour_idx} 小时的位置 ({row}, {col}) 超出有效范围")
                exposure_value = np.nan
            else:
                # 获取对应时间点的PM2.5数据
                time_point = time_points[hour_idx]
                
                # 获取PM2.5浓度值
                pm25_matrix = pm25_data[time_point]
                exposure_value = pm25_matrix[row, col]
            
            user_exposures.append(exposure_value)
        
        exposure_data.append(user_exposures)
    
    # 创建列名
    columns = ['user_id'] + [f'hour_{i}' for i in range(traj_df.shape[1])]
    
    # 创建DataFrame
    exposure_df = pd.DataFrame(exposure_data, columns=columns)
    
    return exposure_df


def calculate_exposure_with_time_mapping(traj_file_path, pm25_folder_path, start_datetime=None, end_datetime=None):
    """
    使用时间映射计算用户的PM2.5暴露情况
    
    Parameters:
    traj_file_path (str): 轨迹数据文件路径
    pm25_folder_path (str): PM2.5插值结果文件夹路径
    start_datetime (datetime): 开始时间，默认为None
    end_datetime (datetime): 结束时间，默认为None
    
    Returns:
    DataFrame: 包含每个用户每小时暴露情况的DataFrame
    """
    # 加载轨迹数据
    traj_df = load_trajectory_data(traj_file_path)
    
    # 加载指定时间范围内的PM2.5数据
    pm25_data = load_pm25_data(pm25_folder_path, start_datetime, end_datetime)
    
    # 获取排序后的时间点列表
    all_time_points = sorted(pm25_data.keys())
    # 检查数据是否足够
    if len(all_time_points) != traj_df.shape[1]:
        raise ValueError(f"时间点数量({len(all_time_points)})与轨迹数据列数({traj_df.shape[1]})不一致")
    
    # 如果提供了起始时间，则基于此时间进行映射
    if start_datetime:
        # 假设轨迹数据是连续的168小时
        # 创建从start_datetime开始的时间映射
        required_time_points = []
        for i in range(traj_df.shape[1]):  # 168小时
            time_point = start_datetime + timedelta(hours=i)
            # 如果设置了结束时间且当前时间点超过结束时间，则停止添加
            if end_datetime and time_point > end_datetime:
                break
            required_time_points.append(time_point)
        
        # 检查是否有足够的数据
        available_times = set(all_time_points)
        missing_times = []
        for req_time in required_time_points:
            if req_time not in available_times:
                missing_times.append(req_time)
        
        if missing_times:
            print(f"警告: 缺少以下时间点的数据: {missing_times[:10]}...")  # 只显示前10个缺失时间点
            raise ValueError(f"缺少 {len(missing_times)} 个时间点的数据")
        
        # 创建时间映射
        time_to_matrix = {}
        for req_time in required_time_points:
            if req_time in pm25_data:
                time_to_matrix[req_time] = pm25_data[req_time]
            else:
                # 如果缺少特定时间点的数据，使用最近的数据
                closest_time = min(all_time_points, key=lambda x: abs(x - req_time))
                time_to_matrix[req_time] = pm25_data[closest_time]
                print(f"使用 {closest_time} 的数据替代 {req_time}")
    else:
        # 如果没有提供起始时间，直接使用现有数据的时间点
        required_time_points = all_time_points[:traj_df.shape[1]]  # 取前168个时间点
        time_to_matrix = {t: pm25_data[t] for t in required_time_points}
    
    # 创建结果DataFrame
    exposure_data = []
    
    for user_idx in range(len(traj_df)):
        user_exposures = [f"user_{user_idx}"]  # 用户ID
        
        for hour_idx in range(len(required_time_points)):  # 使用实际的时间点数量
            # 获取用户在当前小时的位置
            location_str = traj_df.iloc[user_idx, hour_idx]
            
            # 解析位置
            row, col = parse_location(location_str)
            
            # 检查行列索引是否有效
            if row > 90 or col > 120 or row <= 0 or col <= 0:
                print(f"警告: 用户 {user_idx} 在第 {hour_idx} 小时的位置 ({row}, {col}) 超出有效范围")
                exposure_value = np.nan
            else:
                # 获取对应时间点
                time_point = required_time_points[hour_idx]
                
                # 获取PM2.5浓度值
                pm25_matrix = time_to_matrix[time_point]
                exposure_value = pm25_matrix[row - 1, col - 1]
            
            user_exposures.append(exposure_value)
        
        exposure_data.append(user_exposures)
    
    # 创建列名，只使用实际的时间点数量
    columns = ['user_id'] + [f'hour_{i}' for i in range(len(required_time_points))]
    
    # 创建DataFrame
    exposure_df = pd.DataFrame(exposure_data, columns=columns)
    
    return exposure_df


# 示例使用
if __name__ == "__main__":
    # 设置文件路径
    traj_file_path = r"..\..\TrajGenerator\Result\synthetic_trajectories_(1)_row_col.csv"
    pm25_folder_path = r"..\..\Spatial_Interpolator\improve_ok\Result\batch_kriging_results"
    
    # 计算暴露
    
    # 或者使用时间映射
    start_time = datetime(2025, 4, 13, 0, 0, 0)  # 示例开始时间
    end_time = datetime(2025, 4, 19, 23, 0, 0)  # 示例结束时间

    exposure_df = calculate_exposure_with_time_mapping(traj_file_path, pm25_folder_path, start_time, end_time)
    
    print("暴露计算器模块已加载")