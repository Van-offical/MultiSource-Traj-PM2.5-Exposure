import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

# 定义路径（使用绝对路径）
BASE_DIR = 'D:/MyProgram/Python/IDW'
AIR_DATA_DIR = os.path.join(BASE_DIR, 'idw_data/air')
WEATHER_DATA_DIR = os.path.join(BASE_DIR, 'idw_data/weather')
STATION_INFO_DIR = os.path.join(BASE_DIR, 'idw_data/station_info')
OUTPUT_DIR = os.path.join(BASE_DIR, 'predict/data')

def load_station_info():
    """加载站点信息"""
    # 加载空气质量站点信息
    air_stations_path = os.path.join(STATION_INFO_DIR, 'station_lng_lat_with_grid.csv')
    weather_stations_path = os.path.join(STATION_INFO_DIR, 'weather_station_info.csv')
    
    print(f"Loading air stations from: {air_stations_path}")
    print(f"Loading weather stations from: {weather_stations_path}")
    
    air_stations = pd.read_csv(air_stations_path, encoding='utf-8')
    # 加载天气站点信息
    weather_stations = pd.read_csv(weather_stations_path, encoding='utf-8')
    
    return air_stations, weather_stations

def find_nearest_weather_stations(air_stations, weather_stations, k=1):
    """为每个空气质量站点找到最近的k个天气站点"""
    # 提取坐标
    air_coords = air_stations[['sta_lng', 'sta_lat']].values
    weather_coords = weather_stations[['经度', '纬度']].values
    
    # 计算距离矩阵
    distances = cdist(air_coords, weather_coords, metric='euclidean')
    
    # 找到每个空气质量站点最近的k个天气站点
    nearest_stations = {}
    for i, station in air_stations.iterrows():
        # 获取距离排序的索引
        sorted_indices = np.argsort(distances[i])
        nearest_k = sorted_indices[:k]
        
        # 保存最近的k个天气站点信息
        nearest_stations[station['station_name']] = [
            {
                'station_id': weather_stations.iloc[idx]['站点编号'],
                'station_name': weather_stations.iloc[idx]['站点名称'],
                'distance': distances[i][idx],
                'lng': weather_stations.iloc[idx]['经度'],
                'lat': weather_stations.iloc[idx]['纬度']
            }
            for idx in nearest_k
        ]
    
    return nearest_stations

def load_weather_data(weather_station_ids):
    """加载指定天气站点的数据"""
    weather_data_dict = {}
    
    for station_id in weather_station_ids:
        file_path = os.path.join(WEATHER_DATA_DIR, f'{station_id}_weather_data_daily.csv')
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # 重命名列，去除空格和特殊字符
            df.columns = [col.strip().replace(' ', '_').replace('(', '_').replace(')', '').replace('%', 'percent') for col in df.columns]
            weather_data_dict[station_id] = df
            print(f"Loaded weather data for station {station_id}, shape: {df.shape}")
        else:
            print(f"Weather data file not found: {file_path}")
    
    return weather_data_dict

def load_air_data(station_name):
    """加载指定空气质量站点的数据"""
    file_path = os.path.join(AIR_DATA_DIR, f'{station_name}.csv')
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        print(f"Loaded air data for station {station_name}, shape: {df.shape}")
        return df
    else:
        print(f"Air data file not found: {file_path}")
        return None

def merge_data(air_data, weather_data_dict, nearest_weather_stations):
    """合并空气质量数据和天气数据"""
    # 确保日期列为datetime类型
    air_data['日期'] = pd.to_datetime(air_data['日期'])
    
    # 创建一个包含所有天气数据的DataFrame
    merged_weather = None
    for i, weather_info in enumerate(nearest_weather_stations):
        station_id = weather_info['station_id']
        if str(station_id) in weather_data_dict:
            weather_df = weather_data_dict[str(station_id)].copy()
            weather_df['日期'] = pd.to_datetime(weather_df['日期'])
            
            # 为天气数据列添加站点标识
            suffix = f'_weather_{i+1}'
            weather_cols = [col for col in weather_df.columns if col != '日期']
            rename_dict = {col: col + suffix for col in weather_cols}
            weather_df = weather_df.rename(columns=rename_dict)
            
            # 合并天气数据
            if merged_weather is None:
                merged_weather = weather_df
            else:
                merged_weather = pd.merge(merged_weather, weather_df, on='日期', how='outer')
    
    # 合并空气质量数据和天气数据
    if merged_weather is not None:
        merged_df = pd.merge(air_data, merged_weather, on='日期', how='left')
        print(f"Merged data shape: {merged_df.shape}")
        return merged_df
    
    return air_data

def create_features(df, target_col='细颗粒物'):
    """创建特征和目标变量"""
    # 确保目标列是数值类型
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    
    # 创建时间特征
    df['日期'] = pd.to_datetime(df['日期'])
    df['year'] = df['日期'].dt.year
    df['month'] = df['日期'].dt.month
    df['day'] = df['日期'].dt.day
    df['dayofweek'] = df['日期'].dt.dayofweek
    df['dayofyear'] = df['日期'].dt.dayofyear
    
    # 创建滞后特征（前几天的PM2.5值）
    for lag in [1, 2, 3, 7]:
        df[f'pm25_lag_{lag}'] = df[target_col].shift(lag)
    
    # 创建滚动统计特征
    for window in [3, 7, 14]:
        df[f'pm25_rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
        df[f'pm25_rolling_std_{window}'] = df[target_col].rolling(window=window).std()
    
    return df

def prepare_data_for_modeling():
    """准备建模数据"""
    # 加载站点信息
    air_stations, weather_stations = load_station_info()
    
    # 找到最近的天气站点
    nearest_weather_stations = find_nearest_weather_stations(air_stations, weather_stations)
    
    # 获取所有天气站点ID
    all_weather_ids = weather_stations['站点编号'].astype(str).tolist()
    
    # 加载所有天气数据
    weather_data_dict = load_weather_data(all_weather_ids)
    
    # 为每个空气质量站点准备数据
    prepared_data = {}
    
    for _, air_station in air_stations.iterrows():
        station_name = air_station['station_name']
        print(f"\nProcessing {station_name}...")
        
        # 加载空气质量数据
        air_data = load_air_data(station_name)
        if air_data is None:
            continue
            
        # 获取该站点最近的天气站点
        nearest_stations = nearest_weather_stations.get(station_name, [])
        if not nearest_stations:
            continue
            
        # 合并数据
        merged_data = merge_data(air_data, weather_data_dict, nearest_stations)
        
        # 创建特征
        # merged_data = create_features(merged_data)
        
        # 保存处理后的数据
        prepared_data[station_name] = merged_data
    
    return prepared_data

if __name__ == "__main__":
    print("开始数据预处理...")
    prepared_data = prepare_data_for_modeling()
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 保存处理后的数据
    for station_name, data in prepared_data.items():
        output_file = os.path.join(OUTPUT_DIR, f'{station_name}_prepared.csv')
        data.to_csv(output_file, index=False)
        print(f"保存 {station_name} 数据到 {output_file}")
    
    print("数据预处理完成!")