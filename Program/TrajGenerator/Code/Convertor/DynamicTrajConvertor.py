#!/usr/bin/python
#coding:utf-8

"""
动态轨迹转换器模块
该模块实现了基于时空人口分布的轨迹生成算法
"""

# 配置参数
CONFIG = {
    # 文件路径配置
    'DATA_DIR': '../../Data',
    'RESULT_DIR': '../../Result',
    'POPULATION_DENSITY_PATH': '../../Data/PopulationDensity',
    'DEFAULT_POP_FILE': '武汉市_2024011600_1km_uniform_prob.csv',
    
    # OD矩阵参数
    'WORK_MATRIX_PARAMS': {'alpha': 0.13, 'beta': 0.61},
    'OTHER_MATRIX_PARAMS': {'alpha': 0.01, 'beta': 0.45},
    
    # Act2Loc模型参数
    'ACT2LOC_RHO': 0.6,
    'ACT2LOC_GAMMA': 0.21,
    'ACT2LOC_BETA': 0.8,
    'ACT2LOC_TAU': 17,
    
    # 缓存配置
    'MATRIX_CACHE_SIZE': 24,
    'TIME_SLICE_CACHE_SIZE': 2,
    
    # 轨迹生成参数
    'INDIVIDUAL_COUNT': 3000,
    'DEFAULT_START_DATE': '2023-04-10 00:00:00',
    'DEFAULT_END_DATE': '2023-04-16 23:00:00',
    
    # 其他参数
    'MAX_EXPLORATION_ATTEMPTS': 100
}

# 导入所需的库
from tkinter import NO
import geopandas as gpd  # 用于地理数据处理
import pickle  # 用于数据序列化
import pandas as pd  # 用于数据处理
import numpy as np  # 用于数值计算
from shapely import wkt  # 用于几何对象处理
from tqdm import tqdm  # 用于进度条显示
import matplotlib.pyplot as plt  # 用于绘图
import matplotlib as mpl  # Matplotlib的基础设置
from collections import defaultdict  # 用于构建字典
import operator  # 用于运算符操作
import random  # 用于生成随机数
from random import random, uniform, choice  # 随机数生成
from math import sqrt, sin, cos, pi, asin, pow, ceil  # 数学运算
from optimized_radiation_od_matrix import radiation_od_matrix_optimized
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

def load_spatial_tessellation(tessellation):
    """
    加载空间网格数据
    
    参数:
        tessellation: 网格数据，格式为[[row, col, relevance], ...]
        
    返回:
        tuple: (spatial_tessellation, M, row_col_to_index)
               spatial_tessellation: 空间网格字典
               M: 总相关性值
               row_col_to_index: 行列到索引的映射
    """
    # relevance: population
    M = 0
    spatial_tessellation = {}
    row_col_to_index = {}
    f = np.array(tessellation)

    for i, line in enumerate(f):
        relevance = float(line[2])
        if relevance == 0:
            relevance += 1
        spatial_tessellation[i] = {'row': int(line[0]),
                                    'col': int(line[1]),
                                    'relevance': relevance}
        row_col_to_index[(int(line[0]), int(line[1]))] = i
        M += relevance

    return spatial_tessellation, M, row_col_to_index

def generating_list(tdf, days=30):
    """
    将轨迹数据生成为用户位置列表
    
    参数:
        tdf: 轨迹数据列表
        days: 天数，默认30天
        
    返回:
        list: 用户位置列表，每个元素是一个用户的轨迹
    """
    user_location = list()
    location = list()
    for i in range(len(tdf)):
        if i % (days*24) == 0 and i != 0:
            user_location.append(location)
            location = list()
        location.append(tdf[i])
    user_location.append(location)
    return user_location

def earth_distance(lat_lng1, lat_lng2):
    """
    计算两点之间的地球表面距离（大圆距离）
    
    参数:
        lat_lng1: 第一个点的经纬度 [纬度, 经度]
        lat_lng2: 第二个点的经纬度 [纬度, 经度]
        
    返回:
        float: 两点之间的距离（公里）
    """
    lat1, lng1 = [l*pi/180 for l in lat_lng1]
    lat2, lng2 = [l*pi/180 for l in lat_lng2]
    dlat, dlng = lat1-lat2, lng1-lng2
    ds = 2 * asin(sqrt(sin(dlat/2.0) ** 2 + cos(lat1) * cos(lat2) * sin(dlng/2.0) ** 2))
    return 6371.01 * ds  # spherical earth...

def id_distance(row_col1, row_col2):
    """
    计算两个网格坐标之间的欧几里得距离
    
    参数:
        row_col1: 第一个网格坐标 (row, col)
        row_col2: 第二个网格坐标 (row, col)
        
    返回:
        float: 两点之间的欧几里得距离
    """
    row1, col1 = row_col1
    row2, col2 = row_col2
    return sqrt((row1-row2)**2 + (col1-col2)**2)

class DynamicODCalculator:
    """动态OD矩阵计算器类，用于根据时间计算不同的OD矩阵"""
    
    def __init__(self, cache_size=CONFIG['MATRIX_CACHE_SIZE']):  # 缓存最近24小时的矩阵
        """
        初始化动态OD矩阵计算器
        
        参数:
            cache_size: 缓存大小，默认使用配置中的MATRIX_CACHE_SIZE
        """
        self.od_cache = {}  # 存储计算好的OD矩阵
        self.cache_order = []  # 记录缓存顺序
        self.max_cache_size = cache_size
        self.lock = threading.Lock()  # 线程锁，保证缓存操作安全
    
    def get_od_matrix_for_time(self, hour_str, alpha=CONFIG['OTHER_MATRIX_PARAMS']['alpha'], 
                               beta=CONFIG['OTHER_MATRIX_PARAMS']['beta'], matrix_type='other'):
        """
        获取指定时间的OD矩阵
        
        参数:
            hour_str: 小时字符串，格式为yyyyMMddHH
            alpha: alpha参数，默认使用配置中的OTHER_MATRIX_PARAMS
            beta: beta参数，默认使用配置中的OTHER_MATRIX_PARAMS
            matrix_type: 矩阵类型 ('work' 或 'other')
            
        返回:
            numpy.ndarray: OD矩阵
        """
        cache_key = f"{hour_str}_{matrix_type}"
        
        with self.lock:
            if cache_key in self.od_cache:
                # 更新缓存顺序
                self.cache_order.remove(cache_key)
                self.cache_order.append(cache_key)
                return self.od_cache[cache_key]
        
        # 加载对应时间的人口分布数据
        pop_file = f"{CONFIG['POPULATION_DENSITY_PATH']}/武汉市_{hour_str}_1km_uniform_prob.csv"
        if not os.path.exists(pop_file):
            # 如果文件不存在，使用默认文件
            pop_file = f"{CONFIG['POPULATION_DENSITY_PATH']}/{CONFIG['DEFAULT_POP_FILE']}"
        
        tessellation_df = pd.read_csv(pop_file, header=None)
        tessellation_df = csv_to_row_col_value(tessellation_df)
        spatial_tessellation, M, row_col_to_index = load_spatial_tessellation(tessellation_df)
        
        # 根据类型选择参数
        if matrix_type == 'work':
            alpha_val, beta_val = CONFIG['WORK_MATRIX_PARAMS']['alpha'], CONFIG['WORK_MATRIX_PARAMS']['beta']
        else:  # 'other'
            alpha_val, beta_val = alpha, beta
        
        # 计算OD矩阵
        od_matrix = radiation_od_matrix_optimized(
            spatial_tessellation, M, alpha=alpha_val, beta=beta_val, method='gpu'
        )
        
        # 管理缓存
        with self.lock:
            if len(self.od_cache) >= self.max_cache_size:
                # 删除最早使用的矩阵
                oldest_key = self.cache_order.pop(0)
                del self.od_cache[oldest_key]
            
            self.od_cache[cache_key] = od_matrix
            self.cache_order.append(cache_key)
        
        return od_matrix

class IndividualState:
    """个体状态管理类，用于跟踪个体的轨迹和活动状态"""
    
    def __init__(self, home = None, work=None, diary_mobility=None, current_time=None):
        """
        初始化个体状态
        
        参数:
            home: 家的位置索引
            work: 工作地的位置索引
            diary_mobility: 日常活动序列
            current_time: 当前时间
        """
        self.home = home
        self.work = work
        self.diary_mobility = diary_mobility
        self.current_time = current_time
        self.act2loc = Act2Loc(home, work, diary_mobility)
        self.completed = False  # 是否已完成
    
    def get_current_index(self):
        """获取当前活动索引"""
        return self.act2loc.current_index

    def get_current_activity(self):
        """获取当前活动"""
        if self.act2loc.current_index < len(self.diary_mobility):
            return self.diary_mobility[self.act2loc.current_index]
        return None
    
    def get_trajectory(self):
        """获取当前轨迹"""
        return self.act2loc.trajectory
    
    def advance_to_next_activity(self):
        """判断是否可以前进到下一个活动"""
        return self.act2loc.current_index < len(self.diary_mobility)
    
    def add_location_visit(self, location):
        """增加位置访问次数"""
        self.act2loc.location2visits[location] += 1

    def move(self, od_matrix):
        """移动到下一个位置"""
        self.act2loc.move(od_matrix)
        return self.get_current_activity()

def weighted_random_selection(weights):
    """
    根据权重进行随机选择
    
    参数:
        weights: 权重列表
        
    返回:
        int: 选中的索引
    """
    weights = np.asarray(weights)
    if len(weights) == 0:
        return 0  # 或抛出异常
    if len(weights) == 1:
        return 0  # 只有一个选项时返回0
    
    cumsum_weights = np.cumsum(weights)
    if cumsum_weights[-1] == 0:
        # 如果所有权重都是0，随机选择一个索引
        return np.random.randint(0, len(weights))
    
    # 归一化
    cumsum_weights = cumsum_weights / cumsum_weights[-1]
    r = random()
    return np.searchsorted(cumsum_weights, r)

class Act2Loc:
    """Act2Loc模型类，用于将活动序列转换为位置轨迹"""
    
    def __init__(self, home=None, work=None, diary_mobility=None):
        """
        初始化Act2Loc模型
        
        参数:
            home: 家的位置索引
            work: 工作地的位置索引
            diary_mobility: 日常活动序列
        """
        self.current_index = 0  # 当前活动索引
        self.home = home
        self.work = work
        self.diary_mobility = diary_mobility
        self.trajectory = []  # 已生成的轨迹
        self.location2visits = defaultdict(int)  # 访问频次
        self.other = defaultdict(int)
        self.frequency = []
        self.rho = CONFIG['ACT2LOC_RHO']
        self.gamma = CONFIG['ACT2LOC_GAMMA']

        self.beta = CONFIG['ACT2LOC_BETA']
        self.tau = CONFIG['ACT2LOC_TAU']

    def __frequency_return(self):
        """
        返回频率最高的地点
        """
        if len(self.location2visits) == 0:
            # 如果没有访问过任何地点，返回家
            return self.home
        
        weights = list(self.location2visits.values())
        if len(weights) == 0 or sum(weights) == 0:
            # 如果权重全为0，返回家
            return self.home
            
        try:
            index = weighted_random_selection(weights)
            locations = list(self.location2visits.keys())
            next_location = locations[index]
            return next_location
        except IndexError:
            # 如果索引超出范围，返回第一个地点
            return list(self.location2visits.keys())[0]

    def __preferential_exploration(self, current_location):
        """
        优先选择探索未访问过的地点
        
        参数:
            current_location: 当前位置
            
        返回:
            int: 下一个位置的索引
        """
        max_attempts = CONFIG['MAX_EXPLORATION_ATTEMPTS']  # 设置最大尝试次数
        attempts = 0
        
        next_location = weighted_random_selection(self.od_matrix[current_location])
        
        while next_location in self.other.values() and attempts < max_attempts:
            next_location = weighted_random_selection(self.od_matrix[current_location])
            attempts += 1
        
        # 如果尝试次数过多仍未找到合适位置，从可用位置中随机选择
        if attempts >= max_attempts:
            # 获取所有可能的位置
            all_locations = range(len(self.od_matrix))
            # 过滤掉已被其他活动占用的位置
            available_locations = [loc for loc in all_locations if loc not in self.other.values()]
            
            if available_locations:  # 如果还有可用位置
                next_location = choice(available_locations)
            else:  # 如果所有位置都被占用了，返回当前地点
                next_location = current_location
        
        return next_location

    def choose_location(self):
        """
        选择下一个地点
        
        返回:
            int: 下一个位置的索引
        """
        S = len(self.location2visits)  # 已访问地点数

        if S == 0:  # 初始位置为家
            return self.__preferential_exploration(self.home)

        # 根据概率决定是返回高频地点还是探索新地点
        if random() < self.rho:  # self.rho 通常是0.6
            # 尝试返回高频访问的地点
            if len(self.location2visits) > 0:
                return self.__frequency_return()
            else:
                # 如果没有访问过任何地点，仍然探索
                current_location = self.trajectory[-1] if self.trajectory else self.home
                return self.__preferential_exploration(current_location)
        else:
            # 探索新地点
            current_location = self.trajectory[-1] if self.trajectory else self.home
            return self.__preferential_exploration(current_location)

    def move(self, od_matrix=None):
        """
        生成轨迹移动
        
        参数:
            od_matrix: OD矩阵
            
        返回:
            tuple: (trajectory, current_index)
        """
        self.od_matrix = od_matrix.copy()
        if "W" in set(self.diary_mobility):
            self.od_matrix[self.home][self.work] = 0  # 家 -> 工作地
            sum_odm = np.sum(od_matrix[self.home])
            if sum_odm > 0.0:
                self.od_matrix[self.home] /= sum_odm

            self.od_matrix[self.work][self.home] = 0  # 工作地 -> 家
            sum_odm = np.sum(od_matrix[self.work])
            if sum_odm > 0.0:
                self.od_matrix[self.work] /= sum_odm

        i = self.current_index
        if i < len(self.diary_mobility):
            if self.diary_mobility[i] == 'H':
                next_location = self.home
            elif self.diary_mobility[i] == 'W':
                next_location = self.work
            else:
                if len(self.other) == 0 or self.diary_mobility[i] not in self.other.keys():
                    next_location = self.choose_location()
                    self.other[self.diary_mobility[i]] = next_location
                else:
                    next_location = self.other[self.diary_mobility[i]]

            self.trajectory.append(next_location)
            self.location2visits[next_location] += 1  # 修复：更新访问次数
            i += 1
            self.current_index = i

        # 根据访问频率排序
        self.frequency = sorted(self.location2visits.items(), key=lambda d: d[1], reverse=True)

        # 清除od_matrix缓存
        self.od_matrix = None

        return self.trajectory, i

class TimeSliceTrajectoryGenerator:
    """时间切片轨迹生成器类，用于按时间切片生成个体轨迹"""
    
    def __init__(self, hours_list, cache_size=CONFIG['TIME_SLICE_CACHE_SIZE']):
        """
        初始化时间切片轨迹生成器
        
        参数:
            hours_list: 小时列表，例如 ['2024011600', '2024011601', ...]
            cache_size: 缓存大小，默认使用配置中的TIME_SLICE_CACHE_SIZE
        """
        self.hours_list = hours_list  # 例如 ['2024011600', '2024011601', ...]
        self.od_cache = {}  # OD矩阵缓存
        self.max_cache_size = cache_size
        self.calculator = DynamicODCalculator(cache_size=cache_size)
    
    def get_hour_entry(self, weekday, hour):
        """
        获取hour_list中指定星期与时间的条目
        
        参数:
            weekday: 星期，例如 '0'
            hour: 小时，例如 '00'
            
        返回:
            object: 包含该小时所有个体数据的列表第一个元素
        """
        return self.hours_list[int(weekday) * 24 + int(hour)]
    
    def generate_trajectories_by_time_slice(self, individual_data_list):
        """
        按时间切片生成轨迹
        
        参数:
            individual_data_list: 包含每个个体的基本信息（home, work, diary_mobility等）
            
        返回:
            list: 所有个体的轨迹列表
        """
        # 初始化所有个体的状态
        states = {}
        for i, data in enumerate(individual_data_list):
            state = IndividualState(
                home=data['home'],
                work=data['work'],
                diary_mobility=data['diary_mobility']
            )
            states[i] = state
        
        # 按时间切片处理
        for hour in self.hours_list:
            print(f"Processing hour: {hour}")
            
            # 计算当前小时的OD矩阵
            # work_matrix = self.calculator.get_od_matrix_for_time(
            #     hour, alpha=0.13, beta=0.61, matrix_type='work'
            # )
            other_matrix = self.calculator.get_od_matrix_for_time(
                hour, alpha=CONFIG['OTHER_MATRIX_PARAMS']['alpha'], 
                beta=CONFIG['OTHER_MATRIX_PARAMS']['beta'], 
                matrix_type='other'
            )
            
            # 并行处理所有个体，处理当前小时的活动
            # 获取未完成的个体列表
            incomplete_states = {k: v for k, v in states.items() if not v.completed}
            
            # 使用线程池并行处理
            with ThreadPoolExecutor(max_workers=min(len(incomplete_states), os.cpu_count())) as executor:
                # 提交任务
                future_to_indiv_id = {
                    executor.submit(self._process_single_individual, state, other_matrix): indiv_id 
                    for indiv_id, state in incomplete_states.items()
                }
                
                # 处理完成的任务
                for future in tqdm(as_completed(future_to_indiv_id), 
                                  total=len(future_to_indiv_id), 
                                  desc=f"Processing hour {hour}"):
                    indiv_id = future_to_indiv_id[future]
                    try:
                        # 获取处理结果并更新状态
                        completed = future.result()
                        if completed:
                            states[indiv_id].completed = True
                    except Exception as exc:
                        print(f'Individual {indiv_id} generated an exception: {exc}')
        
        # 收集所有个体的完整轨迹
        return [state.get_trajectory() for state in states.values()]
    
    def should_process_in_this_hour(self, hour, state, time_slice=168):
        """
        判断当前个体在当前小时是否有活动要处理
        
        参数:
            hour: 小时字符串
            state: 个体状态
            time_slice: 序列对应时间切片数，默认168小时（一周）
            
        返回:
            bool: 是否应该在当前小时处理该个体
        """
        # 简单实现：均匀分配活动到时间
        total_activities = len(state.diary_mobility)
        if total_activities == 0:
            return False
        
        # 计算当前小时应处理的活动范围
        activities_per_hour = max(1, total_activities // time_slice)  # 每小时处理的活动数
        hour_index = int(hour[-2:])  # 提取小时部分
        
        start_idx = hour_index * activities_per_hour
        end_idx = min(start_idx + activities_per_hour, total_activities)
        
        return start_idx <= state.get_current_index() < end_idx
    
    def process_activity(self, state, other_matrix):
        """
        处理个体活动
        
        参数:
            state: 个体状态
            other_matrix: 其他类型的OD矩阵
            
        返回:
            object: 处理结果
        """
        return state.move(other_matrix)
    
    def _process_single_individual(self, state, other_matrix):
        """
        处理单个个体的活动（用于并行处理）
        
        参数:
            state: 个体状态
            other_matrix: 其他类型的OD矩阵
            
        返回:
            bool: 个体是否已完成所有活动
        """
        if state.completed:
            return True  # 已完成的个体直接返回
        
        # 处理当前小时的活动
        current_activity = state.get_current_activity()
        
        # if current_activity and self.should_process_in_this_hour(hour, state, time_slice=168):
        if current_activity:
            # 生成当前时间点的轨迹点
            current_location = self.process_activity(
                state, other_matrix
            )
            # 移动到下一个活动
            if not state.advance_to_next_activity():
                return True  # 标记为完成
        
        return state.completed

def csv_to_row_col_value(df, index_start=1):
    """
    将 CSV 数据框转换为 (row, col, value) 格式的 DataFrame。
    
    参数:
        df: 输入的DataFrame
        index_start: 行/列索引起始值（通常为 1）
    
    返回:
        pd.DataFrame: 包含 'row', 'col', 'value' 三列的 DataFrame
    """
    # 转为 numpy array
    data = df.values  # shape: (90, 120)
    
    # 获取形状
    n_rows, n_cols = data.shape
    
    # 生成行索引和列索引（从 index_start 开始）
    rows = np.repeat(np.arange(n_rows), n_cols) + index_start      # [1,1,...,1, 2,2,...,2, ..., 90]
    cols = np.tile(np.arange(n_cols), n_rows) + index_start        # [1,2,...,120, 1,2,...,120, ...]
    values = data.flatten()                                        # 按行优先展平
    
    # 构建 DataFrame
    result = pd.DataFrame({
        'row': rows,
        'col': cols,
        'value': values
    })
    
    return result

def load_population_hours(start_date=CONFIG['DEFAULT_START_DATE'], end_date=CONFIG['DEFAULT_END_DATE']):
    """
    加载所有可用的小时数据，返回168小时列表，格式为yyyyMMddhh，按周日到周六顺序
    
    参数:
        start_date: 开始日期，默认使用配置中的DEFAULT_START_DATE
        end_date: 结束日期，默认使用配置中的DEFAULT_END_DATE
        
    返回:
        list: 小时数据列表
    """
    # 生成日期范围
    date_range = pd.date_range(start=start_date, end=end_date, freq='h')
    
    # 按星期几分组
    weekday_groups = [[] for _ in range(7)]  # 0-6 对应周一到周日
    
    for date in date_range:
        weekday = date.weekday()  # 0=Monday, 6=Sunday
        # 将周日映射到索引0，周一到周六映射到1-6
        if weekday == 6:  # 周日
            weekday_idx = 0
        else:  # 周一到周六
            weekday_idx = weekday + 1
        weekday_groups[weekday_idx].append(date.strftime('%Y%m%d%H'))
    
    # 按周日到周六的顺序组合结果
    result = []
    for day_hours in weekday_groups:  # 依次是周日, 周一, ..., 周六
        result.extend(day_hours)
    
    return result

def main():
    """
    主函数：执行轨迹生成流程
    """
    # 加载所有可用的小时数据
    available_hours = load_population_hours(CONFIG['DEFAULT_START_DATE'], CONFIG['DEFAULT_END_DATE'])
    print(f"Available hours: {len(available_hours)}")
    
    if len(available_hours) == 0:
        # 如果没有动态数据，使用默认数据
        available_hours = ['2024011600']  # 至少有一个小时
    
    # 创建时间切片生成器
    generator = TimeSliceTrajectoryGenerator(available_hours)  # 使用所有可用小时
    # 1. 加载空间划分数据
    home_tessellation_path = f"{CONFIG['POPULATION_DENSITY_PATH']}/武汉市_2023041000_1km_uniform_prob.csv"
    home_tessellation = pd.read_csv(home_tessellation_path, header=None)
    # 提取文件名中的日期部分
    filename = os.path.basename(home_tessellation_path)
    date_part = filename.split('_')[2]
    home_tessellation = csv_to_row_col_value(home_tessellation)

    # 获取工作日od矩阵 用于计算工作地点
    work_date = generator.get_hour_entry('1', '10')

    work_tessellation_path = f"{CONFIG['POPULATION_DENSITY_PATH']}/武汉市_" + work_date + "_1km_uniform_prob.csv"
    work_tessellation = pd.read_csv(work_tessellation_path, header=None)
    work_tessellation = csv_to_row_col_value(work_tessellation)
    work_spatial_tessellation, M, row_col_to_index = load_spatial_tessellation(work_tessellation)
    work_matrix = radiation_od_matrix_optimized(
        work_spatial_tessellation, 
        M, 
        alpha=CONFIG['WORK_MATRIX_PARAMS']['alpha'], 
        beta=CONFIG['WORK_MATRIX_PARAMS']['beta'], 
        method='gpu'
    )
    
    # 加载活动类型序列
    activity_set_path = f"{CONFIG['RESULT_DIR']}/generated_sequences_20260126_021004.csv"
    activity_set = pd.read_csv(activity_set_path, header=None)
    activity_set = activity_set.drop(columns=[0]).values.tolist()


    # 选择个体数量和居住地（示例）
    individuals = CONFIG['INDIVIDUAL_COUNT']
    value_sum = home_tessellation["value"].sum()
    home_tessellation["value"] = home_tessellation["value"] * individuals
    home_tessellation["value"] = home_tessellation["value"].astype("int")
    home_df = home_tessellation[["row", "col", "value"]]
    individual_data_list = []
    for i in tqdm(range(len(home_df))):
        row, col, pop = home_df.iloc[i]
        for item in range(pop):
            diary_mobility = choice(activity_set)
            individual_data_list.append({
                'home': row_col_to_index[(row, col)],
                'work': weighted_random_selection(work_matrix[row_col_to_index[(row, col)]]) if 'W' in diary_mobility else None,
                'diary_mobility': diary_mobility
            })
    
    # 生成轨迹
    print("Starting trajectory generation...")
    synthetic_trajectory = generator.generate_trajectories_by_time_slice(individual_data_list)
    synthetic_trajectory = pd.DataFrame(synthetic_trajectory)
    
    print(f"Generated {len(synthetic_trajectory)} trajectories")
    # 保存到CSV
    output_path = f"{CONFIG['RESULT_DIR']}/synthetic_trajectories.csv"
    synthetic_trajectory.to_csv(output_path, index=False)
    print(f"Trajectories saved to {output_path}")


if __name__ == '__main__':
    main()
