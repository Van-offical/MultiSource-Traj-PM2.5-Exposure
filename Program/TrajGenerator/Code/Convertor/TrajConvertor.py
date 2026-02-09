#!/usr/bin/python
#coding:utf-8

# 导入所需的库
import geopandas as gpd  # 用于地理数据处理
import pickle  # 用于数据序列化
# import skmob  # 用于移动对象数据处理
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
# from skmob.utils.plot import plot_gdf  # 用于绘制地理数据
# from skmob.measures.evaluation import common_part_of_commuters  # 用于计算移动对象之间的交集
import warnings  # 用于警告控制
# import math  # 数学库
# import powerlaw  # 用于幂律分布拟合
from math import sqrt, sin, cos, pi, asin, pow, ceil  # 数学运算
from optimized_radiation_od_matrix import radiation_od_matrix_optimized
import os

# 忽略警告
warnings.filterwarnings('ignore')

# 1. 加载网格数据
def load_spatial_tessellation(tessellation):
    # relevance: population
    M = 0
    spatial_tessellation = {}
    f = np.array(tessellation)

    for i, line in enumerate(f):
        relevance = float(line[2])
        if relevance == 0:
            relevance += 1
        spatial_tessellation[i] = {'row': int(line[0]),
                                    'col': int(line[1]),
                                    'relevance': relevance}

        M += relevance

    return spatial_tessellation, M

# 将数据生成为列表
def generating_list(tdf, days=30):
    user_location = list()
    location = list()
    for i in range(len(tdf)):
        if i % (days*24) == 0 and i != 0:
            user_location.append(location)
            location = list()
        location.append(tdf[i])
    user_location.append(location)
    return user_location

# 计算两点之间的地球距离
def earth_distance(lat_lng1, lat_lng2):
    lat1, lng1 = [l*pi/180 for l in lat_lng1]
    lat2, lng2 = [l*pi/180 for l in lat_lng2]
    dlat, dlng = lat1-lat2, lng1-lng2
    ds = 2 * asin(sqrt(sin(dlat/2.0) ** 2 + cos(lat1) * cos(lat2) * sin(dlng/2.0) ** 2))
    return 6371.01 * ds  # spherical earth...

def id_distance(row_col1, row_col2):
    row1, col1 = row_col1
    row2, col2 = row_col2
    return sqrt((row1-row2)**2 + (col1-col2)**2)

# 2. 计算起始点和目的地的概率矩阵
def radiation_od_matrix(spatial_tessellation, M, alpha=0, beta=1):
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
                # destinations_and_distances += [(id_j, earth_distance((row_i, col_i), (row_j, col_j)))]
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

# 3. Act2Loc 模型
def weighted_random_selection(weights):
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
    def __init__(self):
        self.rho = 0.6
        self.gamma = 0.21

        self.beta = 0.8
        self.tau = 17

        self.other = defaultdict(int)

    # 返回频率最高的地点
    def __frequency_return(self):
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

    # 优先选择探索未访问过的地点
    def __preferential_exploration(self, current_location):
        max_attempts = 100  # 设置最大尝试次数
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

    # 选择下一个地点
    def choose_location(self):
        S = len(self.location2visits)  # 已访问地点数

        if S == 0:  # 初始位置为家
            return self.__preferential_exploration(self.home)
        if random() < self.rho:
            # 如果已访问地点数量大于0，则尝试返回高频访问地点
            if len(self.location2visits) > 0:
                return self.__frequency_return()
            else:
                return self.__preferential_exploration(current_location)
        current_location = self.trajectory[-1]
        return self.__preferential_exploration(current_location)

    # 生成轨迹
    def move(self, home=None, work=None, diary_mobility=None, od_matrix=None, location_set=None):

        self.od_matrix = od_matrix
        self.trajectory = []
        self.location2visits = defaultdict(int)
        self.other = defaultdict(int)

        self.diary_mobility = np.array(diary_mobility)
        self.home = home
        self.location_set = location_set

        if "W" in set(self.diary_mobility):
            self.work = work

            self.od_matrix[self.home][self.work] = 0  # 家 -> 工作地
            sum_odm = np.sum(od_matrix[self.home])
            if sum_odm > 0.0:
                self.od_matrix[self.home] /= sum_odm

            self.od_matrix[self.work][self.home] = 0  # 工作地 -> 家
            sum_odm = np.sum(od_matrix[self.work])
            if sum_odm > 0.0:
                self.od_matrix[self.work] /= sum_odm

        i = 0
        while i < len(self.diary_mobility):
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
            self.location2visits[next_location] += 1
            i += 1

        # 根据访问频率排序
        self.frequency = sorted(self.location2visits.items(), key=lambda d: d[1], reverse=True)

        cnt = 0
        self.mobility = []
        for i in self.diary_mobility:
            if i == 'H':
                location = self.home
            elif i == 'W':
                location = self.work
            else:
                location = self.other[i]
            self.mobility.append(location)

        return self.mobility

# 处理轨迹生成
def func(diary_mobility, trajectory_generator, home, work_matrix, other_matrix):
    other_set = set()
    for row in range(len(diary_mobility)):
        if diary_mobility[row] != 'H' and diary_mobility[row] != 'W':
            other_set.add(diary_mobility[row])
    other_set = sorted(other_set)

    walk_nums = 0
    if (len(other_set) > 0):
        walk_nums = max(other_set)

    work = None
    location_set = None

    od_matrix = other_matrix
    if 'W' in diary_mobility:
        work = weighted_random_selection(work_matrix[home])

    home_list.append(home)
    work_list.append(work)

    trajectory = trajectory_generator.move(home=home, work=work, diary_mobility=diary_mobility, od_matrix=od_matrix,
                                           location_set=location_set, walk_nums=walk_nums)

    return trajectory

def csv_to_row_col_value(df, index_start=1):
    """
    将 90x120 的 CSV 文件转换为 (row, col, value) 格式的 DataFrame。
    
    Parameters:
        csv_path (str): CSV 文件路径
        index_start (int): 行/列索引起始值（通常为 1）
    
    Returns:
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



if __name__ == '__main__':
    # 1. 加载空间划分数据
    tessellation = pd.read_csv(r'../../Data/PopulationDensity/武汉市_2023041000_1km_uniform_prob.csv', header=None)
    # 提取文件名中的日期部分
    filename = os.path.basename(r'../../Data/PopulationDensity/武汉市_2023041000_1km_uniform_prob.csv')
    date_part = filename.split('_')[2]
    tessellation = csv_to_row_col_value(tessellation)
    spatial_tessellation, M = load_spatial_tessellation(tessellation)

    # 2. 计算概率矩阵
    # work_matrix = radiation_od_matrix(spatial_tessellation, M, alpha=0.13, beta=0.61)
    work_matrix = radiation_od_matrix_optimized(spatial_tessellation, M, alpha=0.13, beta=0.61, method='gpu')
    # other_matrix = radiation_od_matrix(spatial_tessellation, M, alpha=0.01, beta=0.45)
    other_matrix = radiation_od_matrix_optimized(spatial_tessellation, M, alpha=0.01, beta=0.45, method='gpu')
    # 保存概率矩阵（使用压缩格式以减小文件大小）
    # from compressed_storage_utils import save_matrices_efficiently
    # save_matrices_efficiently(work_matrix, other_matrix, date_part, compression_method='npz', precision='float32')

    # 3. 加载活动类型序列（由于隐私问题，真实数据集未公开，替换activity.pkl为生成数据即可）
    activity = []
    with open("activity.pkl", "rb") as f:
        activity_set = pickle.load(f)

    # 4. 选择个体数量和居住地
    individuals = 1000
    tessellation["pop"] = tessellation["pop"] / (tessellation["pop"].sum() / individuals)
    tessellation["pop"] = tessellation["pop"].astype("int")
    home_df = tessellation[["tile_ID", "pop"]]

    # 5. 生成轨迹
    diary_mobilitys = []
    trajectory_generator = Act2Loc()
    synthetic_trajectory = []
    home_list = []
    work_list = []
    for i in tqdm(range(len(home_df))):
        home = home_df.iloc[i]["tile_ID"]
        flow = home_df.iloc[i]["pop"]

        for item in range(flow):
            diary_mobility = choice(activity_set)
            # diary_mobilitys.append(diary_mobility)
            trajectory = func(diary_mobility, trajectory_generator, home, work_matrix, other_matrix)
            synthetic_trajectory.append(trajectory)


        # synthetic_trajectory.extend(list(map(func, diary_mobilitys)))
