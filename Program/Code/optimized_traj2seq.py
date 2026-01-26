"""
优化后的轨迹转活动序列模块
改进了原始的traj2seq.py
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

from logger import traj2seq_logger
from config import ConfigManager, Traj2SeqConfig


class LocationIdentifier:
    """位置识别器"""
    
    def __init__(self, config: Traj2SeqConfig):
        self.config = config
        self.home_locations = None  # 存储用户的居住地信息
        self.work_locations = None  # 存储用户的工作地信息

    def _identify_individual_location(self, traj: pd.DataFrame, start_time: str, end_time: str,
                                   label: str, location_column: str) -> Optional[str]:
        """
        识别单个用户的居住地或工作地

        Args:
            traj: 单个用户的轨迹数据
            start_time: 时间段开始时间
            end_time: 时间段结束时间
            label: 位置类型（'home' 或 'work'）
            location_column: 位置信息列名

        Returns:
            location: 识别出的位置
        """
        try:
            # 确保数据不为空
            if traj.empty:
                return None
            
            # 确保必要的列存在
            if 'datetime' not in traj.columns:
                raise KeyError("'datetime'列不存在于轨迹数据中")
            if location_column not in traj.columns:
                raise KeyError(f"指定的位置列 '{location_column}' 不存在于轨迹数据中")
            
            # 处理时间格式
            traj_copy = traj.copy()
            # 确保datetime列是datetime类型
            if not pd.api.types.is_datetime64_any_dtype(traj_copy['datetime']):
                try:
                    traj_copy['datetime'] = pd.to_datetime(traj_copy['datetime'])
                except Exception as e:
                    traj2seq_logger.error(f"无法将datetime列转换为datetime类型: {str(e)}")
                    return None
            
            # 根据时间过滤轨迹数据
            try:
                # 设置索引并过滤时间
                night_visits = traj_copy.set_index('datetime').between_time(start_time, end_time)
                if not night_visits.empty:
                    traj_filtered = night_visits.reset_index()
                else:
                    traj_filtered = traj_copy.copy()
            except Exception as e:
                traj2seq_logger.warning(f"时间过滤失败: {str(e)}")
                traj_filtered = traj_copy.copy()
            
            # 识别潜在的居住地/工作地（访问次数最多的位置）
            try:
                # 计算每个位置的访问次数
                candidates = traj_filtered.groupby([location_column]).size().sort_values(ascending=False)
                
                if not candidates.empty:
                    location = str(candidates.index[0])
                    
                    # 工作地特殊处理：如果最高频位置是居住地且第二高频位置访问量超过居住地的40%，则选择第二高频位置
                    if label == 'work' and len(candidates) > 1:
                        try:
                            # 检查是否有uid列且home_locations已初始化
                            if (hasattr(self, 'home_locations') and 
                                self.home_locations is not None and 
                                'uid' in traj.columns):
                                uid = traj['uid'].iloc[0]
                                home_mask = self.home_locations['uid'] == uid
                                if home_mask.any() and location_column in self.home_locations.columns:
                                    home_values = self.home_locations.loc[home_mask, location_column].values
                                    if len(home_values) > 0:
                                        home = str(home_values[0])
                                        # 检查访问次数
                                        first_count = candidates.iloc[0]
                                        second_count = candidates.iloc[1]
                                        if location == home and second_count >= first_count * 0.4:
                                            location = str(candidates.index[1])
                        except Exception as e:
                            traj2seq_logger.warning(f"工作地特殊处理失败: {str(e)}")
                    
                    return location
            except Exception as e:
                traj2seq_logger.error(f"位置统计失败: {str(e)}")
        except Exception as e:
            traj2seq_logger.error(f"_location_individual函数执行失败: {str(e)}")
        
        return None

    def identify_all_users_locations(self, traj: pd.DataFrame, label: str, 
                                   location_column: str) -> pd.DataFrame:
        """
        推断所有用户的居住地或工作地

        Args:
            traj: 轨迹数据
            label: 位置类型（'home' 或 'work'）
            location_column: 位置信息列名

        Returns:
            df: 包含用户ID和对应位置的DataFrame
        """
        try:
            # 确保数据不为空
            if traj.empty:
                # 返回空的DataFrame
                if 'uid' in traj.columns:
                    return pd.DataFrame(columns=['uid', location_column])
                else:
                    return pd.DataFrame(columns=[location_column])
            
            # 确保必要的列存在
            if 'datetime' not in traj.columns:
                raise KeyError("'datetime'列不存在于轨迹数据中")
            if location_column not in traj.columns:
                raise KeyError(f"指定的位置列 '{location_column}' 不存在于轨迹数据中")
            
            # 根据位置类型定义时间区间
            if label == 'home':
                start_time, end_time = self.config.home_start_time, self.config.home_end_time
            elif label == 'work':
                start_time, end_time = self.config.work_start_time, self.config.work_end_time
            else:
                raise ValueError(f"不支持的位置类型: {label}")

            # 检查是否存在用户ID列
            if 'uid' not in traj.columns:
                # 只有单个用户数据
                location = self._identify_individual_location(traj, start_time=start_time, end_time=end_time,
                                                             label=label, location_column=location_column)
                if location:
                    return pd.DataFrame([location], columns=[location_column])
                else:
                    return pd.DataFrame(columns=[location_column])

            # 按用户ID分组并推断位置
            results = []
            for uid, group in traj.groupby('uid'):
                location = self._identify_individual_location(group, start_time=start_time, end_time=end_time,
                                                            label=label, location_column=location_column)
                if location is not None:
                    results.append({'uid': uid, location_column: location})
            
            # 创建结果DataFrame
            return pd.DataFrame(results)
        except Exception as e:
            traj2seq_logger.error(f"location_infer函数执行失败: {str(e)}")
            # 返回空的DataFrame
            if 'uid' in traj.columns:
                return pd.DataFrame(columns=['uid', location_column])
            else:
                return pd.DataFrame(columns=[location_column])


class ActivityRelabeler:
    """活动重标记器"""
    
    def __init__(self):
        pass
    
    def relabel(self, tdf: pd.DataFrame, home_locations: pd.DataFrame, work_locations: pd.DataFrame,
                uid_column: str, location_column: str, datetime_column: str) -> pd.DataFrame:
        """
        将轨迹数据中的位置重新标记为活动类型（H、W或数字）

        Args:
            tdf: 用户的轨迹数据
            home_locations: 居住地数据
            work_locations: 工作地数据
            uid_column: 用户ID列名
            location_column: 位置信息列名
            datetime_column: 时间信息列名

        Returns:
            pd.DataFrame: 包含重新标记活动的DataFrame
        """
        # 确保数据不为空
        if tdf.empty:
            return pd.DataFrame(columns=[uid_column, datetime_column, 'activity'])
        
        # 确保必要的列存在
        required_columns = [uid_column, datetime_column, location_column]
        for col in required_columns:
            if col not in tdf.columns:
                raise KeyError(f"必要的列 '{col}' 在数据中不存在")

        # 获取用户ID（处理分组后的数据）
        if uid_column in tdf.columns:
            uid = tdf[uid_column].iloc[0]
        else:
            raise KeyError(f"无法找到用户ID列 '{uid_column}'")

        # 检查该用户是否有识别出的居住地和工作地
        try:
            # 查找该用户的居住地和工作地
            home_row = home_locations[home_locations[uid_column] == uid]
            work_row = work_locations[work_locations[uid_column] == uid]
            
            if not home_row.empty and not work_row.empty:
                location2order = defaultdict(lambda: len(location2order) + 1)  # 存储其他位置的编号
                home = str(home_row[location_column].iloc[0])
                work = str(work_row[location_column].iloc[0])

                # 遍历DataFrame的行
                stay_locations = []
                
                # 第一次遍历：为所有位置分配编号
                unique_locations = set()
                for _, row in tdf.iterrows():
                    location = str(row[location_column])
                    if location not in unique_locations:
                        unique_locations.add(location)
                        if location != home and location != work:
                            location2order[location]  # 触发计数器增加

                # 第二次遍历：重新标记所有位置
                for _, row in tdf.iterrows():
                    location = str(row[location_column])
                    dtime = row[datetime_column]

                    if location == home:
                        label = 'H'  # 居住地标记为H
                    elif location == work:
                        label = 'W'  # 工作地标记为W
                    else:
                        label = str(location2order[location])  # 其他位置标记为数字

                    stay_locations.append([uid, dtime, label])

                return pd.DataFrame(stay_locations, columns=[uid_column, datetime_column, 'activity'])
        except Exception as e:
            traj2seq_logger.error(f"处理用户 {uid} 时出错: {str(e)}")

        # 如果没有识别出居住地和工作地或处理出错，返回空DataFrame
        return pd.DataFrame(columns=[uid_column, datetime_column, 'activity'])


class TrajectoryToActivityConverter:
    """
    轨迹转活动序列转换器
    将原始轨迹数据转换为活动序列表示
    """

    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config_manager = config_manager or ConfigManager()
        self.config = self.config_manager.traj2seq
        self.home_locations = None  # 保存用户的居住地信息
        self.work_locations = None  # 保存用户的工作地信息
        self.identifier = LocationIdentifier(self.config)
        self.relabeler = ActivityRelabeler()

    def identify_locations(self, data: pd.DataFrame, weekday_only: bool = True) -> 'TrajectoryToActivityConverter':
        """
        识别所有用户的居住地和工作地

        Args:
            data: 原始轨迹数据
            weekday_only: 是否只使用工作日数据进行识别

        Returns:
            self: 返回转换器实例
        """
        try:
            # 确保数据不为空
            if data.empty:
                raise ValueError("输入数据为空")
            
            # 确保必要的列存在
            if 'datetime' not in data.columns:
                raise KeyError("'datetime'列不存在于输入数据中")
            if self.config.location_column not in data.columns:
                raise KeyError(f"指定的位置列 '{self.config.location_column}' 不存在于输入数据中")
            
            # 创建数据副本以避免修改原始数据
            data_copy = data.copy()
            
            # 处理datetime列格式
            if not pd.api.types.is_datetime64_any_dtype(data_copy['datetime']):
                try:
                    data_copy['datetime'] = pd.to_datetime(data_copy['datetime'])
                except Exception as e:
                    raise ValueError(f"无法将datetime列转换为datetime类型: {str(e)}")
            
            # 添加星期几列
            data_copy['day'] = data_copy['datetime'].dt.dayofweek + 1  # 1-5表示周一到周五
            
            # 选择工作日数据（如果需要）
            if weekday_only:
                data_subset = data_copy[data_copy['day'] <= 5]
                if data_subset.empty:
                    traj2seq_logger.warning("警告: 工作日数据为空，使用所有数据进行位置识别")
                    data_subset = data_copy
            else:
                data_subset = data_copy
            
            # 推断居住地和工作地
            self.home_locations = self.identifier.identify_all_users_locations(
                data_subset, label='home', location_column=self.config.location_column)
            
            # 确保home_locations有数据后再推断工作地
            if self.home_locations is not None and not self.home_locations.empty:
                self.work_locations = self.identifier.identify_all_users_locations(
                    data_subset, label='work', location_column=self.config.location_column)
            else:
                traj2seq_logger.warning("警告: 无法识别居住地，使用空的工作地数据")
                # 创建空的工作地DataFrame，保持与居住地相同的结构
                if 'uid' in data_copy.columns:
                    self.work_locations = pd.DataFrame(columns=['uid', self.config.location_column])
                else:
                    self.work_locations = pd.DataFrame(columns=[self.config.location_column])
            
            return self
        except Exception as e:
            traj2seq_logger.error(f"identify_locations函数执行失败: {str(e)}")
            # 确保home_locations和work_locations被初始化
            if 'uid' in data.columns:
                self.home_locations = pd.DataFrame(columns=['uid', self.config.location_column])
                self.work_locations = pd.DataFrame(columns=['uid', self.config.location_column])
            else:
                self.home_locations = pd.DataFrame(columns=[self.config.location_column])
                self.work_locations = pd.DataFrame(columns=[self.config.location_column])
            return self

    def convert_trajectory_to_activity(self, data: pd.DataFrame, 
                                     uid_column: str = 'uid', 
                                     location_column: str = 'tile',
                                     datetime_column: str = 'datetime', 
                                     sequence_length: Optional[int] = None) -> np.ndarray:
        """
        将轨迹数据转换为活动序列

        Args:
            data: 原始轨迹数据
            uid_column: 用户ID列名
            location_column: 位置信息列名
            datetime_column: 时间信息列名
            sequence_length: 活动序列长度（默认一周24*7=168小时）

        Returns:
            activity_sequence: 活动序列数组
        """
        if sequence_length is None:
            sequence_length = self.config.sequence_length
            
        try:
            # 确保数据不为空
            if data.empty:
                raise ValueError("输入数据为空")
            
            # 确保必要的列存在
            required_columns = [uid_column, datetime_column, location_column]
            missing_columns = [col for col in required_columns if col not in data.columns]
            if missing_columns:
                raise KeyError(f"缺少必要的列: {', '.join(missing_columns)}")
            
            # 首先识别所有用户的居住地和工作地
            self.identify_locations(data, weekday_only=True)
            
            # 检查位置识别是否成功
            if self.home_locations is None or self.home_locations.empty:
                traj2seq_logger.warning("警告: 居住地识别失败或结果为空")
            if self.work_locations is None or self.work_locations.empty:
                traj2seq_logger.warning("警告: 工作地识别失败或结果为空")

            # 对每个用户的轨迹数据应用relabel函数
            activity_sequences = []
            
            for uid, group in data.groupby(uid_column):
                try:
                    relabeled_data = self.relabeler.relabel(
                        group, 
                        self.home_locations, 
                        self.work_locations,
                        uid_column=uid_column, 
                        location_column=location_column,
                        datetime_column=datetime_column
                    )
                    if not relabeled_data.empty:
                        # 确保活动数据长度足够
                        total_activities = len(relabeled_data)
                        if total_activities >= sequence_length:
                            num_sequences = total_activities // sequence_length
                            
                            # 为每个完整序列添加UID和活动
                            for i in range(num_sequences):
                                start_idx = i * sequence_length
                                end_idx = (i + 1) * sequence_length
                                activities = relabeled_data['activity'].values[start_idx:end_idx]
                                
                                # 创建包含UID的序列
                                sequence_with_uid = [str(uid)] + list(activities)
                                activity_sequences.append(sequence_with_uid)
                except Exception as e:
                    traj2seq_logger.error(f"处理用户 {uid} 时出错: {str(e)}")
                    continue
            
            if not activity_sequences:
                raise ValueError("没有生成有效的活动序列")
            
            # 转换为numpy数组
            activity_sequence = np.array(activity_sequences)
            
            return activity_sequence
            
        except Exception as e:
            traj2seq_logger.error(f"convert_trajectory_to_activity函数执行失败: {str(e)}")
            raise


class TrajDataInit:
    """轨迹数据初始化类"""
    
    @staticmethod
    def process_yjmob_data_with_strict_clustering(df: pd.DataFrame, distance_threshold: float = 5.0) -> pd.DataFrame:
        """
        严格的位置合并方法，避免过度聚类
        """
        traj2seq_logger.info(f"开始对轨迹数据进行聚类，距离阈值: {distance_threshold}")
        
        # 基础日期处理
        base_date = datetime(2017, 1, 1)
        date_offsets = pd.to_timedelta(df['d'], unit='D')
        temp_datetime = pd.to_datetime(df['time'], format='%H:%M')
        time_offsets = pd.to_timedelta(temp_datetime.dt.hour, unit='h') + pd.to_timedelta(temp_datetime.dt.minute, unit='m')
        df = df.copy()  # 避免修改原始数据
        df['datetime'] = base_date + date_offsets + time_offsets
        
        # 获取所有唯一的(x, y)坐标点
        unique_locations = df[['x', 'y', 'location_id']].drop_duplicates().reset_index(drop=True)
        
        # 使用更严格的聚类参数
        coords = unique_locations[['x', 'y']].values
        
        # 距离阈值合并
        def simple_distance_clustering(coords, threshold):
            """距离阈值聚类"""
            n_points = len(coords)
            clusters = []
            visited = set()
            
            for i in range(n_points):
                if i in visited:
                    continue
                    
                # 创建新簇
                cluster = [i]
                visited.add(i)
                
                # 找到所有距离小于阈值的点
                for j in range(n_points):
                    if j in visited or i == j:
                        continue
                        
                    distance = np.sqrt((coords[j][0] - coords[i][0])**2 + (coords[j][1] - coords[i][1])**2)
                    if distance <= threshold:
                        cluster.append(j)
                        visited.add(j)
                
                clusters.append(cluster)
            
            return clusters
        
        # 执行简单聚类
        clusters = simple_distance_clustering(coords, distance_threshold)
        
        # 为每个簇分配代表位置
        unique_locations = unique_locations.copy()
        unique_locations['cluster_id'] = -1
        for cluster_id, cluster_indices in enumerate(clusters):
            for idx in cluster_indices:
                unique_locations.iloc[idx, unique_locations.columns.get_loc('cluster_id')] = cluster_id
        
        # 为每个簇选择几何中心作为代表位置
        cluster_mapping = {}
        for cluster_id in unique_locations['cluster_id'].unique():
            if cluster_id == -1:  # 跳过未分类的点
                continue
            cluster_data = unique_locations[unique_locations['cluster_id'] == cluster_id]
            
            # 计算几何中心
            center_x = cluster_data['x'].mean()
            center_y = cluster_data['y'].mean()
            
            # 选择最接近中心的点作为代表
            distances = np.sqrt((cluster_data['x'] - center_x)**2 + (cluster_data['y'] - center_y)**2)
            closest_idx = distances.idxmin()
            representative_location = cluster_data.loc[closest_idx, 'location_id']
            
            cluster_mapping[cluster_id] = representative_location
        
        # 创建映射字典
        location_mapping = {}
        for _, row in unique_locations.iterrows():
            original_loc = row['location_id']
            cluster_id = row['cluster_id']
            if cluster_id != -1:  # 只处理已分类的点
                location_mapping[original_loc] = cluster_mapping[cluster_id]
        
        # 应用映射
        df['location_id_clustered'] = df['location_id'].map(location_mapping)
        
        # 只保留整数点时间
        temp_datetime = pd.to_datetime(df['time'], format='%H:%M')
        df_filtered = df[temp_datetime.dt.minute == 0].copy()
        
        traj2seq_logger.info(f"聚类完成，处理后数据量: {len(df_filtered)}")
        
        return df_filtered