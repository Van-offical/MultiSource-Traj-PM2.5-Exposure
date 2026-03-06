from tempfile import gettempdir
import pandas as pd
import numpy as np
import os
from sklearn.metrics.pairwise import euclidean_distances
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import geopandas as gpd
from shapely.geometry import Point
import rasterio
from rasterio.plot import show
from pykrige.ok import OrdinaryKriging
from pykrige.uk import UniversalKriging
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
import warnings
warnings.filterwarnings('ignore')

# 配置项
CONFIG = {
    # 字体设置
    'font_settings': {
        'font.sans-serif': ['SimHei'],
        'axes.unicode_minus': False
    },
    
    # 文件路径设置
    'file_paths': {
        'validation_results_subfolder': '..\\Predictor\\validation_results',
        'environmental_data_subfolder': 'Data\\environmental_similarity',
        'actual_data_subfolder': '..\\Predictor\\data\\hourly',
        'station_info_subfolder': 'Data\\station_info',
        'supplementary_sites_subfolder': 'Data\\supplementary_sites',
        'interpolation_results_subfolder': 'Result\\interpolation_results',
        'evaluation_results_subfolder': 'Result\\interpolation_evaluation_results',
        'visualization_subfolder': 'Result\\visualizations',
        'batch_kriging_subfolder': 'Result\\batch_kriging_results',
        'batch_idw_subfolder': 'Result\\batch_idw_results'
    },
    
    # 插值参数设置
    'interpolation_params': {
        'idw_power': 2,
        'kriging_variogram_model': 'linear',
        'gwr_min_train_samples': 5
    },
    
    # 网格参数设置
    'grid_params': {
        'resolution': (1000.0, 1000.0)  # 1km网格
    },
    
    # 数据处理配置
    'data_processing': {
        'model_selection': 'XGBoost',  # 选择的模型
        'filter_year': 2023,      # 年份过滤
        'filter_month': 10,        # 月份过滤
        'default_start_date': '2023-10-07',  # 默认开始日期
        'default_end_date': '2023-10-13',    # 默认结束日期
        'analysis_start_date': '2023-10-14 00:00:00', # 分析开始日期
        'analysis_end_date': '2023-10-21 00:00:00',   # 分析结束日期
        'value_column': 'Actual'  # 使用的实际值列名
    }
}

# 应用字体设置
plt.rcParams.update({
    'font.sans-serif': CONFIG['font_settings']['font.sans-serif'],
    'axes.unicode_minus': CONFIG['font_settings']['axes.unicode_minus']
})

class InterpolationAnalyzer:
    def __init__(self, base_path):
        self.base_path = base_path
        # 使用配置项构建路径
        file_paths = CONFIG['file_paths']
        self.validation_results_path = os.path.join(base_path, file_paths['validation_results_subfolder'])
        self.environmental_data_path = os.path.join(base_path, file_paths['environmental_data_subfolder'])
        self.target_data_path = os.path.join(base_path, file_paths['validation_results_subfolder'])
        self.actual_data_path = os.path.join(base_path, file_paths['actual_data_subfolder'])
        self.predict_data_path = os.path.join(base_path, file_paths['validation_results_subfolder'])
        self.station_info_path = os.path.join(base_path, file_paths['station_info_subfolder'])
        
        # 设置 输出路径
        self.supplementary_sites_path = os.path.join(base_path, file_paths['supplementary_sites_subfolder'])
        self.interpolation_results_path = os.path.join(base_path, file_paths['interpolation_results_subfolder'])
        self.evaluation_results_path = os.path.join(base_path, file_paths['evaluation_results_subfolder'])
        self.visualization_path = os.path.join(base_path, file_paths['visualization_subfolder'])
        self.batch_kriging_path = os.path.join(base_path, file_paths['batch_kriging_subfolder'])
        self.batch_idw_path = os.path.join(base_path, file_paths['batch_idw_subfolder'])
        
        # 创建必要的目录
        os.makedirs(self.supplementary_sites_path, exist_ok=True)
        os.makedirs(self.interpolation_results_path, exist_ok=True)
        os.makedirs(self.evaluation_results_path, exist_ok=True)
        os.makedirs(self.visualization_path, exist_ok=True)
        
        # 初始化属性
        self.supplementary_sites = {}
        self.assigned_supplementary_values = pd.DataFrame()
        self.interpolation_data = pd.DataFrame()
        # 添加用于存储前一个时间点数据的缓存
        self.previous_valid_data = {}  # 存储前一个有效时间点的数据 {station_name: value}
        self.last_valid_date = None  # 记录最后一个有效数据的时间点
        
        # 加载数据
        self.load_data()
    
    def load_data(self):
        """加载所有必要数据"""
        print("正在加载数据...")
        
        # 1. 加载站点信息
        self.station_info = pd.read_csv(os.path.join(self.station_info_path, "station_with_grid.csv"))
        print(f"已加载 {len(self.station_info)} 个站点信息")
        
        # 3. 加载环境数据
        self.environmental_data = pd.read_csv(os.path.join(self.environmental_data_path, "grid_environmental_data.csv"))
        print(f"已加载环境数据，共 {len(self.environmental_data)} 个网格单元")
        
        # 5. 加载所有站点的预测值
        self.load_all_station_predictions()
    
    def load_all_station_predictions(self):
        """加载所有站点的预测值"""
        print("正在加载所有站点的预测值...")
        prediction_files = [f for f in os.listdir(self.validation_results_path) if f.endswith('_validation_predictions.csv')]
        
        # 从配置中获取数据处理参数
        dp_config = CONFIG['data_processing']
        model_selection = dp_config['model_selection']
        filter_year = dp_config['filter_year']
        filter_month = dp_config['filter_month']
        
        self.all_predictions = {}
        for file in prediction_files:
            station_name = file.replace('_validation_predictions.csv', '')
            file_path = os.path.join(self.validation_results_path, file)
            df = pd.read_csv(file_path)
            
            # 只保留指定年份和月份的数据
            df['Date'] = pd.to_datetime(df['Date'])
            # 取出指定模型的预测值
            model_data = df[df['Model'] == model_selection]
            
            filtered_data = model_data[model_data['Date'].dt.month == filter_month]
            filtered_data = filtered_data[filtered_data['Date'].dt.year == filter_year]
            
            if len(filtered_data) > 0:
                self.all_predictions[station_name] = filtered_data
                print(f"  已加载 {station_name}: {len(filtered_data)} 条记录")
        
        print(f"总共加载了 {len(self.all_predictions)} 个站点的预测数据")

    def get_gird_xy(self, grid_id):
        """
        根据网格ID获取坐标，返回浮点型坐标以兼容克里金插值算法
        """
        x, y = map(int, grid_id.split('_'))
        return float(x), float(y)
    
    def x_y_to_grid_id(self, x, y):
        return f"{x}_{y}"

    def find_supplementary_sites(self):
        """为每个站点找到最相似的无站点区域作为模拟补充站点"""
        print("正在为每个站点寻找最相似的无站点区域...")
        if self.station_info.empty:
            print("警告: 站点信息为空")
            return pd.DataFrame()
        else:
            self.supplementary_sites = self.station_info
            print(f"已为 {len(self.supplementary_sites)} 个站点找到补充站点")
            return self.supplementary_sites
        
    
    def assign_values_to_supplementary_sites(self):
        """为补充站点分配预测值"""
        print("正在为补充站点分配预测值...")
        
        # 为每个补充站点分配值
        self.assigned_supplementary_values = {}
        for _, info in self.supplementary_sites.iterrows():
            station_grid_id = info['grid_id']
            station_name = info['station_name']
            supplementary_grid_id = info['similar_grid_id']
            assigned_values = []
            if station_name in self.station_info['station_name'].values:
                # 获取该站点的预测值
                station_data = self.all_predictions[station_name]
                if not station_data.empty:
                    for _, row in station_data.iterrows():
                        assigned_values.append({
                            'Date': row['Date'].strftime('%Y-%m-%d %H:%M:%S'),
                            'Grid_id': supplementary_grid_id,
                            'Actual': row['Actual'],
                            'Predicted': row['Predicted'],
                            'Source_Station_Name': station_name
                        })
            self.assigned_supplementary_values[supplementary_grid_id] = pd.DataFrame(assigned_values)
        print(f"已为{len(self.supplementary_sites)}个补充站点分配预测值")
        return self.assigned_supplementary_values
    
    def prepare_interpolation_data(self, target_grid_id, date_str=None):
        """准备插值所需的数据（包含原始站点和补充站点）"""
        # print(f"正在准备{date_str}的插值数据...")
        
        # 收集所有用于插值的点（原始站点 + 补充站点）
        interpolation_points = []
        
        # 添加原始站点
        for _, station_row in self.station_info.iterrows():
            station_name = station_row['station_name']
            station_grid_id = station_row['grid_id']
            if station_grid_id == target_grid_id:
                continue

            # lng = station_row['sta_lng']
            # lat = station_row['sta_lat']
            # 获取该站点的网格坐标
            lng, lat = self.get_gird_xy(station_grid_id)
            
            # 获取该站点的预测值
            station_data = self.all_predictions[station_name]               
            
            if not station_data.empty:
                # 如果有指定日期的数据，则使用该日期的数据，否则使用平均值
                if date_str:
                    filtered_data = station_data[station_data['Date'] == date_str]
                    if not filtered_data.empty:
                        value = filtered_data[CONFIG['data_processing']['value_column']].iloc[0]  # 取该日期的具体值
                    else:
                        # 如果指定日期没有数据，使用平均值
                        value = station_data[CONFIG['data_processing']['value_column']].mean()
                else:
                    value = station_data[CONFIG['data_processing']['value_column']].mean()   # 使用平均值
                interpolation_points.append({
                    'lng': lng,
                    'lat': lat,
                    'value': value,
                    'type': 'original_station',
                    'Source_Name': station_name
                })
        
        # 添加补充站点
        for _, supplementary_site in self.supplementary_sites.iterrows():
            grid_id = supplementary_site['similar_grid_id']
            if grid_id == target_grid_id:
                continue
            lng, lat = self.get_gird_xy(grid_id)
            supplementary_site_data = self.assigned_supplementary_values[grid_id]
            if not supplementary_site_data.empty:
                if date_str:
                    filtered_data = supplementary_site_data[supplementary_site_data['Date'] == date_str]
                    if not filtered_data.empty:
                        value = filtered_data[CONFIG['data_processing']['value_column']].iloc[0]  # 取该日期的具体值
                    else:
                        # 如果指定日期没有数据，使用平均值
                        value = supplementary_site_data[CONFIG['data_processing']['value_column']].mean()
                else:
                    value = supplementary_site_data[CONFIG['data_processing']['value_column']].mean()  # 使用平均值
                interpolation_points.append({
                    'lng': lng,
                    'lat': lat,
                    'value': value,
                    'type': 'supplementary_station',
                    'Source_Name': grid_id
                })
        
        self.interpolation_data = pd.DataFrame(interpolation_points)
        # print(f"准备了 {len(self.interpolation_data)} 个插值点")
        return self.interpolation_data
    
    def prepare_interpolation_data_without_supplementary(self, target_grid_id, date_str=None):
        print("正在准备不包含补充站点的插值数据...")
        
        # 收集所有用于插值的点（原始站点 + 补充站点）
        interpolation_points = []
        
        # 添加原始站点
        for _, station_row in self.station_info.iterrows():
            station_name = station_row['station_name']
            station_grid_id = station_row['grid_id']
            if station_grid_id == target_grid_id:
                continue
            # lng = station_row['sta_lng']
            # lat = station_row['sta_lat']
            # 获取该站点的网格坐标
            lng, lat = self.get_gird_xy(station_grid_id)
            
            # 获取该站点的预测值
            station_data = self.all_predictions[station_name]               
            
            if not station_data.empty:
                # 如果有指定日期的数据，则使用该日期的数据，否则使用平均值
                if date_str:
                    filtered_data = station_data[station_data['Date'] == pd.to_datetime(date_str)]
                    if not filtered_data.empty:
                        value = filtered_data[CONFIG['data_processing']['value_column']].iloc[0]  # 取该日期的具体值
                    else:
                        # 如果指定日期没有数据，使用平均值
                        value = station_data[CONFIG['data_processing']['value_column']].mean()
                else:
                    value = station_data[CONFIG['data_processing']['value_column']].mean()   # 使用平均值
                interpolation_points.append({
                    'lng': lng,
                    'lat': lat,
                    'value': value,
                    'type': 'original_station',
                    'Source_Name': station_name
                })
        
        self.interpolation_data_without_supplementary = pd.DataFrame(interpolation_points)
        
        print(f"准备了 {len(self.interpolation_data_without_supplementary)} 个插值点（不含补充站点）")
        return self.interpolation_data_without_supplementary
    
    def perform_idw_interpolation(self, target_lng, target_lat, power=None, data_source=None):
        """执行IDW插值"""
        # 如果未指定power参数，则使用配置中的默认值
        if power is None:
            power = CONFIG['interpolation_params']['idw_power']
        
        # 确定使用哪个数据源
        if data_source is None or data_source.empty:
            data_source = self.interpolation_data
        
        # 计算距离
        distances = np.sqrt(
            (data_source['lng'] - target_lng)**2 + 
            (data_source['lat'] - target_lat)**2
        )
        
        # 避免除零错误
        distances = np.where(distances == 0, 1e-10, distances)
        
        # 计算权重
        weights = 1 / (distances ** power)
        
        # 计算加权平均值
        interpolated_value = np.sum(weights * data_source['value']) / np.sum(weights)
        
        return interpolated_value
    
    def perform_kriging_interpolation(self, target_lng, target_lat, data_source):
        """执行普通克里金插值"""
        # 确定使用哪个数据源
        if data_source is None:
            return np.nan
        
        # 准备数据并确保正确的数据类型
        lons = data_source['lng'].astype(float).values
        lats = data_source['lat'].astype(float).values
        values = data_source['value'].astype(float).values
        
        # 创建普通克里金对象
        try:
            OK = OrdinaryKriging(
                lons, 
                lats, 
                values, 
                variogram_model=CONFIG['interpolation_params']['kriging_variogram_model'],
                verbose=False,
                enable_plotting=False
            )
            
            # 执行插值
            z, ss = OK.execute('points', np.array([float(target_lng)]), np.array([float(target_lat)]))
            return float(z[0])
        except Exception as e:
            print(f"克里金插值失败: {e}")
            # 如果克里金插值失败，回退到IDW
            return self.perform_idw_interpolation(target_lng, target_lat)
    
    def perform_gwr_interpolation(self, target_lng, target_lat, target_grid_id, date_str=None, data_source=None):
        """
        执行地理加权回归 (GWR) 插值
        :param target_lng: 目标网格 x 坐标（这里其实是 row_idx）
        :param target_lat: 目标网格 y 坐标（这里其实是 col_idx）
        :param target_grid_id: 目标 grid_id（用于获取协变量）
        :param date_str: 日期字符串，用于获取该时刻的真实 PM2.5
        :param data_source: 包含 'lng', 'lat', 'Source_Name' 的 DataFrame（原始或补充站点）
        :return: 预测的 PM2.5 值
        """
        if data_source is None or data_source.empty:
            print("GWR: 数据源为空，返回 NaN")
            return np.nan

        # --- 1. 获取目标网格的协变量 ---
        target_env = self.environmental_data[self.environmental_data['grid_id'] == target_grid_id]
        if target_env.empty:
            print(f"GWR: 未找到目标网格 {target_grid_id} 的环境数据")
            return np.nan
        target_X_raw = target_env.drop(columns=['grid_id']).values  # shape: (1, n_features)
        # 确保 target_X 是二维数组，符合 GWR 模型要求
        target_X = target_X_raw.reshape(1, -1) if target_X_raw.ndim == 1 else target_X_raw

        # --- 2. 构建训练集 (y: PM2.5, X: 协变量, coords: (x,y)) ---
        train_coords = []
        train_y = []
        train_X = []

        for _, row in data_source.iterrows():
            source_name = row['Source_Name']
            point_x, point_y = row['lng'], row['lat']  # 注意：这里其实是 grid 的 row/col

            # 获取该点对应的 grid_id
            grid_id = self.x_y_to_grid_id(point_x, point_y)

            # 获取环境协变量
            env_row = self.environmental_data[self.environmental_data['grid_id'] == grid_id]
            if env_row.empty:
                continue

            # 获取 PM2.5 真实值（按 date_str）
            pm25_val = None
            if row['type'] == 'original_station':
                if source_name in self.all_predictions:
                    pred_df = self.all_predictions[source_name]
                    if date_str:
                        matched = pred_df[pred_df['Date'] == pd.to_datetime(date_str)]
                        if not matched.empty:
                            pm25_val = matched.iloc[0][CONFIG['interpolation_params']['pm25_column_name']]
                        else:
                            pm25_val = pred_df[CONFIG['interpolation_params']['pm25_column_name']].mean()
                    else:
                        pm25_val = pred_df[CONFIG['interpolation_params']['pm25_column_name']].mean()
            else:
                # 补充站点：从 assigned_supplementary_values 中取
                sup_df = self.assigned_supplementary_values.get(grid_id, pd.DataFrame())
                if not sup_df.empty:
                    if date_str:
                        matched = sup_df[sup_df['Date'] == date_str]
                        if not matched.empty:
                            pm25_val = matched.iloc[0][CONFIG['interpolation_params']['pm25_column_name']]
                        else:
                            pm25_val = sup_df[CONFIG['interpolation_params']['pm25_column_name']].mean()
                    else:
                        pm25_val = sup_df[CONFIG['interpolation_params']['pm25_column_name']].mean()

            if pm25_val is None or np.isnan(pm25_val):
                continue

            # 收集数据
            train_coords.append((point_x, point_y))
            train_y.append(pm25_val)
            train_X.append(env_row.drop(columns=['grid_id']).values.flatten())

        if len(train_y) < CONFIG['interpolation_params']['gwr_min_train_samples']:
            print(f"GWR: 训练样本不足 ({len(train_y)} < {CONFIG['interpolation_params']['gwr_min_train_samples']})")
            return np.nan

        # 转换为 numpy array
        train_y = np.array(train_y).reshape(-1, 1)
        train_X = np.array(train_X)
        train_coords = list(train_coords)

        # --- 3. 自动选择带宽 ---
        try:
            # 对于较小的数据集，使用更保守的方法选择带宽
            n_obs = len(train_y)
            if n_obs <= 20:
                # 当数据点较少时，使用固定的带宽
                bw = min(18, len(train_y) - 1)  # 使用大约80%的数据点作为带宽
            else:
                sel_bw = Sel_BW(train_coords, train_y, train_X)
                bw = sel_bw.search(criterion='AICc')
                if bw < 2:
                    bw = max(2, len(train_y) // 3)  # 防止带宽过小
        except Exception as e:
            print(f"GWR 带宽选择失败: {e}")
            return np.nan

        # --- 4. 拟合 GWR 模型 ---
        try:
            gwr_model = GWR(train_coords, train_y, train_X, bw=bw, kernel='bisquare')
            gwr_results = gwr_model.fit()
        except Exception as e:
            print(f"GWR 模型拟合失败: {e}")
            return np.nan

        # --- 5. 预测目标点 ---
        try:
            target_coords = np.array([[target_lng, target_lat]])  # 确保是二维数组
            pred_result = gwr_model.predict(target_coords, target_X)
            # GWR预测结果通常存储在 fitted_values 或 residuals 中
            # 对于单个点的预测，我们需要从结果对象中正确提取
            if hasattr(pred_result, 'predy'):
                predicted_pm25 = float(pred_result.predy[0][0])
            elif hasattr(pred_result, 'fitted_values'):
                predicted_pm25 = float(pred_result.fitted_values[0])
            else:
                # 如果无法获取预测值，尝试另一种方式
                predicted_pm25 = float(pred_result[0])  # 直接访问预测结果
            if np.isnan(predicted_pm25) or np.isinf(predicted_pm25):
                raise ValueError("预测值无效")
            return predicted_pm25
        except Exception as e:
            print(f"GWR 预测失败: {e}，回退到 IDW")
            return self.perform_idw_interpolation(target_lng, target_lat, data_source=data_source)
    
    def interpolate_for_target_by_date(self, date_str, grid_id, use_supplementary=True):
        """对指定区域进行按天插值计算"""
        print(f"正在对{grid_id}区域进行{date_str}的插值计算...")
        # 获取该站点的网格坐标
        target_lng, target_lat = self.get_gird_xy(grid_id)

        # 根据日期更新插值数据
        if use_supplementary:
            self.prepare_interpolation_data(target_grid_id=grid_id, date_str=date_str)
        else:
            self.prepare_interpolation_data_without_supplementary(target_grid_id=grid_id, date_str=date_str)
        if self.interpolation_data.empty and self.interpolation_data_without_supplementary.empty:
            return None
        
        # 执行三种插值方法
        # idw_result = self.perform_idw_interpolation(target_lng, target_lat)
        kriging_result = self.perform_kriging_interpolation(target_lng, target_lat, self.interpolation_data if use_supplementary else self.interpolation_data_without_supplementary)
        # gwr_result = self.perform_gwr_interpolation(target_lng, target_lat, grid_id, date_str, self.interpolation_data if use_supplementary else self.interpolation_data_without_supplementary)
        
        # 创建结果DataFrame，确保提供索引
        interpolation_results = pd.DataFrame({
            'Date': [date_str],
            'grid_id': [grid_id],
            'kriging_predicted_pm25': [kriging_result],
            # 'gwr_predicted_pm25': [gwr_result],
        })
        
        return interpolation_results

    def interpolate_for_target_by_date_range(self, grid_id, start_date=None, end_date=None, use_supplementary=True):
        """对指定区域进行插值计算（按天计算）"""
        # 如果未指定日期，则使用配置中的默认值
        if start_date is None:
            start_date = CONFIG['data_processing']['default_start_date']
        if end_date is None:
            end_date = CONFIG['data_processing']['default_end_date']
        
        print(f"正在对{grid_id}区域进行{start_date}至{end_date}的插值计算...")
        
        # 获取指定日期范围内的所有小时日期
        dates = pd.date_range(start=start_date, end=end_date, freq='h')
        
        # 存储每天的插值结果
        all_results = []
        
        # 按天进行插值计算
        for date in dates:
            date_str = date.strftime('%Y-%m-%d %H:%M:%S')
            # 执行按天插值
            date_results = self.interpolate_for_target_by_date(date_str, grid_id, use_supplementary)
            if date_results is not None:
                all_results.append(date_results)
        
        # 合并所有结果
        interpolation_results = pd.concat(all_results, ignore_index=True)
        
        # 保存插值结果
        if use_supplementary:
            interpolation_results.to_csv(
                os.path.join(self.interpolation_results_path, f"{grid_id}_interpolation_results.csv"),
                index=False
            )
        else:
            interpolation_results.to_csv(
                os.path.join(self.interpolation_results_path, f"{grid_id}_interpolation_results_without_supplementary.csv"),
                index=False
            )
        
        print("插值结果已保存")
        return interpolation_results
    
    def evaluate_results(self, grid_id):
        """评估插值结果"""
        print(f"正在对{grid_id}区域评估插值结果...")
        interpolation_results_with_sup = []
        interpolation_results_without_sup = []
        
        # 加载插值结果（使用补充站点）
        interpolation_results_with_sup_file = os.path.join(self.interpolation_results_path, f"{grid_id}_interpolation_results.csv")
        if os.path.exists(interpolation_results_with_sup_file):
            interpolation_results_with_sup = pd.read_csv(
                interpolation_results_with_sup_file
            )
        # 加载插值结果（不使用补充站点）
        interpolation_results_without_sup_file = os.path.join(self.interpolation_results_path, f"{grid_id}_interpolation_results_without_supplementary.csv")
        if os.path.exists(interpolation_results_without_sup_file):
            interpolation_results_without_sup = pd.read_csv(interpolation_results_without_sup_file)
        if interpolation_results_without_sup.empty and interpolation_results_with_sup.empty:
            print(f"未找到{grid_id}区域的任何插值结果文件")
            return
        # 重命名列名
        if not interpolation_results_with_sup.empty:
            interpolation_results_with_sup.rename(columns={'kriging_predicted_pm25': 'kriging_predicted_pm25_sup'}, inplace=True)
            interpolation_results_with_sup.rename(columns={'gwr_predicted_pm25': 'gwr_predicted_pm25_sup'}, inplace=True)
            interpolation_results_with_sup.rename(columns={'idw_predicted_pm25': 'idw_predicted_pm25_sup'}, inplace=True)
        if not interpolation_results_without_sup.empty:
            interpolation_results_without_sup.rename(columns={'kriging_predicted_pm25': 'kriging_predicted_pm25_without_sup'}, inplace=True)
            interpolation_results_without_sup.rename(columns={'gwr_predicted_pm25': 'gwr_predicted_pm25_without_sup'}, inplace=True)
            interpolation_results_without_sup.rename(columns={'idw_predicted_pm25': 'idw_predicted_pm25_without_sup'}, inplace=True)
        # 合并两种插值结果
        if not interpolation_results_with_sup.empty and not interpolation_results_without_sup.empty:
            interpolation_results = pd.merge(interpolation_results_with_sup, interpolation_results_without_sup, on=['Date', 'grid_id'], how='outer')
        elif not interpolation_results_with_sup.empty:
            interpolation_results = interpolation_results_with_sup
        else:
            interpolation_results = interpolation_results_without_sup
        
        # 获取target站点数据
        # 首先找到对应grid_id的站点名称
        target_station_row = self.station_info[self.station_info['grid_id'] == grid_id]
        if target_station_row.empty:
            print(f"未找到grid_id为{grid_id}的站点信息")
            return None, None  # 返回两个空值以匹配预期的返回格式
        
        target_station_name = target_station_row.iloc[0]['station_name']
        actual_data = self.all_predictions[target_station_name]
        # 取出对应时间范围真实值与插值结果合并为一个df
        if not interpolation_results.empty:
            interpolation_results['Date'] = pd.to_datetime(interpolation_results['Date'])
            actual_data['Date'] = pd.to_datetime(actual_data['Date'])
            interpolation_results = pd.merge(interpolation_results, actual_data, on=['Date'], how='left')
        
        
        # 计算误差指标
        evaluation_metrics = []
        
        for date in interpolation_results['Date'].unique():
            daily_data = interpolation_results[interpolation_results['Date'] == date]
            
            for method in ['kriging_predicted_pm25_sup', 'kriging_predicted_pm25_without_sup', 'idw_predicted_pm25_sup', 'idw_predicted_pm25_without_sup', 'gwr_predicted_pm25_sup', 'gwr_predicted_pm25_without_sup']:
                if method not in daily_data.columns:
                    continue
                if len(daily_data) > 0:
                    predicted_val = daily_data[method].iloc[0]
                    true_val = daily_data['Actual'].iloc[0]
                    
                    # 计算误差指标
                    absolute_error = abs(predicted_val - true_val)
                    squared_error = (predicted_val - true_val) ** 2
                    
                    evaluation_metrics.append({
                        'date': date,
                        'method': method,
                        'predicted_value': predicted_val,
                        'true_value': true_val,
                        'absolute_error': absolute_error,
                        'squared_error': squared_error
                    })
        
        # 转换为DataFrame
        metrics_df = pd.DataFrame(evaluation_metrics)
        
        # 计算总体RMSE, MAE, R2
        overall_metrics = []
        for method in metrics_df['method'].unique():
            method_data = metrics_df[metrics_df['method'] == method]
            
            mae = method_data['absolute_error'].mean()
            rmse = np.sqrt(method_data['squared_error'].mean())
            
            # 计算R2
            true_vals = method_data['true_value']
            pred_vals = method_data['predicted_value']
            ss_res = np.sum((true_vals - pred_vals) ** 2)
            ss_tot = np.sum((true_vals - np.mean(true_vals)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            overall_metrics.append({
                'method': method,
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2
            })
        
        overall_metrics_df = pd.DataFrame(overall_metrics)
        
        # 保存详细的每日评估结果
        metrics_df.to_csv(
            os.path.join(self.evaluation_results_path, f"{grid_id}_evaluation_results.csv"),
            index=False
        )
        
        # 保存总体评估结果
        overall_metrics_df.to_csv(
            os.path.join(self.evaluation_results_path, f"{grid_id}_overall_evaluation_metrics.csv"),
            index=False
        )
        
        print("按天评估完成，结果已保存。")
        return metrics_df, overall_metrics_df
    
    def create_visualizations(self, grid_id, metrics_df, overall_metrics_df):
        """创建可视化图表"""
        print("正在创建可视化图表...")
        
        # 设置中文字体
        plt.rcParams.update({
            'font.sans-serif': CONFIG['font_settings']['font.sans-serif'],
            'axes.unicode_minus': CONFIG['font_settings']['axes.unicode_minus']
        })
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{grid_id}插值结果分析', fontsize=16)
        
        # 图表1: 总体误差指标对比 (MAE, RMSE, R2)
        methods = overall_metrics_df['method']
        mae_values = overall_metrics_df['MAE']
        rmse_values = overall_metrics_df['RMSE']
        r2_values = overall_metrics_df['R2']
        
        x = np.arange(len(methods))
        width = 0.25
        
        axes[0, 0].bar(x - width, mae_values, width, label='MAE', color='skyblue')
        axes[0, 0].bar(x, rmse_values, width, label='RMSE', color='lightcoral')
        axes[0, 0].bar(x + width, r2_values, width, label='R²', color='lightgreen')
        
        axes[0, 0].set_xlabel('插值方法')
        axes[0, 0].set_ylabel('误差值')
        axes[0, 0].set_title('总体误差指标对比')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # 图表2: 各方法R2值
        bars = axes[0, 1].bar(methods, r2_values, color=['skyblue', 'lightcoral', 'lightgreen'])
        axes[0, 1].set_xlabel('插值方法')
        axes[0, 1].set_ylabel('R²值')
        axes[0, 1].set_title('各方法决定系数(R²)对比')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, r2 in zip(bars, r2_values):
            height = bar.get_height()
            axes[0, 1].annotate(f'{r2:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom')
        
        # 图表3: 每日预测值变化趋势 (以IDW和IDW_NoSup为例)
        # 取前30天的数据作为示例
        idw_data = metrics_df[metrics_df['method'] =='kriging_predicted_pm25_sup']
        idw_nosup_data = metrics_df[metrics_df['method'] == 'kriging_predicted_pm25_without_sup']
        dates = pd.to_datetime(idw_data['date'])
        predicted_values = idw_data['predicted_value']
        predicted_values_nosup = idw_nosup_data['predicted_value'] if not idw_nosup_data.empty else []
        true_values = idw_data['true_value']
        
        axes[1, 0].plot(dates, predicted_values, marker='o', label='Kriging(含补充站点)', color='skyblue')
        if len(predicted_values_nosup) > 0:
            axes[1, 0].plot(dates, predicted_values_nosup, marker='s', label='Kriging(不含补充站点)', color='orange')
        axes[1, 0].plot(dates, true_values, marker='^', label='真实值', color='red')
        axes[1, 0].set_xlabel('日期')
        axes[1, 0].set_ylabel('PM2.5浓度')
        axes[1, 0].set_title('Kriging方法每日预测值变化趋势')
        axes[1, 0].legend()
        axes[1, 0].grid(axis='y', alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 图表4: 各方法每日平均绝对误差趋势
        dates_all = metrics_df['date'].unique()
        methods_in_data = metrics_df['method'].unique()
        
        # 定义颜色映射
        colors = {
            'kriging_predicted_pm25_sup': 'skyblue',
            'kriging_predicted_pm25_without_sup': 'lightcoral',
            'gwr_predicted_pm25_sup': 'lightgreen',
            'gwr_predicted_pm25_without_sup': 'orange',
            'idw_predicted_pm25_sup': 'purple',
            'idw_predicted_pm25_without_sup': 'brown'
        }
        
        # 绘制每种方法的MAE趋势
        for method in methods_in_data:
            mae_values = []
            for date in dates_all:
                method_data = metrics_df[(metrics_df['method'] == method) & (metrics_df['date'] == date)]
                if not method_data.empty:
                    mae_values.append(method_data['absolute_error'].iloc[0])
                else:
                    mae_values.append(None)
            
            # 过滤掉None值
            filtered_dates = [dates_all[i] for i in range(len(mae_values)) if mae_values[i] is not None]
            filtered_mae = [mae for mae in mae_values if mae is not None]
            
            if filtered_mae:
                axes[1, 1].plot(filtered_dates, filtered_mae, marker='o', label=method, 
                               color=colors.get(method, 'gray'))
        
        axes[1, 1].set_xlabel('日期')
        axes[1, 1].set_ylabel('平均绝对误差')
        axes[1, 1].set_title('各方法每日平均绝对误差趋势')
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # 保存图表
        visualization_path = os.path.join(self.visualization_path, f"{grid_id}_interpolation_analysis.png")
        plt.savefig(visualization_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"可视化图表已保存至: {visualization_path}")

    # 对所有站点对应网格插值并分析
    def analyze_all_grids(self, start_date, end_date):

        grid_ids = self.station_info['grid_id'].unique()
        for grid_id in grid_ids:
            print(f"正在插值并分析网格 {grid_id}...")
            # 4. 执行插值（使用补充站点）
            interpolation_results = self.interpolate_for_target_by_date_range(
                grid_id,
                start_date, 
                end_date
            )
            
            # 5. 执行插值（不使用补充站点）
            interpolation_results_without_supplementary = self.interpolate_for_target_by_date_range(
                grid_id,
                start_date, 
                end_date,
                use_supplementary=False
            )
            
            # 6. 评估结果
            metrics_df, overall_metrics_df = self.evaluate_results(grid_id)
            
            # 7. 生成可视化图表
            self.create_visualizations(grid_id, metrics_df, overall_metrics_df)
            
            print(f"网格 {grid_id} 分析完成")
    
    def perform_batch_kriging(self, date_str, region_size=(90, 120)):
        """
        对指定时间点，基于所有观测点拟合一次OK模型，并预测整个区域
        """
        # 1. 准备所有观测点数据（原始 + 补充站点）
        all_points = []
        missing_data_stations = []  # 记录缺失数据的站点
        
        # 原始站点
        for _, row in self.station_info.iterrows():
            station_name = row['station_name']
            grid_id = row['grid_id']
            x, y = self.get_gird_xy(grid_id)
            if station_name in self.all_predictions:
                pred_df = self.all_predictions[station_name]
                matched = pred_df[pred_df['Date'] == pd.to_datetime(date_str)]
                if not matched.empty:
                    val = matched.iloc[0][CONFIG['data_processing']['value_column']]
                    all_points.append([x, y, val])
                else:
                    # 尝试使用前一个时间点的数据
                    if station_name in self.previous_valid_data:
                        val = self.previous_valid_data[station_name]
                        all_points.append([x, y, val])
                        missing_data_stations.append(station_name)
                    else:
                        # 如果没有前一个时间点的数据，使用该站点的平均值
                        avg_val = pred_df[CONFIG['data_processing']['value_column']].dropna().mean()
                        if not pd.isna(avg_val):
                            all_points.append([x, y, avg_val])
                            missing_data_stations.append(station_name)
        
        # 补充站点（如果需要）
        for _, sup_row in self.supplementary_sites.iterrows():
            grid_id = sup_row['similar_grid_id']
            x, y = self.get_gird_xy(grid_id)
            sup_df = self.assigned_supplementary_values.get(grid_id, pd.DataFrame())
            if not sup_df.empty:
                matched = sup_df[sup_df['Date'] == date_str]
                if not matched.empty:
                    val = matched.iloc[0][CONFIG['data_processing']['value_column']]
                    all_points.append([x, y, val])
                else:
                    # 尝试使用前一个时间点的数据
                    if grid_id in self.previous_valid_data:
                        val = self.previous_valid_data[grid_id]
                        all_points.append([x, y, val])
                        missing_data_stations.append(f"sup_{grid_id}")
                    else:
                        # 如果没有前一个时间点的数据，使用该站点的平均值
                        avg_val = sup_df[CONFIG['data_processing']['value_column']].dropna().mean()
                        if not pd.isna(avg_val):
                            all_points.append([x, y, avg_val])
                            missing_data_stations.append(f"sup_{grid_id}")

        if len(all_points) < 3:
            print(f"时间 {date_str} 观测点不足，跳过")
            return np.full(region_size, np.nan)

        # 更新前一个时间点的数据缓存
        for point in all_points:
            x, y, val = point
            # 找到对应的站点名称
            for _, row in self.station_info.iterrows():
                station_name = row['station_name']
                grid_id = row['grid_id']
                px, py = self.get_gird_xy(grid_id)
                if abs(px - x) < 1e-6 and abs(py - y) < 1e-6:
                    self.previous_valid_data[station_name] = val
                    break
            # 检查是否是补充站点
            for _, sup_row in self.supplementary_sites.iterrows():
                grid_id = sup_row['similar_grid_id']
                px, py = self.get_gird_xy(grid_id)
                if abs(px - x) < 1e-6 and abs(py - y) < 1e-6:
                    self.previous_valid_data[grid_id] = val
                    break

        if missing_data_stations:
            print(f"时间 {date_str} 部分站点数据缺失，使用前一个时间点数据填充: {missing_data_stations}")

        points = np.array(all_points, dtype=np.float64)
        x_obs, y_obs, z_obs = points[:, 0], points[:, 1], points[:, 2]
        x_obs = x_obs.astype(float)
        y_obs = y_obs.astype(float)
        z_obs = z_obs.astype(float)

        try:
            # 拟合一次模型
            OK = OrdinaryKriging(
                y_obs, x_obs, z_obs,
                variogram_model='linear',
                nlags=30,                      
                weight=True,                   
                verbose=False
            )

            # 定义整个区域的网格
            rows, cols = region_size
            grid_x = [float(i) for i in range(1, rows + 1)]  # x方向对应列数
            grid_y = [float(i) for i in range(1, cols + 1)]  # y方向对应行数
            
            # 批量预测
            z_pred, _ = OK.execute('grid', grid_y, grid_x)  # shape: (len(grid_y), len(grid_x)) = (rows, cols)
            return z_pred  # 直接返回 (rows, cols)，无需转置

        except Exception as e:
            print(f"克里金批量预测失败: {e}")
            return np.full(region_size, np.nan)

    def perform_batch_idw(self, date_str, region_size=(90, 120), power=None):
        """
        对指定时间点，基于所有观测点执行批量IDW插值
        """
        # 使用配置中的默认IDW幂参数，如果未指定
        if power is None:
            power = CONFIG['interpolation_params']['idw_power']
        
        # 1. 准备所有观测点数据（原始 + 补充站点）
        all_points = []
        missing_data_stations = []  # 记录缺失数据的站点
        
        # 原始站点
        for _, row in self.station_info.iterrows():
            station_name = row['station_name']
            grid_id = row['grid_id']
            x, y = self.get_gird_xy(grid_id)
            if station_name in self.all_predictions:
                pred_df = self.all_predictions[station_name]
                matched = pred_df[pred_df['Date'] == pd.to_datetime(date_str)]
                if not matched.empty:
                    val = matched.iloc[0][CONFIG['data_processing']['value_column']]
                    all_points.append([x, y, val])
                else:
                    # 尝试使用前一个时间点的数据
                    if station_name in self.previous_valid_data:
                        val = self.previous_valid_data[station_name]
                        all_points.append([x, y, val])
                        missing_data_stations.append(station_name)
                    else:
                        # 如果没有前一个时间点的数据，使用该站点的平均值
                        avg_val = pred_df[CONFIG['data_processing']['value_column']].dropna().mean()
                        if not pd.isna(avg_val):
                            all_points.append([x, y, avg_val])
                            missing_data_stations.append(station_name)
        
        # 补充站点（如果需要）
        for _, sup_row in self.supplementary_sites.iterrows():
            grid_id = sup_row['similar_grid_id']
            x, y = self.get_gird_xy(grid_id)
            sup_df = self.assigned_supplementary_values.get(grid_id, pd.DataFrame())
            if not sup_df.empty:
                matched = sup_df[sup_df['Date'] == date_str]
                if not matched.empty:
                    val = matched.iloc[0][CONFIG['data_processing']['value_column']]
                    all_points.append([x, y, val])
                else:
                    # 尝试使用前一个时间点的数据
                    if grid_id in self.previous_valid_data:
                        val = self.previous_valid_data[grid_id]
                        all_points.append([x, y, val])
                        missing_data_stations.append(f"sup_{grid_id}")
                    else:
                        # 如果没有前一个时间点的数据，使用该站点的平均值
                        avg_val = sup_df[CONFIG['data_processing']['value_column']].dropna().mean()
                        if not pd.isna(avg_val):
                            all_points.append([x, y, avg_val])
                            missing_data_stations.append(f"sup_{grid_id}")
        
        if len(all_points) < 1:  # IDW只需要一个点即可插值
            print(f"时间 {date_str} 观测点不足，跳过")
            return np.full(region_size, np.nan)

        # 更新前一个时间点的数据缓存
        for point in all_points:
            x, y, val = point
            # 找到对应的站点名称
            for _, row in self.station_info.iterrows():
                station_name = row['station_name']
                grid_id = row['grid_id']
                px, py = self.get_gird_xy(grid_id)
                if abs(px - x) < 1e-6 and abs(py - y) < 1e-6:
                    self.previous_valid_data[station_name] = val
                    break
            # 检查是否是补充站点
            for _, sup_row in self.supplementary_sites.iterrows():
                grid_id = sup_row['similar_grid_id']
                px, py = self.get_gird_xy(grid_id)
                if abs(px - x) < 1e-6 and abs(py - y) < 1e-6:
                    self.previous_valid_data[grid_id] = val
                    break

        if missing_data_stations:
            print(f"时间 {date_str} 部分站点数据缺失，使用前一个时间点数据填充: {missing_data_stations}")

        points = np.array(all_points, dtype=np.float64)
        x_obs, y_obs, z_obs = points[:, 0], points[:, 1], points[:, 2]
        x_obs = x_obs.astype(float)
        y_obs = y_obs.astype(float)
        z_obs = z_obs.astype(float)

        try:
            # 定义整个区域的网格
            rows, cols = region_size
            # 创建目标网格坐标
            target_x_coords, target_y_coords = np.meshgrid(np.arange(1, rows + 1), np.arange(1, cols + 1), indexing='ij')
            
            # 计算所有网格点到所有观测点的距离矩阵
            # target_x_coords.shape = (rows, cols), x_obs.shape = (n_points,)
            # 通过广播机制计算距离
            dist_x = target_x_coords[:, :, np.newaxis] - x_obs[np.newaxis, np.newaxis, :]  # (rows, cols, n_points)
            dist_y = target_y_coords[:, :, np.newaxis] - y_obs[np.newaxis, np.newaxis, :]  # (rows, cols, n_points)
            distances = np.sqrt(dist_x**2 + dist_y**2)  # (rows, cols, n_points)
            
            # 避免除零错误
            distances = np.where(distances == 0, 1e-10, distances)
            
            # 计算权重
            weights = 1 / (distances ** power)  # (rows, cols, n_points)
            
            # 计算加权平均值
            weighted_sum = np.sum(weights * z_obs[np.newaxis, np.newaxis, :], axis=2)  # (rows, cols)
            weight_sum = np.sum(weights, axis=2)  # (rows, cols)
            
            z_pred = weighted_sum / weight_sum  # (rows, cols)

            return z_pred

        except Exception as e:
            print(f"IDW批量预测失败: {e}")
            return np.full(region_size, np.nan)

    def perform_batch_idw_for_time_range(self, start_date, end_date, region_size=(90, 120), power=None):
        """
        对指定时间范围，对每个时间点执行批量IDW插值
        """
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        for date_str in date_range.strftime('%Y-%m-%d %H:%M:%S'):
            print(f"正在处理时间 {date_str} 的批量IDW插值...")
            z_pred = self.perform_batch_idw(date_str, region_size, power)
            
            # 保存结果为csv - 清理日期字符串以用于文件名
            df = pd.DataFrame(z_pred)
            filename_safe_date = date_str.replace(':', '-').replace(' ', '_')
            df.to_csv(os.path.join(self.batch_idw_path, f"{filename_safe_date}_idw.csv"), index=False, header=False)
            print(f"时间 {date_str} 的批量IDW插值完成")

    def perform_batch_kriging_for_time_range(self, start_date, end_date, region_size=(90, 120)):
        """
        对指定时间范围，对每个时间点执行批量克里金插值
        """
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        for date_str in date_range.strftime('%Y-%m-%d %H:%M:%S'):
            print(f"正在处理时间 {date_str} 的批量克里金插值...")
            z_pred = self.perform_batch_kriging(date_str, region_size)
            
            # 保存结果为csv - 清理日期字符串以用于文件名
            df = pd.DataFrame(z_pred)
            filename_safe_date = date_str.replace(':', '-').replace(' ', '_')
            df.to_csv(os.path.join(self.batch_kriging_path, f"{filename_safe_date}_kriging.csv"), index=False, header=False)
            print(f"时间 {date_str} 的批量克里金插值完成")


def main():
    # 设置基础路径
    base_path = "../.."
    
    # 创建分析器实例
    analyzer = InterpolationAnalyzer(base_path)
    
    # 执行分析步骤
    print("=" * 50)
    print("开始民族大道182号PM2.5插值分析")
    print("=" * 50)
    
    # 1. 寻找补充站点
    analyzer.find_supplementary_sites()
    
    # 2. 为补充站点分配值
    analyzer.assign_values_to_supplementary_sites()
    
    # 3. 准备插值数据
    # analyzer.prepare_interpolation_data()
    
    # 从配置中获取分析日期范围
    analysis_start_date = CONFIG['data_processing']['analysis_start_date']
    analysis_end_date = CONFIG['data_processing']['analysis_end_date']
    
    # # 4. 执行插值（使用补充站点）
    # interpolation_results = analyzer.interpolate_for_target_by_date_range(
    #     '44_73',
    #     analysis_start_date, 
    #     analysis_end_date
    # )
    
    # # 5. 执行插值（不使用补充站点）
    # interpolation_results_without_supplementary = analyzer.interpolate_for_target_by_date_range(
    #     '44_73',
    #     analysis_start_date, 
    #     analysis_end_date,
    #     use_supplementary=False
    # )
    
    # # 6. 评估结果
    # metrics_df, overall_metrics_df = analyzer.evaluate_results('44_73')
    
    # # 7. 生成可视化图表
    # analyzer.create_visualizations('44_73', metrics_df, overall_metrics_df)
    
    # print("=" * 50)
    # print("分析完成！结果已保存到以下目录:")
    # print("- 补充站点信息: {}".format(analyzer.supplementary_sites_path))
    # print("- 插值结果: {}".format(analyzer.interpolation_results_path))
    # print("- 评估结果: {}".format(analyzer.evaluation_results_path))
    # print("- 可视化图表: {}".format(analyzer.visualization_path))
    # print("=" * 50)

    # # 8. 对所有站点对应网格插值并分析
    # analyzer.analyze_all_grids(analysis_start_date, analysis_end_date)
    # print("所有网格分析完成")

    # analyzer.perform_batch_kriging_for_time_range(analysis_start_date, analysis_end_date)
    analyzer.perform_batch_idw_for_time_range(analysis_start_date, analysis_end_date)
    print("所有网格分析完成")

if __name__ == "__main__":
    main()