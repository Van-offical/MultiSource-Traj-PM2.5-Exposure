import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 忽略警告
warnings.filterwarnings('ignore')

# ===========================================
# 配置参数区域 - 开始
# ===========================================

# 路径配置
CONFIG = {
    # 基础路径
    'BASE_DIR': r'..',
    'PREPARED_DATA_DIR': os.path.join('../data'),
    'HOURLY_DATA_DIR': os.path.join('../data/hourly'),
    'MODELS_DIR': os.path.join('../models'),
    'RESULTS_DIR': os.path.join('../results'),
    'VISUALIZATIONS_DIR': os.path.join('../visualizations'),
    
    # 子目录配置
    'METRICS_SUBDIR': 'metrics',
    'PREDICTIONS_SUBDIR': 'predictions',
    
    # 时间范围配置
    'TRAINING_DATE_START': '2020-01-01',  # 训练数据开始时间
    'TRAINING_DATE_END': '2025-10-31',    # 训练数据结束时间（验证集开始时间）
    'VALIDATION_DATE_START': '2025-11-01', # 验证集开始时间
    
    # 数据处理配置
    'MAX_ROWS_TO_KEEP': 50000,              # 最大保留数据行数
    'TEST_SIZE': 0.2,                      # 测试集比例
    'RANDOM_STATE': 42,                    # 随机种子
    'SLIDING_WINDOW_DAYS': 3,              # 滑动窗口天数
    
    # 异常值处理配置
    'OUTLIER_THRESHOLD': 1.5,              # 异常值阈值(IQR方法)
    
    # 特征列定义
    'FEATURE_COLUMNS': [
        '日期',
        '二氧化硫', 
        '二氧化氮', 
        '可吸入颗粒物', 
        '一氧化碳', 
        '臭氧',
        '细颗粒物',
        '日平均气温_℃_weather_1', 
        '日平均气压_hPa_weather_1', 
        '日平均相对湿度_percent_weather_1', 
        '日平均风向_°_weather_1', 
        '日平均风速_m/s_weather_1', 
        '日总降水量_mm_weather_1', 
        '日平均能见度_m_weather_1',
        # 小时数据包含以下特征
        '小时温度_℃',
        '小时气压_hPa',
        '小时相对湿度_%',
        '小时风速_m/s',
        '小时降水量_mm',
        '小时能见度_m',
        '小时风向_°', 
    ],
    
    # 污染物列定义
    'POLLUTANT_COLUMNS': ['二氧化硫', '二氧化氮', '可吸入颗粒物', '一氧化碳', '臭氧', '细颗粒物'],
    
    # 模型配置
    'MODEL_NAMES': {
        'XGBoost': 'xgb.XGBRegressor',
        'RandomForest': 'RandomForestRegressor',
        'LinearRegression': 'LinearRegression',
        'SVR': 'SVR',
        'KNN': 'KNeighborsRegressor',
        'GradientBoosting': 'GradientBoostingRegressor'
    },
    
    # 优化参数路径
    'OPTIMIZATION_SUMMARY_PATH': os.path.join('..', 'optimization_results', 'optimization_summary.json')
}

# 创建必要的目录
os.makedirs(CONFIG['MODELS_DIR'], exist_ok=True)
os.makedirs(CONFIG['RESULTS_DIR'], exist_ok=True)
os.makedirs(CONFIG['VISUALIZATIONS_DIR'], exist_ok=True)

# 创建子目录
os.makedirs(os.path.join(CONFIG['RESULTS_DIR'], CONFIG['METRICS_SUBDIR']), exist_ok=True)
os.makedirs(os.path.join(CONFIG['RESULTS_DIR'], CONFIG['PREDICTIONS_SUBDIR']), exist_ok=True)

# ===========================================
# 配置参数区域 - 结束
# ===========================================

# 定义模型列表
def get_optimized_models():
    """
    获取优化后的模型
    
    Returns:
        dict: 包含优化模型的字典
    """
    import json
    import joblib
    
    # 默认模型配置
    models = {
        'XGBoost': xgb.XGBRegressor(random_state=CONFIG['RANDOM_STATE']),
        'RandomForest': RandomForestRegressor(random_state=CONFIG['RANDOM_STATE']),
        'LinearRegression': LinearRegression(),
        'SVR': SVR(),
        'KNN': KNeighborsRegressor(),
        'GradientBoosting': GradientBoostingRegressor(random_state=CONFIG['RANDOM_STATE'])
    }
    
    # 尝试加载优化后的模型
    optimization_summary_path = CONFIG['OPTIMIZATION_SUMMARY_PATH']
    
    if os.path.exists(optimization_summary_path):
        try:
            with open(optimization_summary_path, 'r', encoding='utf-8') as f:
                optimization_summary = json.load(f)
            
            # 更新模型参数
            for model_name, params in optimization_summary.items():
                if model_name in models:
                    try:
                        best_params = params.get('best_params', {})
                        if model_name == 'XGBoost':
                            models[model_name] = xgb.XGBRegressor(**best_params, random_state=CONFIG['RANDOM_STATE'])
                        elif model_name == 'RandomForest':
                            models[model_name] = RandomForestRegressor(**best_params, random_state=CONFIG['RANDOM_STATE'])
                        elif model_name == 'SVR':
                            models[model_name] = SVR(**best_params)
                        elif model_name == 'KNN':
                            models[model_name] = KNeighborsRegressor(**best_params)
                        elif model_name == 'GradientBoosting':
                            models[model_name] = GradientBoostingRegressor(**best_params, random_state=CONFIG['RANDOM_STATE'])
                        print(f"已加载 {model_name} 的优化参数")
                    except Exception as e:
                        print(f"加载 {model_name} 优化参数时出错: {e}")
        except Exception as e:
            print(f"加载优化参数时出错: {e}")
    else:
        print("未找到优化结果，使用默认模型参数")
    
    return models

MODELS = get_optimized_models()

def load_and_prepare_data(file_path):
    """加载并准备数据"""
    df = pd.read_csv(file_path, encoding='utf-8')
    # 根据配置参数限制数据量
    if len(df) > CONFIG['MAX_ROWS_TO_KEEP']:
        df = df.tail(CONFIG['MAX_ROWS_TO_KEEP'])
    
    # 确保日期列为datetime类型
    df['日期'] = pd.to_datetime(df['日期'])

    station_name = df['监测点位'].unique()[0]
    
    # 选择特征列（排除非数值列和目标列）
    feature_columns = CONFIG['FEATURE_COLUMNS']
    
    # 预测未来1天的目标值
    df['目标值'] = df['细颗粒物'].shift(-1)
    
    # 过滤掉不存在的列
    existing_features = [col for col in feature_columns if col in df.columns]
    
    # 将字符串类型的污染物数据转换为数值类型
    pollutant_columns = CONFIG['POLLUTANT_COLUMNS']
    for col in pollutant_columns:
        if col in df.columns:
            # 替换特殊字符并转换为数值类型
            df[col] = pd.to_numeric(df[col].astype(str).str.replace('—', ''), errors='coerce')
    
    # 处理缺失值
    X = df[existing_features].fillna(method='ffill').fillna(method='bfill').fillna(0)
    y = df['目标值'].fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # 移除任何仍然包含NaN的行
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]

    # 异常值处理（使用IQR方法，将异常值替换为边界值而非删除）
    def cap_outliers(data, threshold=CONFIG['OUTLIER_THRESHOLD']):
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        # 将小于下界的值替换为下界，大于上界的值替换为上界
        data_capped = np.where(data < lower_bound, lower_bound, data)
        data_capped = np.where(data_capped > upper_bound, upper_bound, data_capped)
        return data_capped
    
    # 对目标值进行异常值处理
    y = cap_outliers(y)
    
    return X, y, df.loc[mask, '日期']

def get_dataset(X, y, test_size=CONFIG['TEST_SIZE'], random_state=CONFIG['RANDOM_STATE']): 
    # 使用历史7天数据预测未来一天数据 构建滑动窗口数据集 
    # 确保数据按日期排序 
    # X = X.sort_values('日期') 
    # y = y.sort_values('日期') 
    # 构建滑动窗口数据集 
    X_windows = [] 
    y_windows = [] 
    dates = [] 
    days = CONFIG['SLIDING_WINDOW_DAYS'] 
    
    # 确保X和y有相同的索引 
    # X = X.reset_index(drop=True) 
    # y = y.reset_index(drop=True) 
    
    for i in range(len(X) - days): 
        # 删除日期列 
        X_window = X.iloc[i:i+days] 
        X_window = X_window.drop(columns=['日期'], errors='ignore') 
        window_features = X_window.values.flatten() 
        
        # 添加时间特征 
        timestamp = X['日期'].iloc[i+days] 
        hour = timestamp.hour 
        day_of_week = timestamp.dayofweek 
        month = timestamp.month 
        
        # 添加周期性特征编码 
        hour_sin = np.sin(2 * np.pi * hour / 24) 
        hour_cos = np.cos(2 * np.pi * hour / 24) 
        day_sin = np.sin(2 * np.pi * day_of_week / 7) 
        day_cos = np.cos(2 * np.pi * day_of_week / 7) 
        month_sin = np.sin(2 * np.pi * month / 12) 
        month_cos = np.cos(2 * np.pi * month / 12) 
        
        # 组合所有特征 
        all_features = np.concatenate([ 
            window_features, 
            [hour_sin, hour_cos, day_sin, day_cos, month_sin, month_cos] 
        ]) 
        
        X_windows.append(all_features) 
        y_windows.append(y[i+days]) 
        # 使用X的日期列，确保索引正确 
        if '日期' in X.columns: 
            dates.append(X.iloc[i+days]['日期']) 
        else: 
            dates.append(i+days)  # 如果没有日期列，使用索引 
    
    X_windows = np.array(X_windows) 
    y_windows = np.array(y_windows) 
    dates = np.array(dates)
    
    # 检查数组长度是否一致 
    if len(X_windows) != len(y_windows) or len(X_windows) != len(dates): 
        raise ValueError(f"数组长度不一致: X_windows={len(X_windows)}, y_windows={len(y_windows)}, dates={len(dates)}") 
    
    # 划分训练集和测试集 
    X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split( 
        X_windows, y_windows, dates, test_size=test_size, random_state=random_state if random_state != -1 else None 
    ) 
    
    return X_train, X_test, y_train, y_test, dates_test

def get_valset(X, y):
    # 使用历史7天数据预测未来一天数据 构建滑动窗口数据集
    # 确保数据按日期排序
    # X = X.sort_values('日期')
    # y = y.sort_values('日期')
    # 构建滑动窗口数据集
    X_windows = []
    y_windows = []
    dates = []
    days = CONFIG['SLIDING_WINDOW_DAYS']    
    
    # 确保X和y有相同的索引
    # X = X.reset_index(drop=True)
    # y = y.reset_index(drop=True)
    
    for i in range(len(X) - days):
        # 删除日期列
        X_window = X.iloc[i:i+days]
        X_window = X_window.drop(columns=['日期'], errors='ignore')
        window_features = X_window.values.flatten()
        
        # 添加时间特征
        timestamp = X['日期'].iloc[i+days]
        hour = timestamp.hour
        day_of_week = timestamp.dayofweek
        month = timestamp.month
        
        # 添加周期性特征编码
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        day_sin = np.sin(2 * np.pi * day_of_week / 7)
        day_cos = np.cos(2 * np.pi * day_of_week / 7)
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        
        # 组合所有特征
        all_features = np.concatenate([
            window_features,
            [hour_sin, hour_cos, day_sin, day_cos, month_sin, month_cos]
        ])
        
        X_windows.append(all_features)
        y_windows.append(y.iloc[i+days])
        # 使用X的日期列，确保索引正确
        if '日期' in X.columns:
            dates.append(X.iloc[i+days]['日期'])
        else:
            dates.append(i+days)  # 如果没有日期列，使用索引
    
    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)
    
    # 检查数组长度是否一致
    if len(X_windows) != len(y_windows) or len(X_windows) != len(dates):
        raise ValueError(f"数组长度不一致: X_windows={len(X_windows)}, y_windows={len(y_windows)}, dates={len(dates)}")
    
    return X_windows, y_windows, dates


def train_models(X_train, y_train, X_test, y_test):
    """训练所有模型"""
    results = {}
    
    for name, model in MODELS.items():
        print(f"训练 {name} 模型...")
        try:
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            
            # 计算评估指标
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'predictions': y_pred
            }
            
            print(f"{name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        except Exception as e:
            print(f"训练 {name} 模型时出错: {str(e)}")
            results[name] = None
    
    return results

def save_model(model, model_name, station_name):
    """保存模型"""
    import joblib
    model_path = os.path.join(CONFIG['MODELS_DIR'], f'{station_name}_{model_name}_model.pkl')
    joblib.dump(model, model_path)
    print(f"模型已保存到: {model_path}")

def evaluate_and_save_results(results, station_name, test_dates):
    """评估模型并保存结果"""
    # 创建性能指标DataFrame
    metrics_data = []
    predictions_data = []
    
    for model_name, result in results.items():
        if result is not None:
            metrics_data.append({
                'Station': station_name,
                'Model': model_name,
                'RMSE': result['rmse'],
                'MAE': result['mae'],
                'R2': result['r2']
            })
            
            # 保存预测结果（特别是2025年11月的数据）
            # 确保test_dates和predictions长度一致
            y_test = result['y_test'] if 'y_test' in result else np.nan
            predictions = result['predictions']
            
            # 检查长度并调整
            if isinstance(test_dates, list) and len(test_dates) > 0:
                # 如果test_dates是列表且非空
                if len(test_dates) != len(predictions):
                    # 如果长度不匹配，截取较短的长度
                    min_len = min(len(test_dates), len(predictions))
                    test_dates = test_dates[:min_len]
                    predictions = predictions[:min_len]
                    if hasattr(y_test, '__len__') and len(y_test) > min_len:
                        y_test = y_test[:min_len]
                
                pred_df = pd.DataFrame({
                    'Date': test_dates,
                    'Actual': y_test,
                    'Predicted': predictions,
                    'Station': station_name,
                    'Model': model_name
                })
                predictions_data.append(pred_df)
            else:
                # 如果test_dates为空或无效，使用索引
                pred_df = pd.DataFrame({
                    'Date': range(len(predictions)),
                    'Actual': y_test,
                    'Predicted': predictions,
                    'Station': station_name,
                    'Model': model_name
                })
                predictions_data.append(pred_df)
    
    # 保存性能指标
    metrics_df = pd.DataFrame(metrics_data)
    metrics_file = os.path.join(CONFIG['RESULTS_DIR'], CONFIG['METRICS_SUBDIR'], f'{station_name}_metrics.csv')
    metrics_df.to_csv(metrics_file, index=False, encoding='utf-8-sig')
    print(f"性能指标已保存到: {metrics_file}")
    
    # 保存预测结果
    if predictions_data:
        all_predictions = pd.concat(predictions_data, ignore_index=True)
        predictions_file = os.path.join(CONFIG['RESULTS_DIR'], CONFIG['PREDICTIONS_SUBDIR'], f'{station_name}_predictions.csv')
        all_predictions.to_csv(predictions_file, index=False, encoding='utf-8-sig')
        print(f"预测结果已保存到: {predictions_file}")
    
    return metrics_df

def visualize_results(metrics_df, station_name):
    """可视化结果"""
    # 设置图表样式
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # RMSE对比
    sns.barplot(data=metrics_df, x='Model', y='RMSE', ax=axes[0])
    axes[0].set_title(f'{station_name} - RMSE对比')
    axes[0].tick_params(axis='x', rotation=45)
    
    # MAE对比
    sns.barplot(data=metrics_df, x='Model', y='MAE', ax=axes[1])
    axes[1].set_title(f'{station_name} - MAE对比')
    axes[1].tick_params(axis='x', rotation=45)
    
    # R2对比
    sns.barplot(data=metrics_df, x='Model', y='R2', ax=axes[2])
    axes[2].set_title(f'{station_name} - R²对比')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    viz_file = os.path.join(CONFIG['VISUALIZATIONS_DIR'], f'{station_name}_metrics_comparison.png')
    plt.savefig(viz_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"可视化结果已保存到: {viz_file}")

def process_station(station_file, data_dir=None):
    """处理单个站点"""
    if data_dir is None:
        data_dir = CONFIG['PREPARED_DATA_DIR']
    
    station_name = station_file.replace('_hourly_prepared.csv', '')
    print(f"\n处理站点: {station_name}")
    
    # 加载数据
    file_path = os.path.join(data_dir, station_file)
    X, y, dates = load_and_prepare_data(file_path)
    
    if len(X) == 0 or len(y) == 0:
        print(f"站点 {station_name} 没有足够的数据进行训练")
        return None
    
    print(f"数据形状: X={X.shape}, y={y.shape}")
    
    # 将数据和日期组合成一个DataFrame以便于处理
    data_combined = X.copy()
    data_combined['target'] = y
    data_combined['日期'] = dates
    
    # 根据配置的时间范围划分数据集
    mask_val = pd.to_datetime(data_combined['日期']) >= CONFIG['VALIDATION_DATE_START']
    valset_data = data_combined[mask_val]
    
    mask_train = pd.to_datetime(data_combined['日期']) < CONFIG['VALIDATION_DATE_START']
    trainset_data = data_combined[mask_train]
    
    # 分离特征和目标变量
    X_trainset = trainset_data.drop(['target'], axis=1)
    y_trainset = trainset_data['target']
    
    # X_valset = valset_data.drop(['target'], axis=1)
    # y_valset = valset_data['target']

    # 数据归一化
    scaler = StandardScaler()
    # 只对数值型特征进行归一化
    numeric_features = X_trainset.select_dtypes(include=[np.number]).columns.tolist()
    X_trainset_numeric = X_trainset[numeric_features]
    X_trainset_scaled = scaler.fit_transform(X_trainset_numeric)
    
    # 对目标变量进行归一化
    target_scaler = StandardScaler()
    y_trainset_scaled = target_scaler.fit_transform(y_trainset.values.reshape(-1, 1)).flatten()
    
    # 将归一化后的数据与非数值特征重新组合
    X_trainset_scaled_df = pd.DataFrame(X_trainset_scaled, columns=numeric_features, index=X_trainset.index)
    # 如果有非数值特征，需要将其加入
    non_numeric_features = X_trainset.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_features:
        X_trainset_scaled_df = pd.concat([X_trainset_scaled_df, X_trainset[non_numeric_features]], axis=1)
    
    # 构建滑动窗口数据集
    X_train, X_test, y_train, y_test, test_dates = get_dataset(X_trainset_scaled_df, y_trainset_scaled, random_state=-1)

    # X_val, y_val, val_dates = get_valset(X_valset, y_valset)
    
    # 更新测试日期到结果中
    # 注意：这里我们需要在训练模型时传递测试数据
    # 我们需要重新设计这部分
    
    # 训练模型
    results = train_models(X_train, y_train, X_test, y_test)
    
    # 对预测结果和实际值进行反归一化
    for name, result in results.items():
        if result is not None:
            # 反归一化预测值
            result['predictions'] = target_scaler.inverse_transform(result['predictions'].reshape(-1, 1)).flatten()
            # 反归一化实际值
            result['y_test'] = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    
    # 保存模型
    for name, result in results.items():
        if result is not None:
            save_model(result['model'], name, station_name)
    
    # 评估并保存结果
    metrics_df = evaluate_and_save_results(results, station_name, test_dates)
    
    # 可视化结果
    # visualize_results(metrics_df, station_name)
    
    return metrics_df

def main():
    """主函数"""
    print("开始训练模型...")
    
    # 优先尝试加载hourly数据文件
    hourly_files = [f for f in os.listdir(CONFIG['HOURLY_DATA_DIR']) if f.endswith('_hourly_prepared.csv')]
    if hourly_files:
        print("使用hourly数据文件进行训练")
        prepared_files = hourly_files
        data_dir = CONFIG['HOURLY_DATA_DIR']
    
    all_metrics = []
    
    # 处理每个站点
    for station_file in prepared_files:
        try:
            metrics_df = process_station(station_file, data_dir)
            if metrics_df is not None:
                all_metrics.append(metrics_df)
        except Exception as e:
            station_name = station_file.replace('_hourly_prepared.csv', '')
            print(f"处理站点 {station_name} 时出错: {str(e)}")
            continue
    
    # 合并所有站点的性能指标
    if all_metrics:
        combined_metrics = pd.concat(all_metrics, ignore_index=True)
        combined_metrics_file = os.path.join(CONFIG['RESULTS_DIR'], 'all_stations_metrics.csv')
        combined_metrics.to_csv(combined_metrics_file, index=False, encoding='utf-8-sig')
        print(f"\n所有站点的综合性能指标已保存到: {combined_metrics_file}")
        
        # # 创建模型间对比的可视化
        # plt.style.use('seaborn-v0_8')
        # fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # # 按模型计算平均性能指标
        # model_avg_metrics = combined_metrics.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
        
        # # RMSE对比
        # sns.barplot(data=model_avg_metrics, x='Model', y='RMSE', ax=axes[0])
        # axes[0].set_title('所有站点 - 平均RMSE对比')
        # axes[0].tick_params(axis='x', rotation=45)
        
        # # MAE对比
        # sns.barplot(data=model_avg_metrics, x='Model', y='MAE', ax=axes[1])
        # axes[1].set_title('所有站点 - 平均MAE对比')
        # axes[1].tick_params(axis='x', rotation=45)
        
        # # R2对比
        # sns.barplot(data=model_avg_metrics, x='Model', y='R2', ax=axes[2])
        # axes[2].set_title('所有站点 - 平均R²对比')
        # axes[2].tick_params(axis='x', rotation=45)
        
        # plt.tight_layout()
        # avg_viz_file = os.path.join(CONFIG['VISUALIZATIONS_DIR'], 'average_metrics_comparison.png')
        # plt.savefig(avg_viz_file, dpi=300, bbox_inches='tight')
        # plt.close()
        # print(f"模型平均性能对比图已保存到: {avg_viz_file}")
    
    print("\n模型训练完成!")

if __name__ == "__main__":
    main()