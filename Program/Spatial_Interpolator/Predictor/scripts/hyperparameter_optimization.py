import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
import xgboost as xgb
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
import joblib
import json
from sklearn.preprocessing import StandardScaler

# 忽略警告
warnings.filterwarnings('ignore')

# 定义路径
BASE_DIR = 'D:/MyProgram/Python/IDW'
PREPARED_DATA_DIR = os.path.join(BASE_DIR, 'predict/data')
HOURLY_DATA_DIR = os.path.join(BASE_DIR, 'predict/data/hourly')
OPTIMIZED_MODELS_DIR = os.path.join(BASE_DIR, 'predict/optimized_models')
OPTIMIZATION_RESULTS_DIR = os.path.join(BASE_DIR, 'predict/optimization_results')

# 创建必要的目录
os.makedirs(OPTIMIZED_MODELS_DIR, exist_ok=True)
os.makedirs(OPTIMIZATION_RESULTS_DIR, exist_ok=True)

def get_search_spaces():
    """定义各模型的超参数搜索空间"""
    search_spaces = {
        'XGBoost': {
            'n_estimators': Integer(100, 1000),
            'max_depth': Integer(3, 12),
            'learning_rate': Real(0.001, 0.2, prior='log-uniform'),
            'subsample': Real(0.6, 1.0),
            'colsample_bytree': Real(0.6, 1.0),
            # 正则化参数
            'min_child_weight': Integer(1, 10),
            'gamma': Real(0, 5),
            'reg_alpha': Real(0, 1),
            'reg_lambda': Real(0.1, 5),
            # 其他重要参数
            'max_delta_step': Integer(1, 10),
        },
        'RandomForest': {
            'n_estimators': Integer(50, 300),
            'max_depth': Integer(3, 20),
            'min_samples_split': Integer(2, 20),
            'min_samples_leaf': Integer(1, 10),
            'max_features': Categorical(['sqrt', 'log2', None]),
        },
        'SVR': {
            'C': Real(10, 1000, prior='log-uniform'),
            'gamma': Real(0.001, 1, prior='log-uniform'),
            'epsilon': Real(0.01, 1, prior='log-uniform'),
        },
        'KNN': {
            'n_neighbors': Integer(3, 20),
            'weights': Categorical(['uniform', 'distance']),
            'metric': Categorical(['euclidean', 'manhattan']),
        },
        'GradientBoosting': {
            'n_estimators': Integer(50, 300),
            'max_depth': Integer(3, 10),
            'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
            'subsample': Real(0.5, 1.0),
        }
    }
    return search_spaces

def optimize_model(model_name, model_class, search_space, X_train, y_train, n_iter=100):
    """使用贝叶斯优化寻找最佳超参数"""
    print(f"正在优化 {model_name} 的超参数...")
    
    # 创建贝叶斯搜索对象
    opt = BayesSearchCV(
        estimator=model_class(),
        search_spaces=search_space,
        n_iter=n_iter,
        cv=3,  # 增加交叉验证折数以提高稳定性
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    
    # 执行优化
    opt.fit(X_train, y_train)
    
    print(f"{model_name} 最佳参数: {opt.best_params_}")
    print(f"{model_name} 最佳得分: {-opt.best_score_:.4f}")
    
    # 保存优化结果
    result = {
        'best_params': dict(opt.best_params_),
        'best_score': float(-opt.best_score_),
        'search_space': {k: str(v) for k, v in search_space.items()}
    }
    
    # 保存优化结果到JSON文件
    result_file = os.path.join(OPTIMIZATION_RESULTS_DIR, f'{model_name}_optimization_results.json')
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    
    return opt.best_estimator_, opt.best_params_

def load_and_prepare_sample_data():
    """加载样本数据用于超参数优化"""
    # 优先尝试加载hourly数据文件
    hourly_files = [f for f in os.listdir(HOURLY_DATA_DIR) if f.endswith('_hourly_prepared.csv')]
    if hourly_files:
        # 加载第一个hourly文件的数据
        file_path = os.path.join(HOURLY_DATA_DIR, hourly_files[0])
        df = pd.read_csv(file_path, encoding='utf-8')
        # 数据量大于5000时 保留最后5000行
        if len(df) > 5000:
            df = df.tail(5000)
    else:
        # 获取第一个预处理数据文件
        prepared_files = [f for f in os.listdir(PREPARED_DATA_DIR) if f.endswith('_prepared.csv')]
        if not prepared_files:
            raise FileNotFoundError("未找到预处理数据文件")
        
        # 加载第一个文件的数据
        file_path = os.path.join(PREPARED_DATA_DIR, prepared_files[0])
        df = pd.read_csv(file_path, encoding='utf-8')
    
    # 确保日期列为datetime类型
    df['日期'] = pd.to_datetime(df['日期'])
    
    # 选择特征列（排除非数值列和目标列）
    feature_columns = [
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
    ]
    
    # 预测未来1天的目标值
    df['目标值'] = df['细颗粒物'].shift(-1)
    
    # 过滤掉不存在的列
    existing_features = [col for col in feature_columns if col in df.columns]
    
    # 将字符串类型的污染物数据转换为数值类型
    pollutant_columns = ['二氧化硫', '二氧化氮', '可吸入颗粒物', '一氧化碳', '臭氧', '细颗粒物']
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
    def cap_outliers(data, threshold=1.5):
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
    
    # 数据归一化
    scaler = StandardScaler()
    # 只对数值型特征进行归一化
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = X[numeric_features]
    X_numeric_scaled = scaler.fit_transform(X_numeric)
    
    # 将归一化后的数值特征重新组合
    X_scaled_df = pd.DataFrame(X_numeric_scaled, columns=numeric_features, index=X.index)
    
    # 如果有非数值特征，需要将其加入
    non_numeric_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_features:
        X_scaled_df = pd.concat([X_scaled_df, X[non_numeric_features]], axis=1)
    
    # 对目标变量进行归一化
    target_scaler = StandardScaler()
    # y_scaled = y.values.reshape(-1, 1)
    y_scaled = target_scaler.fit_transform(y.reshape(-1, 1)).flatten()
    
    # 构建滑动窗口数据集（使用3天数据预测未来1天）
    X_windows = []
    y_windows = []
    days = 3
    
    # 获取数值特征列名
    numeric_features = X_scaled_df.select_dtypes(include=[np.number]).columns.tolist()
    
    for i in range(len(X_scaled_df) - days):
        # 获取当前窗口的数据
        X_window = X_scaled_df.iloc[i:i+days][numeric_features]
        window_features = X_window.values.flatten()
        
        # 添加时间特征
        timestamp = df['日期'].iloc[i+days]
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
            [hour_sin, 
            hour_cos, 
            day_sin, 
            day_cos, 
            month_sin, 
            month_cos]
        ])
        
        X_windows.append(all_features)
        y_windows.append(y_scaled[i+days])
    
    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)
    
    return X_windows, y_windows, target_scaler

def run_optimization():
    """运行所有模型的超参数优化"""
    print("开始超参数优化...")
    
    # 加载样本数据
    X, y, target_scaler = load_and_prepare_sample_data()

    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 获取搜索空间
    search_spaces = get_search_spaces()
    
    # 定义模型类
    model_classes = {
        'XGBoost': xgb.XGBRegressor,
        'RandomForest': RandomForestRegressor,
        'SVR': SVR,
        'KNN': KNeighborsRegressor,
        'GradientBoosting': GradientBoostingRegressor
    }
    
    # 存储优化后的模型
    optimized_models = {}
    
    # 对每个模型进行优化
    for model_name, model_class in model_classes.items():
        if model_name in search_spaces:
            try:
                # 执行超参数优化
                best_model, best_params = optimize_model(
                    model_name, 
                    model_class, 
                    search_spaces[model_name], 
                    X_train, 
                    y_train,
                    n_iter=50  # 减少迭代次数以节省时间
                )
                
                # 保存优化后的模型
                model_path = os.path.join(OPTIMIZED_MODELS_DIR, f'{model_name}_optimized_model.pkl')
                joblib.dump(best_model, model_path)
                print(f"优化后的 {model_name} 模型已保存到: {model_path}")
                
                # 评估优化后的模型
                y_pred_scaled = best_model.predict(X_test)
                y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                # y_pred = y_pred_scaled
                # y_test_original = y_test
                rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
                mae = mean_absolute_error(y_test_original, y_pred)
                r2 = r2_score(y_test_original, y_pred)
                
                print(f"优化后 {model_name} 性能 - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
                
                optimized_models[model_name] = {
                    'model': best_model,
                    'params': best_params,
                    'performance': {
                        'rmse': rmse,
                        'mae': mae,
                        'r2': r2
                    }
                }
                
            except Exception as e:
                print(f"优化 {model_name} 时出错: {str(e)}")
                continue
    
    # 保存所有优化结果的汇总
    summary = {}
    for name, result in optimized_models.items():
        summary[name] = {
            'best_params': result['params'],
            'performance': result['performance']
        }
    
    summary_file = os.path.join(OPTIMIZATION_RESULTS_DIR, 'optimization_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    
    print(f"优化结果汇总已保存到: {summary_file}")
    print("超参数优化完成!")
    
    return optimized_models

if __name__ == "__main__":
    run_optimization()