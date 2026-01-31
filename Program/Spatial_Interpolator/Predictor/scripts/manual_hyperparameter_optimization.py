import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
import xgboost as xgb
import joblib
import json
from sklearn.preprocessing import StandardScaler

# 忽略警告
warnings.filterwarnings('ignore')

# 定义路径
BASE_DIR = 'D:/MyProgram/Python/IDW'
PREPARED_DATA_DIR = os.path.join(BASE_DIR, 'predict/data')
OPTIMIZED_MODELS_DIR = os.path.join(BASE_DIR, 'predict/optimized_models')
OPTIMIZATION_RESULTS_DIR = os.path.join(BASE_DIR, 'predict/optimization_results')

# 创建必要的目录
os.makedirs(OPTIMIZED_MODELS_DIR, exist_ok=True)
os.makedirs(OPTIMIZATION_RESULTS_DIR, exist_ok=True)

def get_manual_param_grid():
    """定义各模型的手动调参参数网格"""
    param_grids = {
        'XGBoost': [
            {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'subsample': 0.8},
            {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.9},
            {'n_estimators': 300, 'max_depth': 9, 'learning_rate': 0.01, 'subsample': 1.0}
        ],
        'RandomForest': [
            {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2, 'min_samples_leaf': 1},
            {'n_estimators': 150, 'max_depth': 15, 'min_samples_split': 5, 'min_samples_leaf': 2},
            {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 10, 'min_samples_leaf': 4}
        ],
        'SVR': [
            {'C': 100, 'gamma': 0.1, 'epsilon': 0.1},
            {'C': 1000, 'gamma': 0.01, 'epsilon': 0.01},
            {'C': 10, 'gamma': 1, 'epsilon': 0.001}
        ],
        'KNN': [
            {'n_neighbors': 5, 'weights': 'uniform', 'metric': 'euclidean'},
            {'n_neighbors': 10, 'weights': 'distance', 'metric': 'manhattan'},
            {'n_neighbors': 15, 'weights': 'uniform', 'metric': 'manhattan'}
        ],
        'GradientBoosting': [
            {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'subsample': 0.8},
            {'n_estimators': 150, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.9},
            {'n_estimators': 200, 'max_depth': 9, 'learning_rate': 0.01, 'subsample': 1.0}
        ]
    }
    return param_grids

def manual_optimize_model(model_name, model_class, param_grid, X_train, y_train, X_test, y_test, target_scaler):
    """手动调参寻找最佳超参数"""
    print(f"正在进行 {model_name} 的手动超参数调优...")
    
    best_score = float('inf')
    best_params = None
    best_model = None
    
    # 遍历参数网格
    for params in param_grid:
        try:
            # 创建模型实例
            model = model_class(**params)
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred_scaled = model.predict(X_test)
            
            # 反归一化预测值和真实值
            y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            
            # 计算RMSE作为评估指标
            rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
            
            print(f"参数: {params}, RMSE: {rmse:.4f}")
            
            # 更新最佳模型
            if rmse < best_score:
                best_score = rmse
                best_params = params
                best_model = model
                
        except Exception as e:
            print(f"参数 {params} 训练失败: {str(e)}")
            continue
    
    if best_model is not None:
        print(f"{model_name} 最佳参数: {best_params}")
        print(f"{model_name} 最佳得分 (RMSE): {best_score:.4f}")
        
        # 保存优化结果
        result = {
            'best_params': best_params,
            'best_score': float(best_score),
            'param_grid': param_grid
        }
        
        # 保存优化结果到JSON文件
        result_file = os.path.join(OPTIMIZATION_RESULTS_DIR, f'{model_name}_manual_optimization_results.json')
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        
        return best_model, best_params
    else:
        raise ValueError(f"{model_name} 所有参数组合训练失败")

def load_and_prepare_sample_data():
    """加载样本数据用于超参数优化"""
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
        '日平均能见度_m_weather_1'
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
    y_scaled = target_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()
    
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

def run_manual_optimization():
    """运行所有模型的手动超参数优化"""
    print("开始手动超参数优化...")
    
    # 加载样本数据
    X, y, target_scaler = load_and_prepare_sample_data()

    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 获取参数网格
    param_grids = get_manual_param_grid()
    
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
        if model_name in param_grids:
            try:
                # 执行手动超参数优化
                best_model, best_params = manual_optimize_model(
                    model_name, 
                    model_class, 
                    param_grids[model_name], 
                    X_train, 
                    y_train,
                    X_test,
                    y_test,
                    target_scaler
                )
                
                # 保存优化后的模型
                model_path = os.path.join(OPTIMIZED_MODELS_DIR, f'{model_name}_manual_optimized_model.pkl')
                joblib.dump(best_model, model_path)
                print(f"手动优化后的 {model_name} 模型已保存到: {model_path}")
                
                # 评估优化后的模型
                y_pred_scaled = best_model.predict(X_test)
                y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                
                rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
                mae = mean_absolute_error(y_test_original, y_pred)
                r2 = r2_score(y_test_original, y_pred)
                
                print(f"手动优化后 {model_name} 性能 - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
                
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
    
    summary_file = os.path.join(OPTIMIZATION_RESULTS_DIR, 'manual_optimization_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    
    print(f"手动优化结果汇总已保存到: {summary_file}")
    print("手动超参数优化完成!")
    
    return optimized_models

if __name__ == "__main__":
    run_manual_optimization()