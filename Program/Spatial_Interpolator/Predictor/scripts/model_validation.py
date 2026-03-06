#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型验证脚本
用于对已训练的模型进行验证，使用预留的验证集进行评估
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===========================================
# 配置参数区域 - 开始
# ===========================================

# 路径配置
base_path = os.path.join('..')
CONFIG = {
    # 基础路径 - 请根据实际情况修改
    'BASE_DIR': base_path,  # 相对于当前脚本位置的上级目录
    'PREPARED_DATA_DIR': os.path.join(base_path, 'data'),
    'HOURLY_DATA_DIR': os.path.join(base_path, 'data', 'hourly'),
    'MODELS_DIR': os.path.join(base_path, 'models'),
    'VALIDATION_RESULTS_DIR': os.path.join(base_path, 'validation_results'),
    'VALIDATION_VISUALIZATIONS_DIR': os.path.join(base_path, 'validation_visualizations'),
    
    # 时间范围配置
    'VALIDATION_DATE_START': '2022-01-01',  # 验证数据开始时间
    'VALIDATION_DATE_END': '2023-11-01',    # 验证数据结束时间
    
    # 数据处理配置
    'SLIDING_WINDOW_DAYS': 3,               # 滑动窗口天数
    'OUTLIER_THRESHOLD': 1.5,               # 异常值阈值(IQR方法)
    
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
    
    # 模型名称列表
    'MODEL_NAMES': [
        'XGBoost', 
        # 'RandomForest', 
        # 'LinearRegression', 
        # 'SVR', 
        # 'KNN', 
        # 'GradientBoosting'
        ],
    
    # 文件扩展名配置
    'HOURLY_FILE_EXTENSION': '_hourly_prepared.csv',
    'DAILY_FILE_EXTENSION': '_prepared.csv',
}

# 创建必要的目录
os.makedirs(CONFIG['VALIDATION_RESULTS_DIR'], exist_ok=True)
os.makedirs(CONFIG['VALIDATION_VISUALIZATIONS_DIR'], exist_ok=True)

# ===========================================
# 配置参数区域 - 结束
# ===========================================

def get_valset(X, y):
    """使用历史3天数据预测未来一天数据 构建滑动窗口数据集"""
    # 确保X和y有相同的索引
    # X = X.reset_index(drop=True)
    # y = y.reset_index(drop=True)
    
    X_windows = []
    y_windows = []
    dates = []
    days = CONFIG['SLIDING_WINDOW_DAYS']    
    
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
    
    # 检查数组长度是否一致
    if len(X_windows) != len(y_windows) or len(X_windows) != len(dates):
        raise ValueError(f"数组长度不一致: X_windows={len(X_windows)}, y_windows={len(y_windows)}, dates={len(dates)}")
    
    return X_windows, y_windows, dates

def load_and_prepare_data(file_path):
    """加载并准备数据"""
    df = pd.read_csv(file_path, encoding='utf-8')
    
    # 确保日期列为datetime类型
    df['日期'] = pd.to_datetime(df['日期'])
    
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

def validate_model_for_station(station_file, data_dir=None):
    """对单个站点的模型进行验证"""
    if data_dir is None:
        data_dir = CONFIG['PREPARED_DATA_DIR']
    
    # 根据文件扩展名确定站点名称
    station_name = station_file.replace(CONFIG['HOURLY_FILE_EXTENSION'], '')
    print(f"\n验证站点: {station_name}")
    
    # 加载数据
    file_path = os.path.join(data_dir, station_file)
    X, y, dates = load_and_prepare_data(file_path)
    
    if len(X) == 0 or len(y) == 0:
        print(f"站点 {station_name} 没有足够的数据进行验证")
        return None
    
    print(f"数据形状: X={X.shape}, y={y.shape}")
    
    # 将数据和日期组合成一个DataFrame以便于处理
    data_combined = X.copy()
    data_combined['target'] = y
    data_combined['日期'] = dates
    
    # 根据配置的时间范围获取验证数据
    mask_val = (
        (pd.to_datetime(data_combined['日期']) >= CONFIG['VALIDATION_DATE_START']) & 
        (pd.to_datetime(data_combined['日期']) < CONFIG['VALIDATION_DATE_END'])
    )
    valset_data = data_combined[mask_val]
    
    if len(valset_data) == 0:
        print(f"站点 {station_name} 没有验证数据")
        return None
    
    # 分离特征和目标变量
    X_valset = valset_data.drop(['target'], axis=1)
    y_valset = valset_data['target']
    
    # 数据归一化
    scaler = StandardScaler()
    # 只对数值型特征进行归一化
    numeric_features = X_valset.select_dtypes(include=[np.number]).columns.tolist()
    X_valset_numeric = X_valset[numeric_features]
    X_valset_scaled = scaler.fit_transform(X_valset_numeric)
    
    # 对目标变量进行归一化
    target_scaler = StandardScaler()
    y_valset_scaled = target_scaler.fit_transform(y_valset.values.reshape(-1, 1)).flatten()
    
    # 将归一化后的数据与非数值特征重新组合
    X_valset_scaled_df = pd.DataFrame(X_valset_scaled, columns=numeric_features, index=X_valset.index)
    # 如果有非数值特征，需要将其加入
    non_numeric_features = X_valset.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_features:
        X_valset_scaled_df = pd.concat([X_valset_scaled_df, X_valset[non_numeric_features]], axis=1)
    
    # 构建滑动窗口数据集
    try:
        X_val, y_val, val_dates = get_valset(X_valset_scaled_df, y_valset_scaled)
    except Exception as e:
        print(f"构建验证集时出错: {str(e)}")
        return None
    
    if len(X_val) == 0:
        print(f"站点 {station_name} 验证集为空")
        return None
    
    print(f"验证集形状: X_val={X_val.shape}, y_val={y_val.shape}")
    
    # 使用配置中的模型名称列表
    model_names = CONFIG['MODEL_NAMES']
    
    # 存储验证结果
    validation_results = []
    predictions_data = []
    
    # 对每个模型进行验证
    for model_name in model_names:
        model_file = os.path.join(CONFIG['MODELS_DIR'], f'{station_name}_{model_name}_model.pkl')
        
        if not os.path.exists(model_file):
            print(f"模型文件不存在: {model_file}")
            continue
            
        try:
            # 加载模型
            model = joblib.load(model_file)
            
            # 进行预测
            y_pred = model.predict(X_val)
            
            # 对预测结果和实际值进行反归一化
            y_pred_original = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            y_val_original = target_scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
            
            # 计算评估指标（使用反归一化后的值）
            mse = mean_squared_error(y_val_original, y_pred_original)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_val_original, y_pred_original)
            r2 = r2_score(y_val_original, y_pred_original)
            
            # 存储结果
            validation_results.append({
                'Station': station_name,
                'Model': model_name,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            })
            
            # 存储预测结果（使用反归一化后的值）
            pred_df = pd.DataFrame({
                'Date': val_dates,
                'Actual': y_val_original,
                'Predicted': y_pred_original,
                'Station': station_name,
                'Model': model_name
            })
            predictions_data.append(pred_df)
            
            print(f"{model_name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
            
        except Exception as e:
            print(f"验证 {model_name} 模型时出错: {str(e)}")
            continue
    
    if not validation_results:
        print(f"站点 {station_name} 没有有效的验证结果")
        return None
    
    # 保存验证结果
    metrics_df = pd.DataFrame(validation_results)
    metrics_file = os.path.join(CONFIG['VALIDATION_RESULTS_DIR'], f'{station_name}_validation_metrics.csv')
    metrics_df.to_csv(metrics_file, index=False, encoding='utf-8-sig')
    print(f"验证指标已保存到: {metrics_file}")
    
    # 保存预测结果
    if predictions_data:
        all_predictions = pd.concat(predictions_data, ignore_index=True)
        predictions_file = os.path.join(CONFIG['VALIDATION_RESULTS_DIR'], f'{station_name}_validation_predictions.csv')
        all_predictions.to_csv(predictions_file, index=False, encoding='utf-8-sig')
        print(f"验证预测结果已保存到: {predictions_file}")
    
    # 生成可视化图表
    visualize_validation_results(metrics_df, all_predictions, station_name)
    
    return metrics_df

def visualize_validation_results(metrics_df, predictions_df, station_name):
    """可视化验证结果"""
    # 设置图表样式
    plt.style.use('seaborn-v0_8')
    # 设置中文字体，确保中文能够正常显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建性能指标对比图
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
    metrics_viz_file = os.path.join(CONFIG['VALIDATION_VISUALIZATIONS_DIR'], f'{station_name}_validation_metrics_comparison.png')
    plt.savefig(metrics_viz_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"验证指标对比图已保存到: {metrics_viz_file}")
    
    # 为每个模型生成预测值与真实值的对比图
    if predictions_df is not None and not predictions_df.empty:
        models = predictions_df['Model'].unique()
        
        for model_name in models:
            model_data = predictions_df[predictions_df['Model'] == model_name]
            
            if len(model_data) > 0:
                plt.figure(figsize=(12, 6))
                
                # 时间序列对比图
                plt.plot(model_data['Date'], model_data['Actual'], label='实际值', marker='o', linewidth=1, markersize=3)
                plt.plot(model_data['Date'], model_data['Predicted'], label='预测值', marker='s', linewidth=1, markersize=3)
                
                plt.title(f'{station_name} - {model_name} 模型验证结果')
                plt.xlabel('日期')
                plt.ylabel('PM2.5 浓度')
                plt.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                prediction_viz_file = os.path.join(CONFIG['VALIDATION_VISUALIZATIONS_DIR'], f'{station_name}_{model_name}_validation_prediction_comparison.png')
                plt.savefig(prediction_viz_file, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"{model_name} 预测对比图已保存到: {prediction_viz_file}")

def main():
    """主函数"""
    print("开始模型验证...")
    
    # 优先尝试加载hourly数据文件
    hourly_files = [f for f in os.listdir(CONFIG['HOURLY_DATA_DIR']) if f.endswith(CONFIG['HOURLY_FILE_EXTENSION'])]
    if hourly_files:
        print("使用hourly数据文件进行验证")
        prepared_files = hourly_files
        data_dir = CONFIG['HOURLY_DATA_DIR']
    else:
        print("使用日级别数据文件进行验证")
        prepared_files = [f for f in os.listdir(CONFIG['PREPARED_DATA_DIR']) if f.endswith(CONFIG['DAILY_FILE_EXTENSION'])]
        data_dir = CONFIG['PREPARED_DATA_DIR']
    
    all_validation_metrics = []
    
    # 对每个站点进行验证
    for station_file in prepared_files:
        try:
            metrics_df = validate_model_for_station(station_file, data_dir)
            if metrics_df is not None:
                all_validation_metrics.append(metrics_df)
        except Exception as e:
            station_name = station_file.replace(CONFIG['DAILY_FILE_EXTENSION'], '').replace(CONFIG['HOURLY_FILE_EXTENSION'], '')
            print(f"验证站点 {station_name} 时出错: {str(e)}")
            continue
    
    # 合并所有站点的验证指标
    if all_validation_metrics:
        combined_metrics = pd.concat(all_validation_metrics, ignore_index=True)
        combined_metrics_file = os.path.join(CONFIG['VALIDATION_RESULTS_DIR'], 'all_stations_validation_metrics.csv')
        combined_metrics.to_csv(combined_metrics_file, index=False, encoding='utf-8-sig')
        print(f"\n所有站点的综合验证指标已保存到: {combined_metrics_file}")
        
        # 创建模型间对比的可视化
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 按模型计算平均性能指标
        model_avg_metrics = combined_metrics.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
        
        # RMSE对比
        sns.barplot(data=model_avg_metrics, x='Model', y='RMSE', ax=axes[0])
        axes[0].set_title('所有站点 - 平均RMSE对比')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MAE对比
        sns.barplot(data=model_avg_metrics, x='Model', y='MAE', ax=axes[1])
        axes[1].set_title('所有站点 - 平均MAE对比')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R2对比
        sns.barplot(data=model_avg_metrics, x='Model', y='R2', ax=axes[2])
        axes[2].set_title('所有站点 - 平均R²对比')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        avg_viz_file = os.path.join(CONFIG['VALIDATION_VISUALIZATIONS_DIR'], 'average_validation_metrics_comparison.png')
        plt.savefig(avg_viz_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"模型平均性能对比图已保存到: {avg_viz_file}")
    
    print("\n模型验证完成!")

if __name__ == "__main__":
    main()