import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import matplotlib.font_manager as fm
# 先设置seaborn样式
plt.style.use('seaborn-v0_8')

# 设置中文字体，确保中文能够正常显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义路径
BASE_DIR = 'D:/MyProgram/Python/IDW'
RESULTS_DIR = os.path.join(BASE_DIR, 'predict/results')
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, 'predict/visualizations')

def load_model_performance():
    """加载所有模型性能数据"""
    # 直接加载综合指标文件
    combined_metrics_file = os.path.join(RESULTS_DIR, 'all_stations_metrics.csv')
    if os.path.exists(combined_metrics_file):
        # 检查文件是否为空
        if os.path.getsize(combined_metrics_file) > 0:
            df = pd.read_csv(combined_metrics_file, encoding='utf-8')
            return df
        else:
            raise ValueError("综合性能指标文件为空")
    else:
        raise FileNotFoundError("未找到综合性能指标文件")

def generate_performance_summary(performance_df):
    """生成性能摘要"""
    # 按模型计算平均性能指标
    model_avg = performance_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
    
    # 找出最佳模型
    best_rmse_model = model_avg.loc[model_avg['RMSE'].idxmin(), 'Model']
    best_mae_model = model_avg.loc[model_avg['MAE'].idxmin(), 'Model']
    best_r2_model = model_avg.loc[model_avg['R2'].idxmax(), 'Model']
    
    summary = {
        'model_avg': model_avg,
        'best_rmse_model': best_rmse_model,
        'best_mae_model': best_mae_model,
        'best_r2_model': best_r2_model
    }
    
    return summary

def create_performance_charts(performance_df):
    """创建性能对比图表"""
    # 设置图表样式
    # plt.style.use('seaborn-v0_8')
    
    # 按模型计算平均性能指标
    model_avg = performance_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # RMSE对比
    sns.barplot(data=model_avg, x='Model', y='RMSE', ax=axes[0], palette='viridis')
    axes[0].set_title('各模型平均RMSE对比', fontsize=14, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylabel('RMSE (μg/m^3)', fontsize=12)
    
    # MAE对比
    sns.barplot(data=model_avg, x='Model', y='MAE', ax=axes[1], palette='viridis')
    axes[1].set_title('各模型平均MAE对比', fontsize=14, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].set_ylabel('MAE (μg/m^3)', fontsize=12)
    
    # R2对比
    sns.barplot(data=model_avg, x='Model', y='R2', ax=axes[2], palette='viridis')
    axes[2].set_title('各模型平均R^2对比', fontsize=14, fontweight='bold')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].set_ylabel('R^2', fontsize=12)
    
    plt.tight_layout()
    chart_file = os.path.join(VISUALIZATIONS_DIR, 'model_performance_summary_fixed.png')
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return chart_file

def load_future_predictions():
    """加载未来预测结果"""
    file_path = os.path.join(RESULTS_DIR, 'future_pm25_predictions_7days.csv')
    if not os.path.exists(file_path):
        raise FileNotFoundError("未找到未来预测结果文件")
    
    df = pd.read_csv(file_path, encoding='utf-8')
    return df

def generate_prediction_summary(prediction_df):
    """生成预测摘要"""
    # 按站点计算平均预测值
    station_avg = prediction_df.groupby('站点')['预测PM2.5'].mean().sort_values(ascending=False)
    
    # 找出预测PM2.5最高的站点和最低的站点
    highest_pm25_station = station_avg.index[0]
    lowest_pm25_station = station_avg.index[-1]
    highest_pm25_value = station_avg.iloc[0]
    lowest_pm25_value = station_avg.iloc[-1]
    
    summary = {
        'station_avg': station_avg,
        'highest_pm25_station': highest_pm25_station,
        'lowest_pm25_station': lowest_pm25_station,
        'highest_pm25_value': highest_pm25_value,
        'lowest_pm25_value': lowest_pm25_value
    }
    
    return summary

def create_prediction_chart(prediction_df):
    """创建预测结果图表"""
    # 设置图表样式
    # plt.style.use('seaborn-v0_8')
    
    # 取第一个日期的数据进行可视化
    first_date = prediction_df['日期'].iloc[0]
    date_data = prediction_df[prediction_df['日期'] == first_date].sort_values('预测PM2.5', ascending=False)
    
    # 创建柱状图
    plt.figure(figsize=(12, 8))
    bars = plt.bar(range(len(date_data)), date_data['预测PM2.5'], color='skyblue')
    plt.xlabel('站点', fontsize=12)
    plt.ylabel('预测PM2.5 (μg/m^3)', fontsize=12)
    plt.title(f'{first_date} 各站点PM2.5预测值', fontsize=14, fontweight='bold')
    plt.xticks(range(len(date_data)), date_data['站点'], rotation=45, ha='right')
    
    # 在柱状图上添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    chart_file = os.path.join(VISUALIZATIONS_DIR, 'future_pm25_prediction_fixed.png')
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return chart_file

def regenerate_station_charts():
    """重新生成各站点的性能对比图表"""
    # 加载所有站点的综合性能指标
    combined_metrics_file = os.path.join(RESULTS_DIR, 'all_stations_metrics.csv')
    if not os.path.exists(combined_metrics_file):
        raise FileNotFoundError("未找到所有站点的综合性能指标文件")
    
    combined_metrics = pd.read_csv(combined_metrics_file, encoding='utf-8')
    
    # 获取所有站点名称
    stations = combined_metrics['Station'].unique()
    
    regenerated_files = []
    
    for station in stations:
        # 筛选特定站点的数据
        station_data = combined_metrics[combined_metrics['Station'] == station]
        
        # 创建图表
        # plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # RMSE对比
        sns.barplot(data=station_data, x='Model', y='RMSE', ax=axes[0])
        axes[0].set_title(f'{station} - RMSE对比', fontsize=14, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MAE对比
        sns.barplot(data=station_data, x='Model', y='MAE', ax=axes[1])
        axes[1].set_title(f'{station} - MAE对比', fontsize=14, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R2对比
        sns.barplot(data=station_data, x='Model', y='R2', ax=axes[2])
        axes[2].set_title(f'{station} - R^2对比', fontsize=14, fontweight='bold')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        viz_file = os.path.join(VISUALIZATIONS_DIR, f'{station}_metrics_comparison_fixed.png')
        plt.savefig(viz_file, dpi=300, bbox_inches='tight')
        plt.close()
        regenerated_files.append(viz_file)
        print(f"已重新生成图表: {viz_file}")
    
    # 创建模型间对比的可视化（所有站点平均）
    # plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 按模型计算平均性能指标
    model_avg_metrics = combined_metrics.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
    
    # RMSE对比
    sns.barplot(data=model_avg_metrics, x='Model', y='RMSE', ax=axes[0])
    axes[0].set_title('所有站点 - 平均RMSE对比', fontsize=14, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    
    # MAE对比
    sns.barplot(data=model_avg_metrics, x='Model', y='MAE', ax=axes[1])
    axes[1].set_title('所有站点 - 平均MAE对比', fontsize=14, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    
    # R2对比
    sns.barplot(data=model_avg_metrics, x='Model', y='R2', ax=axes[2])
    axes[2].set_title('所有站点 - 平均R^2对比', fontsize=14, fontweight='bold')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    avg_viz_file = os.path.join(VISUALIZATIONS_DIR, 'average_metrics_comparison_fixed.png')
    plt.savefig(avg_viz_file, dpi=300, bbox_inches='tight')
    plt.close()
    regenerated_files.append(avg_viz_file)
    print(f"已重新生成图表: {avg_viz_file}")
    
    return regenerated_files

def main():
    """主函数"""
    print("开始重新生成可视化图表...")
    
    # 创建可视化目录（如果不存在）
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)
    
    try:
        # 1. 重新生成各站点性能对比图表
        print("1. 重新生成各站点性能对比图表...")
        station_charts = regenerate_station_charts()
        print(f"已重新生成 {len(station_charts)} 个站点图表")
        
        # 2. 加载模型性能数据
        print("2. 加载模型性能数据...")
        performance_df = load_model_performance()
        
        # 3. 生成性能摘要
        print("3. 生成性能摘要...")
        performance_summary = generate_performance_summary(performance_df)
        
        # 4. 创建性能对比图表
        print("4. 创建性能对比图表...")
        perf_chart = create_performance_charts(performance_df)
        print(f"性能对比图表已保存到: {perf_chart}")
        
        # # 5. 加载未来预测结果
        # print("5. 加载未来预测结果...")
        # prediction_df = load_future_predictions()
        
        # # 6. 生成预测摘要
        # print("6. 生成预测摘要...")
        # prediction_summary = generate_prediction_summary(prediction_df)
        
        # # 7. 创建预测结果图表
        # print("7. 创建预测结果图表...")
        # pred_chart = create_prediction_chart(prediction_df)
        # print(f"预测结果图表已保存到: {pred_chart}")
        
        print("\n所有图表已重新生成完成!")
        print(f"新生成的图表文件:")
        print(f"- 站点性能对比图表: {len(station_charts)} 个")
        print(f"- 模型性能汇总图表: {perf_chart}")
        # print(f"- 未来预测结果图表: {pred_chart}")
        
    except Exception as e:
        print(f"重新生成图表时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()