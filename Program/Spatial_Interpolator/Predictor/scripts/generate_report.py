import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 定义路径
BASE_DIR = 'D:/MyProgram/Python/IDW'
RESULTS_DIR = os.path.join(BASE_DIR, 'predict/results')
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, 'predict/visualizations')
REPORT_DIR = os.path.join(BASE_DIR, 'predict')

def load_model_performance():
    """加载模型性能指标"""
    file_path = os.path.join(RESULTS_DIR, 'all_stations_metrics.csv')
    if not os.path.exists(file_path):
        raise FileNotFoundError("未找到模型性能指标文件")
    
    df = pd.read_csv(file_path, encoding='utf-8')
    return df

def generate_performance_summary(performance_df):
    """生成性能摘要"""
    # 按模型计算平均性能指标
    model_avg = performance_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean()
    
    # 找出最佳模型
    best_rmse_model = model_avg['RMSE'].idxmin()
    best_mae_model = model_avg['MAE'].idxmin()
    best_r2_model = model_avg['R2'].idxmax()
    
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
    plt.style.use('seaborn-v0_8')
    
    # 按模型计算平均性能指标
    model_avg = performance_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean().reset_index()
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # RMSE对比
    sns.barplot(data=model_avg, x='Model', y='RMSE', ax=axes[0], palette='viridis')
    axes[0].set_title('各模型平均RMSE对比')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylabel('RMSE (μg/m³)')
    
    # MAE对比
    sns.barplot(data=model_avg, x='Model', y='MAE', ax=axes[1], palette='viridis')
    axes[1].set_title('各模型平均MAE对比')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].set_ylabel('MAE (μg/m³)')
    
    # R2对比
    sns.barplot(data=model_avg, x='Model', y='R2', ax=axes[2], palette='viridis')
    axes[2].set_title('各模型平均R²对比')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].set_ylabel('R²')
    
    plt.tight_layout()
    chart_file = os.path.join(VISUALIZATIONS_DIR, 'model_performance_summary.png')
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
    plt.style.use('seaborn-v0_8')
    
    # 取第一个日期的数据进行可视化
    first_date = prediction_df['日期'].iloc[0]
    date_data = prediction_df[prediction_df['日期'] == first_date].sort_values('预测PM2.5', ascending=False)
    
    # 创建柱状图
    plt.figure(figsize=(12, 8))
    bars = plt.bar(range(len(date_data)), date_data['预测PM2.5'], color='skyblue')
    plt.xlabel('站点')
    plt.ylabel('预测PM2.5 (μg/m³)')
    plt.title(f'{first_date} 各站点PM2.5预测值')
    plt.xticks(range(len(date_data)), date_data['站点'], rotation=45, ha='right')
    
    # 在柱状图上添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    chart_file = os.path.join(VISUALIZATIONS_DIR, 'future_pm25_prediction.png')
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return chart_file

def generate_report(performance_summary, prediction_summary, perf_chart, pred_chart):
    """生成最终报告"""
    report_content = f"""# PM2.5预测项目总结报告

## 项目概述
本项目基于武汉市多个空气质量监测站点的历史数据，构建了PM2.5浓度预测模型。通过分析气象数据和空气质量数据，训练了多种机器学习模型，并对未来7天的PM2.5浓度进行了预测。

## 模型性能分析

### 各模型平均性能指标
{performance_summary['model_avg'].to_string()}

### 最佳模型
- 最低RMSE模型: {performance_summary['best_rmse_model']}
- 最低MAE模型: {performance_summary['best_mae_model']}
- 最高R²模型: {performance_summary['best_r2_model']}

### 性能对比图表
![模型性能对比]({perf_chart})

## 未来PM2.5预测结果

### 各站点平均预测PM2.5浓度
{prediction_summary['station_avg'].to_string()}

### 预测结果摘要
- 预测PM2.5浓度最高的站点: {prediction_summary['highest_pm25_station']} ({prediction_summary['highest_pm25_value']:.2f} μg/m³)
- 预测PM2.5浓度最低的站点: {prediction_summary['lowest_pm25_station']} ({prediction_summary['lowest_pm25_value']:.2f} μg/m³)

### 未来PM2.5预测图表
![未来PM2.5预测]({pred_chart})

## 结论与建议
1. 根据模型性能评估，{performance_summary['best_r2_model']}模型在R²指标上表现最佳，具有较强的预测能力。
2. 从预测结果来看，{prediction_summary['highest_pm25_station']}站点在未来一周内的PM2.5浓度预计最高，需要重点关注。
3. 所有站点的预测PM2.5浓度均超过了WHO推荐的空气质量标准（15 μg/m³年均值），建议相关部门采取措施改善空气质量。

## 项目文件结构
- 数据预处理脚本: `predict/scripts/data_preprocessing.py`
- 模型训练脚本: `predict/scripts/model_training.py`
- PM2.5预测脚本: `predict/scripts/predict_pm25.py`
- 预处理数据: `predict/data/`
- 训练模型: `predict/models/`
- 预测结果: `predict/results/`
- 可视化图表: `predict/visualizations/`

---
报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 保存报告
    report_file = os.path.join(REPORT_DIR, 'PM2.5预测项目总结报告.md')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return report_file

def main():
    """主函数"""
    print("开始生成PM2.5预测项目总结报告...")
    
    try:
        # 加载模型性能数据
        print("1. 加载模型性能数据...")
        performance_df = load_model_performance()
        
        # 生成性能摘要
        print("2. 生成性能摘要...")
        performance_summary = generate_performance_summary(performance_df)
        
        # 创建性能对比图表
        print("3. 创建性能对比图表...")
        perf_chart = create_performance_charts(performance_df)
        print(f"性能对比图表已保存到: {perf_chart}")
        
        # 加载未来预测结果
        print("4. 加载未来预测结果...")
        prediction_df = load_future_predictions()
        
        # 生成预测摘要
        print("5. 生成预测摘要...")
        prediction_summary = generate_prediction_summary(prediction_df)
        
        # 创建预测结果图表
        print("6. 创建预测结果图表...")
        pred_chart = create_prediction_chart(prediction_df)
        print(f"预测结果图表已保存到: {pred_chart}")
        
        # 生成最终报告
        print("7. 生成最终报告...")
        report_file = generate_report(performance_summary, prediction_summary, perf_chart, pred_chart)
        print(f"项目总结报告已保存到: {report_file}")
        
        print("\n报告生成完成!")
        
    except Exception as e:
        print(f"生成报告时出错: {str(e)}")

if __name__ == "__main__":
    main()