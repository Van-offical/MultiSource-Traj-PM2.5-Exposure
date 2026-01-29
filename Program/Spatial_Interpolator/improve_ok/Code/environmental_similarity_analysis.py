import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
import os
from datetime import datetime, timedelta

# 创建保存结果的目录
output_dir = r"D:\MyProgram\Python\IDW\improve_ok\result\environmental_similarity_analysis"
os.makedirs(output_dir, exist_ok=True)
data_dir = r"D:\MyProgram\Python\IDW\improve_ok\data"

def load_environmental_data():
    """加载环境数据"""
    print("正在加载环境数据...")
    file_path = os.path.join(data_dir, "environmental_similarity\\grid_environmental_data.csv")
    env_data = pd.read_csv(file_path)
    print(f"环境数据加载完成，共有 {len(env_data)} 行数据")
    return env_data

def load_pm25_data():
    """加载PM2.5数据"""
    print("正在加载PM2.5数据...")
    # 加载各站点污染物数据 并统计每个站点相对其他站点细颗粒物的平均偏差情况
    station_files = []
    for file in os.listdir(os.path.join(data_dir, "station_hourly_data")):
        if file.endswith(".csv"):
            station_files.append(file)
    
    # 读取站点数据
    daily_data = {}
    for station_file in station_files:
        # 文件名：沉湖七壕_hourly_prepared.csv 提取站点名称
        station = station_file.split("_hourly_prepared.csv")[0]
        file_path = os.path.join(data_dir, "station_hourly_data", station_file)
        df = pd.read_csv(file_path)
        # 只保留日期和PM2.5列，按日期排序
        df = df[['日期', '细颗粒物']].sort_values('日期')
        daily_data[station] = df
        print(f"加载 {station} 数据完成，共 {len(df)} 条记录")
    # 统计每个站点相对其他站点的PM2.5平均偏差
    pm25_stats = {}
    for station in daily_data:
        pm25_stats[station] = {}
        for other_station in daily_data:
            if other_station != station:
                # 计算PM2.5的平均偏差
                pm25_diff = daily_data[other_station]['细颗粒物'] - daily_data[station]['细颗粒物']
                pm25_stats[station][other_station] = pm25_diff.mean()
    
    
    return pm25_stats, daily_data
def calculate_environmental_similarity(env_data):
    """计算环境相似度矩阵"""
    print("正在计算环境相似度...")
    
    # 提取环境指标列（前8列为土地利用类型，后面是其他环境指标）
    feature_columns = env_data.columns[1:]  # 排除第一列grid_cell
    
    # 获取所有网格单元
    grid_cells = env_data['grid_id'].tolist()
    
    # 提取特征数据并处理缺失值
    features = env_data[feature_columns].values
    
    # 检查并处理NaN值
    if np.isnan(features).any():
        print("警告：特征数据中存在NaN值，使用均值填充")
        # 使用每列的均值填充NaN值
        col_means = np.nanmean(features, axis=0)
        inds = np.where(np.isnan(features))
        features[inds] = np.take(col_means, inds[1])
    
    
    # 计算欧氏距离
    distances = pdist(features, metric='euclidean')
    
    # 转换为方形距离矩阵
    distance_matrix = squareform(distances)
    
    # 转换为相似度矩阵（使用高斯核函数）
    sigma = np.std(distance_matrix)
    if sigma == 0:
        sigma = 1
    similarity_matrix = np.exp(-distance_matrix**2 / (2 * sigma**2))
    
    print(f"环境相似度计算完成，矩阵大小: {similarity_matrix.shape}")
    return similarity_matrix, grid_cells

def map_stations_to_grids(pm25_stats):
    """将站点映射到网格单元"""
    print("正在将站点映射到网格单元...")
    
    # 加载站点经纬度与网格映射数据
    mapping_file = os.path.join(data_dir, r"station_info\station_lng_lat_with_grid.csv")
    station_grid_mapping = pd.read_csv(mapping_file)
    
    # 创建站点到网格的映射字典
    station_to_grid = dict(zip(station_grid_mapping['station_name'], station_grid_mapping['grid_id']))
    
    # 过滤掉没有匹配网格的站点
    mapped_stations = []
    unmapped_stations = []
    
    for station in pm25_stats.keys():
        if station in station_to_grid:
            mapped_stations.append((station, station_to_grid[station]))
        else:
            unmapped_stations.append(station)
    
    print(f"站点映射完成，成功映射 {len(mapped_stations)} 个站点")
    if unmapped_stations:
        print(f"未映射的站点: {unmapped_stations}")
        
    return dict(mapped_stations)

def calculate_station_similarities(similarity_matrix, grid_cells, station_grid_mapping):
    """计算站点间的环境相似度"""
    print("正在计算站点间环境相似度...")
    
    stations = list(station_grid_mapping.keys())
    station_similarities = []
    
    for i, station1 in enumerate(stations):
        grid1 = station_grid_mapping[station1]
        if grid1 not in grid_cells:
            print(f"警告：{station1} 对应的网格 {grid1} 不存在于环境数据中")
            continue
            
        idx1 = grid_cells.index(grid1)
        
        for j, station2 in enumerate(stations):
            if i >= j:  # 避免重复计算和自相似度
                continue
                
            grid2 = station_grid_mapping[station2]
            if grid2 not in grid_cells:
                print(f"警告：{station2} 对应的网格 {grid2} 不存在于环境数据中")
                continue
                
            idx2 = grid_cells.index(grid2)
            
            # 获取环境相似度
            env_similarity = similarity_matrix[idx1, idx2]
            
            station_similarities.append({
                'station1': station1,
                'station2': station2,
                'environmental_similarity': env_similarity
            })
    
    print(f"站点间环境相似度计算完成，共 {len(station_similarities)} 对站点")
    return pd.DataFrame(station_similarities)

def calculate_daily_pm25_differences(daily_data, station_pairs):
    """计算每日PM2.5差异"""
    print("正在计算每日PM2.5差异...")
    
    daily_differences = []
    
    # 获取所有日期
    all_dates = set()
    for data in daily_data.values():
        all_dates.update(data['日期'].tolist())
    
    sorted_dates = sorted(list(all_dates))
    print(f"共有 {len(sorted_dates)} 天的数据")
    
    # 对每一对站点计算每日差异
    for _, pair in station_pairs.iterrows():
        station1, station2 = pair['station1'], pair['station2']
        
        if station1 not in daily_data or station2 not in daily_data:
            continue
            
        data1 = daily_data[station1]
        data2 = daily_data[station2]
        
        # 合并数据以对齐日期
        merged = pd.merge(data1, data2, on='日期', suffixes=(f'_{station1}', f'_{station2}'))
        
        for _, row in merged.iterrows():
            date = row['日期']
            pm25_1 = row[f'细颗粒物_{station1}']
            pm25_2 = row[f'细颗粒物_{station2}']
            
            # 计算绝对差异
            difference = abs(pm25_1 - pm25_2)
            
            daily_differences.append({
                'date': date,
                'station1': station1,
                'station2': station2,
                'pm25_difference': difference,
                'environmental_similarity': pair['environmental_similarity']
            })
    
    print(f"每日PM2.5差异计算完成，共 {len(daily_differences)} 条记录")
    return pd.DataFrame(daily_differences)

def analyze_similarity_vs_difference(pm25_stats, station_similarities):
    """分析环境相似度与PM2.5差异的关系"""
    print("正在分析环境相似度与PM2.5差异的关系...")
    station_differences = []

    for station1, station2 in station_similarities[['station1', 'station2']].values:
        if station1 in pm25_stats:
            station1_stats = pm25_stats[station1]
            if station2 in station1_stats:
                diff = station1_stats[station2]
                similarity = station_similarities[(station_similarities['station1'] == station1) & 
                                                (station_similarities['station2'] == station2)]['environmental_similarity'].values[0]
                station_differences.append({
                    'station1': station1,
                    'station2': station2,
                    'pm25_difference': abs(diff),
                    'environmental_similarity': similarity
                })
    station_differences = pd.DataFrame(station_differences)
    # 计算相关系数
    correlation = station_differences['environmental_similarity'].corr(station_differences['pm25_difference'])
    print(f"环境相似度与PM2.5差异的相关系数: {correlation:.4f}")

    return station_differences, correlation
        
                                                

            

        

def create_visualizations(daily_differences, correlation):
    """创建可视化图表"""
    print("正在生成可视化图表...")
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('环境相似度与PM2.5差异分析', fontsize=16)
    
    # 1. 散点图：环境相似度 vs PM2.5差异
    axes[0, 0].scatter(daily_differences['environmental_similarity'], daily_differences['pm25_difference'], 
                      alpha=0.5, s=20)
    axes[0, 0].set_xlabel('环境相似度')
    axes[0, 0].set_ylabel('PM2.5差异 (μg/m³)')
    axes[0, 0].set_title(f'环境相似度与PM2.5差异关系\n相关系数: {correlation:.4f}')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 箱线图：不同相似度组的PM2.5差异
    sns.boxplot(data=daily_differences, x='similarity_group', y='pm25_difference', ax=axes[0, 1])
    axes[0, 1].set_xlabel('环境相似度组')
    axes[0, 1].set_ylabel('PM2.5差异 (μg/m³)')
    axes[0, 1].set_title('不同环境相似度组的PM2.5差异分布')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. 直方图：环境相似度分布
    axes[1, 0].hist(daily_differences['environmental_similarity'], bins=50, alpha=0.7, color='skyblue')
    axes[1, 0].set_xlabel('环境相似度')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].set_title('环境相似度分布')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 直方图：PM2.5差异分布
    axes[1, 1].hist(daily_differences['pm25_difference'], bins=50, alpha=0.7, color='lightcoral')
    axes[1, 1].set_xlabel('PM2.5差异 (μg/m³)')
    axes[1, 1].set_ylabel('频次')
    axes[1, 1].set_title('PM2.5差异分布')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, "similarity_vs_pm25_difference.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"可视化图表已保存到: {output_path}")

def save_results(station_similarities, daily_differences, correlation, p_value, group_stats):
    """保存分析结果"""
    print("正在保存分析结果...")
    
    # 保存站点间相似度
    similarity_output = os.path.join("D:\\MyProgram\\Python\\IDW\\environmental_similarity_analysis", "station_environmental_similarities.csv")
    station_similarities.to_csv(similarity_output, index=False, encoding='utf-8-sig')
    
    # 保存每日差异数据
    differences_output = os.path.join("D:\\MyProgram\\Python\\IDW\\environmental_similarity_analysis", "daily_pm25_differences.csv")
    daily_differences.to_csv(differences_output, index=False, encoding='utf-8-sig')
    
    # 保存统计摘要
    summary_output = os.path.join("D:\\MyProgram\\Python\\IDW\\environmental_similarity_analysis", "analysis_summary.md")
    with open(summary_output, 'w', encoding='utf-8') as f:
        f.write("# 环境相似度与PM2.5差异分析报告\n\n")
        f.write("## 分析概述\n")
        f.write("本报告分析了基于环境因素（包括土地利用类型和其他环境指标）计算的站点间相似度与PM2.5浓度差异之间的关系。\n\n")
        f.write("## 主要发现\n")
        f.write(f"- 环境相似度与PM2.5差异的相关系数: {correlation:.4f}\n")
        f.write(f"- 相关性显著性 (p-value): {p_value:.4f}\n")
        f.write(f"- 分析的站点对数: {len(station_similarities)}\n")
        f.write(f"- 分析的日数据点数: {len(daily_differences)}\n\n")
        f.write("## 不同相似度组的PM2.5差异统计\n")
        f.write(group_stats.to_string())
        f.write("\n\n## 结论\n")
        if abs(correlation) > 0.3 and p_value < 0.05:
            f.write("环境相似度与PM2.5差异之间存在显著相关性。")
        else:
            f.write("环境相似度与PM2.5差异之间相关性较弱，可能需要考虑其他因素。")
    
    print(f"分析结果已保存到: {summary_output}")

def main():
    """主函数"""
    print("开始环境相似度与PM2.5差异分析...")
    
    # 1. 加载数据
    env_data = load_environmental_data()
    pm25_stats, daily_data = load_pm25_data()
    
    # 2. 计算环境相似度
    similarity_matrix, grid_cells = calculate_environmental_similarity(env_data)
    
    # 3. 映射站点到网格
    station_grid_mapping = map_stations_to_grids(pm25_stats)
    
    # 4. 计算站点间相似度
    station_similarities = calculate_station_similarities(similarity_matrix, grid_cells, station_grid_mapping)

    
    
    # 6. 分析关系
    diff_pd, correlation = analyze_similarity_vs_difference(pm25_stats, station_similarities)
    
    # 7. 创建可视化
    create_visualizations(diff_pd, correlation)
    
    # 8. 保存结果
    save_results(station_similarities, diff_pd, correlation, p_value, group_stats)
    
    print("环境相似度与PM2.5差异分析完成！")

if __name__ == "__main__":
    main()