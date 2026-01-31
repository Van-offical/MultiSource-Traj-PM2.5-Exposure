import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

from similar_analysis import get_similarity_between_two

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_station_data():
    """加载站点数据"""
    # 加载站点映射数据
    station_mapping_file = r"..\..\data\station_info\station_lng_lat_with_grid.csv"
    station_mapping = pd.read_csv(station_mapping_file)
    
    # 创建站点名称到网格ID的映射
    station_to_grid = dict(zip(station_mapping['station_name'], station_mapping['grid_id']))
    
    return station_mapping, station_to_grid

def load_pm25_data(station_names):
    """加载PM2.5数据"""
    pm25_data = {}
    
    for station in station_names:
        file_path = r"..\..\Data\station_hourly_data\{station}_hourly_prepared.csv".format(station=station)
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                # 只取细颗粒物(PM2.5)列的数据
                pm25_data[station] = df['细颗粒物'].dropna().tolist()
            except Exception as e:
                print(f"读取{station}的PM2.5数据时出错: {e}")
                pm25_data[station] = []
        else:
            print(f"找不到{station}的PM2.5数据文件")
            pm25_data[station] = []
    
    return pm25_data

def calculate_all_similarities_for_station(target_station, station_to_grid):
    """计算目标站点与其他所有站点的相似度"""
    csv_path = r"..\..\data\environmental_similarity\grid_environmental_data.csv"
    target_grid = station_to_grid.get(target_station)
    
    if not target_grid:
        print(f"找不到站点 {target_station} 的网格ID")
        return []
    
    similarities = []
    
    for station_name, grid_id in station_to_grid.items():
        if station_name == target_station:
            continue
            
        try:
            # 使用新的权重字典格式调用相似度计算方法
            weights = {'land_use': 0.7, 'environment': 0.3}
            result = get_similarity_between_two(csv_path, target_grid, grid_id, weights=weights)
            result['station1'] = target_station
            result['station2'] = station_name
            similarities.append(result)
        except Exception as e:
            print(f"计算{target_station}与{station_name}的相似度时出错: {e}")
    
    # 按总相似度从高到低排序
    similarities.sort(key=lambda x: x['total_similarity'], reverse=True)
    
    return similarities

def calculate_pm25_differences(target_station, pm25_data):
    """计算目标站点与其他站点的PM2.5差异"""
    if target_station not in pm25_data or not pm25_data[target_station]:
        print(f"没有{target_station}的PM2.5数据")
        return []
    
    target_values = pm25_data[target_station]
    differences = []
    
    for station, values in pm25_data.items():
        if station == target_station or not values:
            continue
            
        # 计算相同长度的数据差异
        min_length = min(len(target_values), len(values))
        if min_length > 0:
            target_subset = target_values[:min_length]
            station_subset = values[:min_length]
            
            # 计算平均差异
            avg_diff = np.mean([abs(t - s) for t, s in zip(target_subset, station_subset)])
            differences.append({
                'station': station,
                'avg_pm25_difference': avg_diff
            })
    
    return differences

def merge_similarity_and_pm25(similarities, pm25_differences):
    """合并相似度和PM2.5差异数据"""
    # 创建PM2.5差异字典
    pm25_dict = {item['station']: item['avg_pm25_difference'] for item in pm25_differences}
    
    # 合并数据
    merged_data = []
    for item in similarities:
        station2 = item['station2']
        if station2 in pm25_dict:
            merged_item = item.copy()
            merged_item['avg_pm25_difference'] = pm25_dict[station2]
            merged_data.append(merged_item)
    
    return merged_data



def save_results_to_file(similarities, merged_data, target_station, output_dir):
    """将结果保存到文件"""
    # 保存相似度排序结果
    similarity_df = pd.DataFrame(similarities)
    similarity_file = os.path.join(output_dir, f"{target_station}_similarities_sorted.csv")
    similarity_df.to_csv(similarity_file, index=False, encoding='utf-8-sig')
    print(f"已保存 {target_station} 的相似度排序结果到: {similarity_file}")
    
    # 保存合并后的数据
    if merged_data:
        merged_df = pd.DataFrame(merged_data)
        merged_file = os.path.join(output_dir, f"{target_station}_similarity_pm25_merged.csv")
        merged_df.to_csv(merged_file, index=False, encoding='utf-8-sig')
        print(f"已保存 {target_station} 的相似度与PM2.5差异合并数据到: {merged_file}")

def collect_all_stations_data(output_dir):
    """收集所有站点的合并数据用于整体分析"""
    import glob
    
    # 查找所有合并后的数据文件
    merged_files_pattern = os.path.join(output_dir, "*_similarity_pm25_merged.csv")
    merged_files = glob.glob(merged_files_pattern)
    
    if not merged_files:
        print("未找到任何合并后的数据文件")
        return pd.DataFrame()
    
    all_data = []
    for file_path in merged_files:
        try:
            df = pd.read_csv(file_path)
            # 添加来源站点信息
            source_station = os.path.basename(file_path).replace("_similarity_pm25_merged.csv", "")
            df['source_station'] = source_station
            all_data.append(df)
        except Exception as e:
            print(f"读取文件 {file_path} 时出错: {e}")
    
    if all_data:
        # 合并所有站点的数据
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"成功收集到 {len(combined_df)} 条数据记录来自 {len(merged_files)} 个站点")
        return combined_df
    else:
        print("未能收集到任何有效数据")
        return pd.DataFrame()

def create_combined_visualization(combined_df, output_dir):
    """创建所有站点的综合可视化图表"""
    if combined_df.empty or len(combined_df) == 0:
        print("没有数据可用于综合可视化")
        return None
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # 绘制散点图
    scatter = ax.scatter(
        combined_df['total_similarity'], 
        combined_df['avg_pm25_difference'],
        c=combined_df['avg_pm25_difference'],
        cmap='viridis',
        s=80,
        alpha=0.6,
        edgecolors='gray',
        linewidth=0.3
    )
    
    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('平均PM2.5差异 (μg/m³)', fontsize=14)
    
    # 计算并显示所有数据的相关性
    if len(combined_df) > 1:
        correlation, p_value = pearsonr(combined_df['total_similarity'], combined_df['avg_pm25_difference'])
        correlation_text = f'总体相关系数: {correlation:.4f}\np-value: {p_value:.4f}\n数据点数: {len(combined_df)}'
        
        # 添加相关性信息
        ax.text(
            0.05, 0.95, correlation_text,
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
            fontsize=12
        )
    else:
        print('数据不足，无法计算总体相关性')
    
    # 设置图表标题和标签
    ax.set_title('所有站点的环境相似度与PM2.5差异关系（综合分析）', fontsize=16, pad=20, weight='bold')
    ax.set_xlabel('综合环境相似度', fontsize=14)
    ax.set_ylabel('平均PM2.5差异 (μg/m³)', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # 调整刻度标签大小
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    # 保存图形
    filename = "all_stations_similarity_pm25_analysis_combined.png"
    filepath = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"已保存所有站点的综合分析图表到: {filepath}")
    return filepath

def process_single_station(target_station, station_to_grid, pm25_data, output_dir):
    """处理单个站点"""
    print(f"\n{'='*60}")
    print(f"正在处理站点: {target_station}")
    print(f"{'='*60}")
    
    # 计算相似度
    print(f"正在计算 {target_station} 与其他所有站点的环境相似度...")
    similarities = calculate_all_similarities_for_station(target_station, station_to_grid)
    
    if not similarities:
        print(f"未能计算 {target_station} 的相似度")
        return
    
    # 显示排序结果
    print(f"\n{target_station} 站点与其他站点按环境相似度排序（从高到低）:")
    print("-" * 80)
    print(f"{'排名':<4} {'对比站点':<15} {'土地利用相似度':<12} {'环境相似度':<10} {'综合相似度':<10}")
    print("-" * 80)
    for i, item in enumerate(similarities[:10]):  # 只显示前10个
        print(f"{i+1:<4} {item['station2']:<15} {item['land_use_similarity']:<12.4f} {item['environment_similarity']:<10.4f} {item['total_similarity']:<10.4f}")
    
    if len(similarities) > 10:
        print(f"... 还有 {len(similarities) - 10} 个站点未显示")
    
    # 计算PM2.5差异
    print(f"正在计算PM2.5差异...")
    pm25_differences = calculate_pm25_differences(target_station, pm25_data)
    
    # 合并数据
    merged_data = merge_similarity_and_pm25(similarities, pm25_differences)
    
    # 保存结果到文件
    save_results_to_file(similarities, merged_data, target_station, output_dir)

def main():
    """主函数"""
    print("=" * 60)
    print("开始批量计算所有站点的环境相似度")
    print("=" * 60)
    
    # 加载站点数据
    station_mapping, station_to_grid = load_station_data()
    print(f"共找到 {len(station_to_grid)} 个站点")
    
    # 加载PM2.5数据
    print(f"正在加载PM2.5数据...")
    all_stations = list(station_to_grid.keys())
    pm25_data = load_pm25_data(all_stations)
    
    # 创建输出目录
    output_dir = r"..\..\Result\similarity_analysis"
    os.makedirs(output_dir, exist_ok=True)
    print(f"将结果保存到目录: {output_dir}")
    
    # 处理所有站点
    for i, target_station in enumerate(all_stations):
        try:
            print(f"\n[{i+1}/{len(all_stations)}] 处理站点: {target_station}")
            process_single_station(target_station, station_to_grid, pm25_data, output_dir)
        except Exception as e:
            print(f"处理站点 {target_station} 时发生错误: {e}")
            continue
    
    # 收集并可视化所有站点的综合数据
    print("\n正在收集所有站点的数据以进行综合分析...")
    combined_df = collect_all_stations_data(output_dir)
    
    if not combined_df.empty:
        print("正在生成所有站点的综合可视化图表...")
        combined_viz_path = create_combined_visualization(combined_df, output_dir)
        if combined_viz_path:
            print(f"✓ 所有站点的综合分析图表已保存到: {combined_viz_path}")
        else:
            print("✗ 未能生成所有站点的综合分析图表")
    else:
        print("没有足够的数据来生成综合分析图表")
    
    print("\n" + "=" * 60)
    print("所有站点分析完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()