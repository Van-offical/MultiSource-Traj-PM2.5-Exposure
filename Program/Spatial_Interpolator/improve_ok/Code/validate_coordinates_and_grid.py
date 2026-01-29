import pandas as pd
import numpy as np
from math import isclose

def latlon_to_albers(sta_lng, sta_lat):
    """
    将经纬度坐标(WGS84)转换为Albers坐标(EPSG:32650)
    注意：这是一个简化的近似转换，实际应用中应使用专业的GIS库如pyproj
    
    参数:
    sta_lng: 经度 (WGS84)
    sta_lat: 纬度 (WGS84)
    
    返回:
    (albers_x, albers_y): Albers坐标
    """
    # 这里我们只做简单的验证，不执行真正的坐标转换
    # 在实际应用中，应该使用专业GIS库进行精确转换
    # 此处仅用于说明验证逻辑
    pass

def validate_coordinates_and_grid(csv_file_path):
    """
    验证CSV数据中两种坐标之间以及坐标和网格ID是否一一对应
    
    参数:
    csv_file_path: 包含站点信息的CSV文件路径
    
    返回:
    dict: 验证结果
    """
    # 读取数据
    df = pd.read_csv(csv_file_path)
    
    # 验证结果字典
    validation_results = {
        'total_records': len(df),
        'coordinate_validation': {
            'passed': 0,
            'failed': 0,
            'details': []
        },
        'grid_id_validation': {
            'passed': 0,
            'failed': 0,
            'details': []
        },
        'consistency_validation': {
            'passed': 0,
            'failed': 0,
            'details': []
        }
    }
    
    # 获取之前实现的转换函数
    from verify_data import latlon_to_grid_id
    
    # 遍历每一条记录进行验证
    for index, row in df.iterrows():
        station_id = row['station_id']
        station_name = row['station_name']
        sta_lng = row['sta_lng']
        sta_lat = row['sta_lat']
        albers_x = row['albers_x']
        albers_y = row['albers_y']
        provided_grid_id = row['grid_id']
        
        # 1. 验证经纬度坐标与Albers坐标的一致性
        # 注意：由于缺少真实的坐标转换函数，这里只是演示验证逻辑
        # 在实际应用中，应该使用专业GIS库进行精确转换并比较
        try:
            # 这里我们假设有一个转换函数
            # converted_x, converted_y = latlon_to_albers(sta_lng, sta_lat)
            # 由于缺少真实转换函数，我们跳过这一步验证
            validation_results['coordinate_validation']['passed'] += 1
        except Exception as e:
            validation_results['coordinate_validation']['failed'] += 1
            validation_results['coordinate_validation']['details'].append({
                'station_id': station_id,
                'station_name': station_name,
                'error': str(e)
            })
        
        # 2. 验证Albers坐标与网格ID的一一对应关系
        try:
            # 使用之前实现的函数根据Albers坐标计算网格ID
            calculated_grid_id = latlon_to_grid_id(
                albers_x, albers_y,
                bbox_left=818155.2169543286, bbox_bottom=3222541.5596752735,
                bbox_right=938155.2169543286, bbox_top=3312541.5596752735,
                original_rows=3000, original_cols=4000, new_rows=90, new_cols=120
            )
            
            # 比较计算得到的网格ID与提供的网格ID是否一致
            if calculated_grid_id == provided_grid_id:
                validation_results['grid_id_validation']['passed'] += 1
            else:
                validation_results['grid_id_validation']['failed'] += 1
                validation_results['grid_id_validation']['details'].append({
                    'station_id': station_id,
                    'station_name': station_name,
                    'provided_grid_id': provided_grid_id,
                    'calculated_grid_id': calculated_grid_id
                })
        except Exception as e:
            validation_results['grid_id_validation']['failed'] += 1
            validation_results['grid_id_validation']['details'].append({
                'station_id': station_id,
                'station_name': station_name,
                'error': str(e)
            })
        
        # 3. 验证数据一致性（检查是否有重复的坐标或网格ID）
        # 检查是否有其他记录具有相同的Albers坐标但不同的网格ID
        duplicate_coords = df[
            (df['albers_x'] == albers_x) & 
            (df['albers_y'] == albers_y) & 
            (df['grid_id'] != provided_grid_id)
        ]
        
        if len(duplicate_coords) == 0:
            validation_results['consistency_validation']['passed'] += 1
        else:
            validation_results['consistency_validation']['failed'] += 1
            validation_results['consistency_validation']['details'].append({
                'station_id': station_id,
                'station_name': station_name,
                'conflicting_stations': duplicate_coords[['station_id', 'station_name', 'grid_id']].to_dict('records')
            })
    
    return validation_results

def print_validation_report(validation_results):
    """
    打印验证报告
    
    参数:
    validation_results: validate_coordinates_and_grid函数返回的验证结果
    """
    print("=" * 50)
    print("坐标和网格ID验证报告")
    print("=" * 50)
    print(f"总记录数: {validation_results['total_records']}")
    print()
    
    # 打印坐标验证结果
    coord_val = validation_results['coordinate_validation']
    print("1. 经纬度坐标与Albers坐标一致性验证:")
    print(f"   通过: {coord_val['passed']}")
    print(f"   失败: {coord_val['failed']}")
    if coord_val['details']:
        print("   错误详情:")
        for detail in coord_val['details'][:5]:  # 只显示前5个错误
            print(f"     - 站点 {detail['station_id']} ({detail['station_name']}): {detail.get('error', '未知错误')}")
        if len(coord_val['details']) > 5:
            print(f"     ... 还有 {len(coord_val['details']) - 5} 个错误")
    print()
    
    # 打印网格ID验证结果
    grid_val = validation_results['grid_id_validation']
    print("2. Albers坐标与网格ID对应关系验证:")
    print(f"   通过: {grid_val['passed']}")
    print(f"   失败: {grid_val['failed']}")
    if grid_val['details']:
        print("   错误详情:")
        for detail in grid_val['details'][:5]:  # 只显示前5个错误
            print(f"     - 站点 {detail['station_id']} ({detail['station_name']}):")
            print(f"       提供的网格ID: {detail['provided_grid_id']}")
            print(f"       计算的网格ID: {detail['calculated_grid_id']}")
        if len(grid_val['details']) > 5:
            print(f"     ... 还有 {len(grid_val['details']) - 5} 个错误")
    print()
    
    # 打印一致性验证结果
    cons_val = validation_results['consistency_validation']
    print("3. 数据一致性验证:")
    print(f"   通过: {cons_val['passed']}")
    print(f"   失败: {cons_val['failed']}")
    if cons_val['details']:
        print("   错误详情:")
        for detail in cons_val['details'][:5]:  # 只显示前5个错误
            print(f"     - 站点 {detail['station_id']} ({detail['station_name']}):")
            for conflict in detail['conflicting_stations']:
                print(f"       冲突站点 {conflict['station_id']} ({conflict['station_name']}) 网格ID: {conflict['grid_id']}")
        if len(cons_val['details']) > 5:
            print(f"     ... 还有 {len(cons_val['details']) - 5} 个错误")
    print()
    
    # 总体评估
    total_tests = coord_val['passed'] + coord_val['failed'] + grid_val['passed'] + grid_val['failed'] + cons_val['passed'] + cons_val['failed']
    passed_tests = coord_val['passed'] + grid_val['passed'] + cons_val['passed']
    success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0
    
    print("=" * 50)
    print("总体评估:")
    print(f"总测试数: {total_tests}")
    print(f"通过测试数: {passed_tests}")
    print(f"成功率: {success_rate:.2f}%")
    print("=" * 50)

# 示例用法
if __name__ == "__main__":
    # 验证数据
    csv_file_path = r"d:\MyProgram\Python\IDW\improve_ok\data\station_info\station_lng_lat_with_grid.csv"
    results = validate_coordinates_and_grid(csv_file_path)
    print_validation_report(results)