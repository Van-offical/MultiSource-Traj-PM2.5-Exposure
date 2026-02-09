#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
轨迹数据可视化主入口
整合所有可视化方案
"""

import os
import sys
import importlib.util
from config import DATA_CONFIG

def run_visualization_script(script_path):
    """
    运行可视化脚本
    
    参数:
        script_path: 脚本路径
    """
    try:
        spec = importlib.util.spec_from_file_location("visualization_module", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"成功运行可视化脚本: {script_path}")
    except Exception as e:
        print(f"运行可视化脚本失败 {script_path}: {e}")

def main():
    """
    主函数：运行所有可视化方案
    """
    print("开始执行轨迹数据可视化...")
    
    # 定义可视化脚本路径
    visual_scripts = [
        "heatmap_visualization.py",
        "trajectory_animation.py", 
        "clustering_analysis.py",
        "statistical_charts.py"
    ]
    
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    for script in visual_scripts:
        script_path = os.path.join(base_path, script)
        if os.path.exists(script_path):
            print(f"\n正在运行: {script}")
            run_visualization_script(script_path)
        else:
            print(f"脚本不存在: {script_path}")
    
    print("\n所有可视化方案已执行完毕！")
    print(f"结果文件保存在: {DATA_CONFIG['OUTPUT_DIR']} 目录下")

if __name__ == "__main__":
    main()