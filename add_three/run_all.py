# -*- coding: utf-8 -*-
"""
批量运行所有 add_three baseline 方法

包含:
- CrossLight (KDD 2024)
- LLMLight (2023)
- PromptGAT/Prompt2Transfer (AAAI 2024)
"""
import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_baseline(script_name, dataset_flag, rounds=80):
    """运行单个 baseline
    
    Args:
        script_name: 脚本文件名
        dataset_flag: 数据集标志 (如 'jinan', 'hangzhou' 等，不带横杠)
        rounds: 训练轮数
    """
    script_path = os.path.join(BASE_DIR, "add_three", script_name)
    # 修复：使用正确的命令行参数格式
    cmd = [
        sys.executable, "-u",  # -u 实时输出
        script_path,
        f"-{dataset_flag}",    # 添加横杠前缀
        "-rounds", str(rounds)
    ]
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print('='*60)
    
    try:
        result = subprocess.run(cmd, cwd=BASE_DIR, timeout=None)
        if result.returncode != 0:
            print(f"[WARNING] {script_name} on {dataset_flag} returned code {result.returncode}")
    except Exception as e:
        print(f"[ERROR] Failed to run {script_name} on {dataset_flag}: {e}")


def main():
    # 数据集列表（不带横杠）
    datasets = [
        "jinan",
        "hangzhou",
        "newyork_28_7",
        "custom"
    ]
    
    # Baseline 脚本列表
    baselines = [
        "run_crosslight.py",
        "run_llmlight.py",
        "run_promptgat.py"
    ]
    
    # 训练轮数
    rounds = 80
    
    print("="*60)
    print("add_three Baseline 批量运行脚本")
    print("="*60)
    print(f"Baselines: {baselines}")
    print(f"Datasets: {datasets}")
    print(f"Rounds: {rounds}")
    print("="*60)
    
    for baseline in baselines:
        for dataset in datasets:
            run_baseline(baseline, dataset, rounds)
    
    print("\n" + "="*60)
    print("All experiments completed!")
    print("="*60)


if __name__ == "__main__":
    main()
