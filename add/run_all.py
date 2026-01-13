# -*- coding: utf-8 -*-
"""
批量运行所有新 baseline 实验
"""
import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADD_DIR = os.path.dirname(os.path.abspath(__file__))

# 实验配置
EXPERIMENTS = [
    # (脚本, 模型名, 数据集参数)
    ("run_attendlight.py", "AttendLight", "-jinan"),
    ("run_attendlight.py", "AttendLight", "-hangzhou"),
    ("run_attendlight.py", "AttendLight", "-custom"),
    ("run_attendlight.py", "AttendLight", "-newyork_28_7"),
    ("run_prglight.py", "PRGLight", "-jinan"),
    ("run_prglight.py", "PRGLight", "-hangzhou"),
    ("run_prglight.py", "PRGLight", "-custom"),
    ("run_prglight.py", "PRGLight", "-newyork_28_7"),
]


def run_experiment(script, model, dataset_arg):
    """运行单个实验"""
    script_path = os.path.join(ADD_DIR, script)
    cmd = [sys.executable, script_path, dataset_arg, "-rounds", "80"]
    
    print("=" * 60)
    print(f"[RUN] Model: {model}, Dataset: {dataset_arg}")
    print(f"[CMD] {' '.join(cmd)}")
    print("=" * 60)
    
    try:
        result = subprocess.run(cmd, cwd=BASE_DIR, check=True)
        print(f"[OK] {model} on {dataset_arg} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {model} on {dataset_arg} failed: {e}")
        return False


def main():
    print("=" * 60)
    print("[Batch Runner] Starting all baseline experiments")
    print("=" * 60)
    
    results = []
    for script, model, dataset_arg in EXPERIMENTS:
        success = run_experiment(script, model, dataset_arg)
        results.append((model, dataset_arg, success))
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("[Summary] Experiment Results")
    print("=" * 60)
    for model, dataset, success in results:
        status = "✓ OK" if success else "✗ FAILED"
        print(f"  {model:15} | {dataset:15} | {status}")


if __name__ == "__main__":
    main()
