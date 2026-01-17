#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对比H-DQN与其他方法的实际交通控制性能
"""

import os
import pandas as pd
import numpy as np
import json

# 定义all_results目录
RESULTS_DIR = r"c:\Users\liyang\Desktop\研究生资料\研一\信号灯控制\SmartCity-main\SmartCity-main\HyperbolicLight\all_results"

# 定义方法映射
METHODS = {
    "hyperbolicLight": "HyperbolicLight (H-DQN)",
    "Advance_colight": "Advanced CoLight",
    "HGAT": "HGAT",
    "colight+hnn": "CoLight+HNN",
    "colight_embed": "CoLight Embed",
    "hyperbolicLight_with_all_hy": "H-DQN (All Hyperbolic)"
}

# 数据集映射
DATASETS = {
    "HZ": "Hangzhou",
    "JN": "Jinan",
    "NY": "New York",
    "newy": "New York",
    "nyew": "New York",
    "custom": "City256"
}


def extract_final_performance(method_dir, method_name):
    """提取方法的最终性能(最后10轮的平均)"""
    results = {}
    
    # 读取CSV文件
    csv_files = [f for f in os.listdir(method_dir) if f.endswith('.csv')]
    
    for csv_file in csv_files:
        # 识别数据集
        dataset = None
        for key in DATASETS.keys():
            if csv_file.lower().startswith(key.lower()):
                dataset = DATASETS[key]
                break
        
        if not dataset:
            continue
        
        # 读取数据
        csv_path = os.path.join(method_dir, csv_file)
        try:
            df = pd.read_csv(csv_path)
            
            # 提取最后10轮的平均duration(平均行程时间,越低越好)
            if 'duration' in df.columns and len(df) >= 10:
                final_duration = df['duration'].tail(10).mean()
                
                # 存储结果
                if dataset not in results:
                    results[dataset] = []
                results[dataset].append({
                    'method': method_name,
                    'avg_duration': final_duration,
                    'file': csv_file,
                    'total_rounds': len(df)
                })
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")
    
    return results


def main():
    print("=" * 80)
    print("H-DQN与Baseline方法性能对比分析")
    print("=" * 80)
    print()
    
    all_results = {}
    
    # 遍历所有方法
    for method_folder, method_name in METHODS.items():
        method_path = os.path.join(RESULTS_DIR, method_folder)
        if os.path.exists(method_path):
            print(f"正在处理: {method_name}...")
            results = extract_final_performance(method_path, method_name)
            
            # 合并结果
            for dataset, data_list in results.items():
                if dataset not in all_results:
                    all_results[dataset] = []
                all_results[dataset].extend(data_list)
    
    print()
    print("=" * 80)
    print()
    
    # 生成对比报告
    report = []
    report.append("# H-DQN性能对比结果\n")
    report.append("## 各数据集平均行程时间对比 (越低越好)\n")
    
    # 按数据集分组
    for dataset in sorted(all_results.keys()):
        data_list = all_results[dataset]
        
        # 计算每个方法的平均值
        method_perf = {}
        for item in data_list:
            method = item['method']
            if method not in method_perf:
                method_perf[method] = []
            method_perf[method].append(item['avg_duration'])
        
        # 计算平均和标准差
        method_stats = {}
        for method, durations in method_perf.items():
            method_stats[method] = {
                'mean': np.mean(durations),
                'std': np.std(durations) if len(durations) > 1 else 0,
                'count': len(durations)
            }
        
        # 排序(从优到差)
        sorted_methods = sorted(method_stats.items(), key=lambda x: x[1]['mean'])
        
        report.append(f"\n### {dataset} 数据集\n")
        report.append("| 排名 | 方法 | 平均行程时间 | 标准差 | 样本数 | 相对最优提升 |")
        report.append("|------|------|-------------|--------|--------|-------------|")
        
        best_duration = sorted_methods[0][1]['mean']
        
        for rank, (method, stats) in enumerate(sorted_methods, 1):
            improvement = ((stats['mean'] - best_duration) / best_duration * 100) if best_duration > 0 else 0
            emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
            
            report.append(f"| {emoji} {rank} | {method} | {stats['mean']:.2f}s | {stats['std']:.2f} | {stats['count']} | {improvement:+.1f}% |")
        
        print(f"\n{dataset} 数据集:")
        for rank, (method, stats) in enumerate(sorted_methods, 1):
            print(f"  {rank}. {method}: {stats['mean']:.2f}s")
    
    # 添加总结
    report.append("\n## 关键发现\n")
    
    # 统计H-DQN在各数据集的排名
    h_dqn_rankings = []
    for dataset in sorted(all_results.keys()):
        data_list = all_results[dataset]
        method_perf = {}
        for item in data_list:
            method = item['method']
            if method not in method_perf:
                method_perf[method] = []
            method_perf[method].append(item['avg_duration'])
        
        method_stats = {m: np.mean(d) for m, d in method_perf.items()}
        sorted_methods = sorted(method_stats.items(), key=lambda x: x[1])
        
        for rank, (method, _) in enumerate(sorted_methods, 1):
            if "H-DQN" in method and "All Hyperbolic" not in method:
                h_dqn_rankings.append((dataset, rank, len(sorted_methods)))
    
    if h_dqn_rankings:
        report.append(f"\n### HyperbolicLight (H-DQN) 性能表现:\n")
        for dataset, rank, total in h_dqn_rankings:
            status = "第一名 ✓" if rank == 1 else f"第{rank}名/{total}"
            report.append(f"- **{dataset}**: {status}")
    
    report.append("\n---\n")
    report.append("**指标说明**: 平均行程时间(Average Travel Time)越低表示交通效率越高\n")
    
    # 保存报告
    output_path = r"c:\Users\liyang\.gemini\antigravity\brain\cf9a2bbc-dd70-42ea-9eaa-e2167e570b90\h_dqn_performance_comparison.md"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\n\n对比报告已保存至: {output_path}")
    
    # 保存JSON数据
    json_path = output_path.replace('.md', '.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"详细数据已保存至: {json_path}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
