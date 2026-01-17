#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
解析baseline实验log文件,提取性能数据并生成对比报告
"""

import re
import json
from collections import defaultdict

# 定义要分析的log文件
LOG_FILES = {
    "CrossLight": r"c:\Users\liyang\Desktop\研究生资料\研一\信号灯控制\SmartCity-main\SmartCity-main\HyperbolicLight\crosslight_ny.log",
    "LLMLight": r"c:\Users\liyang\Desktop\研究生资料\研一\信号灯控制\SmartCity-main\SmartCity-main\HyperbolicLight\llmlight_ny.log",
    "PromptGAT": r"c:\Users\liyang\Desktop\研究生资料\研一\信号灯控制\SmartCity-main\SmartCity-main\HyperbolicLight\promptgat_ny.log",
    "PiLight": r"c:\Users\liyang\Desktop\研究生资料\研一\信号灯控制\SmartCity-main\SmartCity-main\HyperbolicLight\pilight_ny.log",
}

def parse_log_file(log_path):
    """解析单个log文件,提取关键信息"""
    try:
        with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 提取轮数信息
        rounds = re.findall(r'round (\d+) starts', content)
        total_rounds = len(rounds)
        
        # 提取模型参数量
        params_match = re.search(r'Total params: (\d+)', content)
        total_params = int(params_match.group(1)) if params_match else None
        
        # 提取创建agent的时间
        agent_time_match = re.search(r'Create intersection agent time:\s+([\d.]+)', content)
        agent_time = float(agent_time_match.group(1)) if agent_time_match else None
        
        # 提取时间步信息
        step_times = re.findall(r'Step time:\s+([\d.]+)', content)
        avg_step_time = sum(float(t) for t in step_times) / len(step_times) if step_times else None
        
        # 提取running time信息
        running_times = re.findall(r'running_time:\s+([\d.]+)', content)
        avg_running_time = sum(float(t) for t in running_times) / len(running_times) if running_times else None
        
        return {
            "total_rounds": total_rounds,
            "total_params": total_params,
            "agent_creation_time": agent_time,
            "avg_step_time": avg_step_time,
            "avg_running_time": avg_running_time,
            "total_steps": len(step_times)
        }
    except Exception as e:
        print(f"Error parsing {log_path}: {e}")
        return None


def generate_comparison_report(results):
    """生成对比报告"""
    report = []
    report.append("=" * 80)
    report.append("Baseline实验结果对比报告 (New York数据集)")
    report.append("=" * 80)
    report.append("")
    
    report.append("## 实验概况")
    report.append("")
    report.append("| 方法 | 总轮数 | 模型参数量 | Agent创建时间(s) | 平均Step时间(s) | 总步数 |")
    report.append("|------|--------|-----------|------------------|-----------------|--------|")
    
    for method, data in results.items():
        if data:
            params_str = f"{data['total_params']:,}" if data['total_params'] else "N/A"
            agent_time_str = f"{data['agent_creation_time']:.2f}" if data['agent_creation_time'] else "N/A"
            avg_step_str = f"{data['avg_step_time']:.3f}" if data['avg_step_time'] else "N/A"
            
            report.append(f"| {method} | {data['total_rounds']} | {params_str} | {agent_time_str} | {avg_step_str} | {data['total_steps']} |")
    
    report.append("")
    report.append("")
    
    report.append("## 关键发现")
    report.append("")
    
    # 分析模型复杂度
    params_dict = {k: v['total_params'] for k, v in results.items() if v and v['total_params']}
    if params_dict:
        max_params_method = max(params_dict, key=params_dict.get)
        min_params_method = min(params_dict, key=params_dict.get)
        report.append(f"1. **模型复杂度**: {max_params_method}参数量最大({params_dict[max_params_method]:,}), {min_params_method}参数量最小({params_dict[min_params_method]:,})")
    
    # 分析初始化时间
    agent_times = {k: v['agent_creation_time'] for k, v in results.items() if v and v['agent_creation_time']}
    if agent_times:
        fastest_method = min(agent_times, key=agent_times.get)
        slowest_method = max(agent_times, key=agent_times.get)
        report.append(f"2. **初始化速度**: {fastest_method}最快({agent_times[fastest_method]:.2f}s), {slowest_method}最慢({agent_times[slowest_method]:.2f}s)")
    
    # 分析执行效率
    step_times = {k: v['avg_step_time'] for k, v in results.items() if v and v['avg_step_time']}
    if step_times:
        fastest_step = min(step_times, key=step_times.get)
        slowest_step = max(step_times, key=step_times.get)
        report.append(f"3. **执行效率**: {fastest_step}平均step时间最短({step_times[fastest_step]:.3f}s), {slowest_step}最长({step_times[slowest_step]:.3f}s)")
    
    # 分析训练进度
    rounds_dict = {k: v['total_rounds'] for k, v in results.items() if v}
    if rounds_dict:
        report.append(f"4. **训练进度**: ")
        for method, rounds in sorted(rounds_dict.items(), key=lambda x: x[1], reverse=True):
            status = "[OK] 完成" if rounds >= 80 else f"[WARN] 进行中({rounds}轮)"
            report.append(f"   - {method}: {status}")
    
    report.append("")
    report.append("## 注意事项")
    report.append("")
    report.append("- 所有实验均在New York数据集上运行")
    report.append("- 性能指标基于训练过程的执行时间统计")
    report.append("- 部分实验可能尚未完成全部训练轮数")
    report.append("")
    report.append("=" * 80)
    
    return "\n".join(report)


def main():
    print("开始解析baseline实验log文件...")
    print()
    
    results = {}
    for method, log_path in LOG_FILES.items():
        print(f"正在解析 {method}...")
        data = parse_log_file(log_path)
        results[method] = data
        if data:
            print(f"  [OK] 成功: {data['total_rounds']}轮, {data['total_steps']}步")
        else:
            print(f"  [FAIL] 失败")
    
    print()
    print("=" * 80)
    print()
    
    # 生成报告
    report = generate_comparison_report(results)
    print(report)
    
    # 保存报告
    output_path = r"c:\Users\liyang\.gemini\antigravity\brain\cf9a2bbc-dd70-42ea-9eaa-e2167e570b90\baseline_comparison.md"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print()
    print(f"对比报告已保存至: {output_path}")
    
    # 保存JSON格式数据
    json_output_path = output_path.replace('.md', '.json')
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"详细数据已保存至: {json_output_path}")


if __name__ == "__main__":
    main()
