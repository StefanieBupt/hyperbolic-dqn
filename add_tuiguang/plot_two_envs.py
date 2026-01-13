#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重新生成只包含 Empty-5x5 和 Empty-8x8 的对比图
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

results_dir = 'results'

# 加载结果
envs = ['MiniGrid-Empty-5x5-v0', 'MiniGrid-Empty-8x8-v0']
agent_types = ['dqn', 'hyperbolic']

all_results = {}
for env_name in envs:
    all_results[env_name] = {'dqn': [], 'hyperbolic': []}
    safe_name = env_name.replace('-', '_').replace('/', '_')
    
    for run in range(3):
        for agent_type in agent_types:
            path = os.path.join(results_dir, f'run_{run}', f'{agent_type}_{safe_name}_results.npy')
            if os.path.exists(path):
                data = np.load(path, allow_pickle=True).item()
                all_results[env_name][agent_type].append(data['episode_rewards'])

# 绘制对比图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = {'dqn': '#3498db', 'hyperbolic': '#e74c3c'}
labels = {'dqn': 'Standard DQN', 'hyperbolic': 'Hyperbolic DQN (Ours)'}

for ax, env_name in zip(axes, envs):
    env_results = all_results[env_name]
    
    for agent_type, runs in env_results.items():
        if not runs:
            continue
        
        min_len = min(len(r) for r in runs)
        runs_array = np.array([r[:min_len] for r in runs])
        mean = np.mean(runs_array, axis=0)
        std = np.std(runs_array, axis=0)
        
        # 平滑
        window = 20
        if len(mean) > window:
            mean_smooth = np.convolve(mean, np.ones(window)/window, mode='valid')
            std_smooth = np.convolve(std, np.ones(window)/window, mode='valid')
        else:
            mean_smooth = mean
            std_smooth = std
        x = np.arange(len(mean_smooth))
        
        ax.plot(x, mean_smooth, label=labels[agent_type], color=colors[agent_type], linewidth=2)
        ax.fill_between(x, mean_smooth - std_smooth, mean_smooth + std_smooth,
                       alpha=0.2, color=colors[agent_type])
    
    short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title(f'{short_name}', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'minigrid_two_envs_comparison.png'), dpi=200, bbox_inches='tight')
print(f"对比图已保存: {os.path.join(results_dir, 'minigrid_two_envs_comparison.png')}")
plt.close()

# 统计
print("\n" + "=" * 50)
print("双曲 DQN vs 标准 DQN - 图导航实验结果")
print("=" * 50)

for env_name in envs:
    short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
    print(f"\n环境: {short_name}")
    print("-" * 30)
    
    results_summary = {}
    for agent_type, runs in all_results[env_name].items():
        if runs:
            final = [np.mean(r[-50:]) for r in runs]
            mean_val = np.mean(final)
            std_val = np.std(final)
            results_summary[agent_type] = mean_val
            print(f"  {agent_type.upper():12s}: {mean_val:.3f} ± {std_val:.3f}")
    
    if 'dqn' in results_summary and 'hyperbolic' in results_summary:
        dqn_val = results_summary['dqn']
        hyp_val = results_summary['hyperbolic']
        if abs(dqn_val) > 0.01:
            improvement = (hyp_val - dqn_val) / abs(dqn_val) * 100
            print(f"  改进率: {improvement:+.1f}%")
