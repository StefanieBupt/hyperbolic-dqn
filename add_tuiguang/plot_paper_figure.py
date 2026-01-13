#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成论文格式的高清 MiniGrid 对比图
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# 论文格式设置
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['font.size'] = 12
mpl.rcParams['axes.linewidth'] = 1.2
mpl.rcParams['xtick.major.width'] = 1.2
mpl.rcParams['ytick.major.width'] = 1.2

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

# 创建论文格式图
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

# 颜色方案 - 论文友好
colors = {'dqn': '#4169E1', 'hyperbolic': '#DC143C'}  # Royal Blue, Crimson
labels = {'dqn': 'Standard DQN', 'hyperbolic': 'Hyperbolic DQN (Ours)'}

for ax, env_name in zip(axes, envs):
    env_results = all_results[env_name]
    
    for agent_type in ['dqn', 'hyperbolic']:
        runs = env_results[agent_type]
        if not runs:
            continue
        
        min_len = min(len(r) for r in runs)
        runs_array = np.array([r[:min_len] for r in runs])
        mean = np.mean(runs_array, axis=0)
        std = np.std(runs_array, axis=0)
        
        # 平滑
        window = 25
        if len(mean) > window:
            mean_smooth = np.convolve(mean, np.ones(window)/window, mode='valid')
            std_smooth = np.convolve(std, np.ones(window)/window, mode='valid')
        else:
            mean_smooth = mean
            std_smooth = std
        x = np.arange(len(mean_smooth))
        
        ax.plot(x, mean_smooth, label=labels[agent_type], color=colors[agent_type], 
                linewidth=2, alpha=0.9)
        ax.fill_between(x, mean_smooth - std_smooth, mean_smooth + std_smooth,
                       alpha=0.15, color=colors[agent_type])
    
    # 简化环境名称
    short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title(f'({chr(97 + list(envs).index(env_name))}) {short_name}', fontsize=12)
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim(0, len(mean_smooth))
    ax.set_ylim(-0.1, 1.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()

# 保存高清图
output_path = os.path.join(results_dir, 'minigrid_paper_figure.pdf')
plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf')
print(f"PDF 已保存: {output_path}")

output_path_png = os.path.join(results_dir, 'minigrid_paper_figure.png')
plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
print(f"PNG 已保存: {output_path_png}")

plt.close()

# 打印统计信息
print("\n" + "=" * 50)
print("论文用统计数据:")
print("=" * 50)
for env_name in envs:
    short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
    for agent_type in ['dqn', 'hyperbolic']:
        runs = all_results[env_name][agent_type]
        if runs:
            final = [np.mean(r[-50:]) for r in runs]
            print(f"{short_name} - {agent_type.upper()}: {np.mean(final):.3f} ± {np.std(final):.3f}")
