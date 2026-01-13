#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量实验运行脚本 - 在图导航环境上对比双曲 DQN 和标准 DQN
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import train


# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# 推荐的实验环境（按难度排序）
EXPERIMENT_ENVS = [
    "MiniGrid-Empty-5x5-v0",      # 简单：5x5 空房间导航
    "MiniGrid-Empty-8x8-v0",      # 中等：8x8 空房间导航  
    "MiniGrid-FourRooms-v0",      # 复杂：四房间导航（需要规划）
]


def run_experiments(envs=None, episodes=500, n_runs=3):
    """
    运行对比实验
    
    Args:
        envs: 环境列表（默认使用 MiniGrid 环境）
        episodes: 每次训练的回合数
        n_runs: 每个配置运行次数（取平均）
    """
    
    if envs is None:
        envs = EXPERIMENT_ENVS
    
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    all_results = {}
    
    for env_name in envs:
        print(f"\n{'='*60}")
        print(f"环境: {env_name}")
        print(f"{'='*60}")
        
        all_results[env_name] = {'dqn': [], 'hyperbolic': []}
        
        for agent_type in ['dqn', 'hyperbolic']:
            print(f"\n--- {agent_type.upper()} ---")
            
            for run in range(n_runs):
                print(f"  运行 {run + 1}/{n_runs}...")
                try:
                    rewards, _ = train(
                        env_name=env_name,
                        agent_type=agent_type,
                        episodes=episodes,
                        hidden_dims=[128, 64],  # 更大的网络
                        save_dir=os.path.join(results_dir, f'run_{run}')
                    )
                    all_results[env_name][agent_type].append(rewards)
                except Exception as e:
                    print(f"  错误: {e}")
    
    # 绘制对比图
    plot_comparison(all_results, save_path=os.path.join(results_dir, 'minigrid_comparison.png'))
    
    # 保存统计结果
    save_statistics(all_results, save_path=os.path.join(results_dir, 'minigrid_statistics.txt'))
    
    return all_results


def plot_comparison(all_results, save_path=None):
    """绘制对比图"""
    
    n_envs = len(all_results)
    fig, axes = plt.subplots(1, n_envs, figsize=(5 * n_envs, 4))
    
    if n_envs == 1:
        axes = [axes]
    
    colors = {'dqn': '#3498db', 'hyperbolic': '#e74c3c'}
    labels = {'dqn': 'Standard DQN', 'hyperbolic': 'Hyperbolic DQN (Ours)'}
    
    for ax, (env_name, env_results) in zip(axes, all_results.items()):
        for agent_type, runs in env_results.items():
            if not runs:
                continue
            
            # 计算平均和标准差
            min_len = min(len(r) for r in runs)
            runs_array = np.array([r[:min_len] for r in runs])
            mean_rewards = np.mean(runs_array, axis=0)
            std_rewards = np.std(runs_array, axis=0)
            
            # 平滑处理
            window = 20
            if len(mean_rewards) > window:
                mean_smooth = np.convolve(mean_rewards, np.ones(window)/window, mode='valid')
                std_smooth = np.convolve(std_rewards, np.ones(window)/window, mode='valid')
            else:
                mean_smooth = mean_rewards
                std_smooth = std_rewards
            x = np.arange(len(mean_smooth))
            
            ax.plot(x, mean_smooth, label=labels[agent_type], color=colors[agent_type], linewidth=2)
            ax.fill_between(x, mean_smooth - std_smooth, mean_smooth + std_smooth, 
                           alpha=0.2, color=colors[agent_type])
        
        # 简化环境名称
        short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title(f'{short_name}')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n对比图已保存: {save_path}")
    
    plt.close()


def save_statistics(all_results, save_path):
    """保存统计结果"""
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("双曲 DQN vs 标准 DQN 图导航实验结果\n")
        f.write("=" * 60 + "\n\n")
        
        for env_name, env_results in all_results.items():
            short_name = env_name.replace('MiniGrid-', '').replace('-v0', '')
            f.write(f"环境: {short_name}\n")
            f.write("-" * 40 + "\n")
            
            results_summary = {}
            for agent_type, runs in env_results.items():
                if not runs:
                    continue
                
                # 最后 50 回合的平均奖励
                final_rewards = [np.mean(run[-50:]) if len(run) >= 50 else np.mean(run) for run in runs]
                mean_final = np.mean(final_rewards)
                std_final = np.std(final_rewards)
                results_summary[agent_type] = mean_final
                
                f.write(f"  {agent_type.upper():12s}: {mean_final:.2f} ± {std_final:.2f}\n")
            
            # 计算改进率
            if 'dqn' in results_summary and 'hyperbolic' in results_summary:
                dqn_val = results_summary['dqn']
                hyp_val = results_summary['hyperbolic']
                if abs(dqn_val) > 0.01:
                    improvement = (hyp_val - dqn_val) / abs(dqn_val) * 100
                    f.write(f"  改进率: {improvement:+.2f}%\n")
            
            f.write("\n")
    
    print(f"统计结果已保存: {save_path}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='批量运行图导航对比实验')
    parser.add_argument('--envs', type=str, nargs='+', default=None,
                        help='环境列表（默认使用 MiniGrid 环境）')
    parser.add_argument('--episodes', type=int, default=500, 
                        help='每次训练的回合数')
    parser.add_argument('--runs', type=int, default=3, 
                        help='每个配置运行次数')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("双曲空间强化学习 - 图导航泛化实验")
    print("=" * 60)
    print("\n实验目的：验证双曲方法在通用图导航任务上的有效性\n")
    
    run_experiments(
        envs=args.envs,
        episodes=args.episodes,
        n_runs=args.runs
    )
