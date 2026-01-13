#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FourRooms 专用训练脚本
针对复杂环境调整超参数
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym
from agents import DQNAgent, HyperbolicDQNAgent
from envs import make_minigrid_env

# 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def train_fourrooms(agent_type, episodes=2000, max_steps=200):
    """
    训练 FourRooms 环境
    
    针对 FourRooms 的调整：
    - 更多训练回合 (2000 vs 500)
    - 更大的网络 (256, 128)
    - 更慢的 epsilon 衰减
    - 更大的 replay buffer
    """
    
    env_name = "MiniGrid-FourRooms-v0"
    env = make_minigrid_env(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作数: {action_dim}")
    print(f"智能体: {agent_type}")
    print("-" * 50)
    
    # 针对复杂环境的超参数
    config = {
        'hidden_dims': [256, 128],      # 更大的网络
        'lr': 5e-4,                      # 较小的学习率
        'epsilon_decay': 0.999,          # 更慢的衰减
        'epsilon_min': 0.05,             # 保持更多探索
        'buffer_size': 50000,            # 更大的 buffer
        'batch_size': 128,               # 更大的 batch
        'target_update_freq': 20,        # 更频繁更新目标网络
    }
    
    if agent_type == 'hyperbolic':
        agent = HyperbolicDQNAgent(state_dim, action_dim, **config)
    else:
        agent = DQNAgent(state_dim, action_dim, **config)
    
    episode_rewards = []
    best_reward = -float('inf')
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        
        if total_reward > best_reward:
            best_reward = total_reward
        
        if (episode + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Avg: {avg:.3f} | Best: {best_reward:.3f} | "
                  f"ε: {agent.epsilon:.3f}")
    
    env.close()
    return episode_rewards


def run_fourrooms_experiment(n_runs=3, episodes=2000):
    """运行 FourRooms 对比实验"""
    
    results = {'dqn': [], 'hyperbolic': []}
    
    for agent_type in ['dqn', 'hyperbolic']:
        print(f"\n{'='*60}")
        print(f"  {agent_type.upper()} - FourRooms")
        print(f"{'='*60}")
        
        for run in range(n_runs):
            print(f"\n--- 运行 {run + 1}/{n_runs} ---")
            rewards = train_fourrooms(agent_type, episodes=episodes)
            results[agent_type].append(rewards)
    
    # 保存结果
    os.makedirs('results/fourrooms', exist_ok=True)
    
    # 绘制对比图
    plt.figure(figsize=(10, 6))
    
    colors = {'dqn': '#3498db', 'hyperbolic': '#e74c3c'}
    labels = {'dqn': 'Standard DQN', 'hyperbolic': 'Hyperbolic DQN (Ours)'}
    
    for agent_type, runs in results.items():
        runs_array = np.array(runs)
        mean = np.mean(runs_array, axis=0)
        std = np.std(runs_array, axis=0)
        
        # 平滑
        window = 50
        mean_smooth = np.convolve(mean, np.ones(window)/window, mode='valid')
        std_smooth = np.convolve(std, np.ones(window)/window, mode='valid')
        x = np.arange(len(mean_smooth))
        
        plt.plot(x, mean_smooth, label=labels[agent_type], color=colors[agent_type], linewidth=2)
        plt.fill_between(x, mean_smooth - std_smooth, mean_smooth + std_smooth,
                        alpha=0.2, color=colors[agent_type])
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('FourRooms 环境对比')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/fourrooms/comparison.png', dpi=150)
    print(f"\n对比图已保存: results/fourrooms/comparison.png")
    plt.close()
    
    # 统计
    with open('results/fourrooms/statistics.txt', 'w', encoding='utf-8') as f:
        f.write("FourRooms 实验结果\n")
        f.write("=" * 40 + "\n\n")
        for agent_type, runs in results.items():
            final = [np.mean(r[-100:]) for r in runs]
            f.write(f"{agent_type.upper()}: {np.mean(final):.3f} ± {np.std(final):.3f}\n")
    
    print("统计结果已保存: results/fourrooms/statistics.txt")
    
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--runs', type=int, default=3)
    args = parser.parse_args()
    
    print("=" * 60)
    print("FourRooms 专项实验 - 调整超参数版本")
    print("=" * 60)
    
    run_fourrooms_experiment(n_runs=args.runs, episodes=args.episodes)
