#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练脚本 - 支持 Gymnasium 标准环境和 MiniGrid 图导航环境
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import gymnasium as gym
except ImportError:
    print("请安装 gymnasium: pip install gymnasium")
    sys.exit(1)

from agents import DQNAgent, HyperbolicDQNAgent

# 尝试导入 MiniGrid
try:
    from envs import make_minigrid_env, MINIGRID_AVAILABLE
except:
    MINIGRID_AVAILABLE = False


def create_env(env_name):
    """
    创建环境（自动检测是否为 MiniGrid 环境）
    """
    if 'MiniGrid' in env_name:
        if not MINIGRID_AVAILABLE:
            raise ImportError("请安装 minigrid: pip install minigrid")
        return make_minigrid_env(env_name)
    else:
        return gym.make(env_name)


def train(env_name, agent_type, episodes, max_steps=500, eval_interval=50, 
          hidden_dims=[64, 32], lr=1e-3, save_dir='results'):
    """训练智能体"""
    
    # 创建环境
    env = create_env(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作数量: {action_dim}")
    print(f"智能体类型: {agent_type}")
    print("-" * 50)
    
    # 创建智能体
    if agent_type == 'hyperbolic':
        agent = HyperbolicDQNAgent(
            state_dim, action_dim, 
            hidden_dims=hidden_dims, 
            lr=lr
        )
        agent_name = "Hyperbolic DQN"
    else:
        agent = DQNAgent(
            state_dim, action_dim, 
            hidden_dims=hidden_dims, 
            lr=lr
        )
        agent_name = "Standard DQN"
    
    # 训练记录
    episode_rewards = []
    eval_rewards = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        
        # 评估
        if (episode + 1) % eval_interval == 0:
            avg_reward = np.mean(episode_rewards[-eval_interval:])
            eval_rewards.append(avg_reward)
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    env.close()
    
    # 保存结果
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存模型
    safe_name = env_name.replace('-', '_').replace('/', '_')
    model_path = os.path.join(save_dir, f"{agent_type}_{safe_name}.pt")
    agent.save(model_path)
    print(f"模型已保存: {model_path}")
    
    # 保存训练曲线
    results = {
        'episode_rewards': episode_rewards,
        'eval_rewards': eval_rewards,
        'agent_type': agent_type,
        'env_name': env_name
    }
    np.save(os.path.join(save_dir, f"{agent_type}_{safe_name}_results.npy"), results)
    
    return episode_rewards, eval_rewards


def main():
    parser = argparse.ArgumentParser(description='训练 DQN 智能体')
    parser.add_argument('--env', type=str, default='MiniGrid-Empty-8x8-v0', 
                        help='环境名称 (支持 Gymnasium 和 MiniGrid)')
    parser.add_argument('--agent', type=str, default='hyperbolic', 
                        choices=['dqn', 'hyperbolic'],
                        help='智能体类型: dqn 或 hyperbolic')
    parser.add_argument('--episodes', type=int, default=500, 
                        help='训练回合数')
    parser.add_argument('--lr', type=float, default=1e-3, 
                        help='学习率')
    parser.add_argument('--hidden', type=int, nargs='+', default=[128, 64],
                        help='隐藏层维度')
    parser.add_argument('--save-dir', type=str, default='results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("双曲空间强化学习推广实验")
    print("=" * 50)
    
    train(
        env_name=args.env,
        agent_type=args.agent,
        episodes=args.episodes,
        hidden_dims=args.hidden,
        lr=args.lr,
        save_dir=args.save_dir
    )


if __name__ == '__main__':
    main()
