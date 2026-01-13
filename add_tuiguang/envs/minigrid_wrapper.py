#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MiniGrid 环境封装
将 MiniGrid 的观察空间转换为适合 DQN 的扁平向量
"""

import numpy as np

try:
    import gymnasium as gym
    import minigrid
    from minigrid.wrappers import ImgObsWrapper, FlatObsWrapper
    MINIGRID_AVAILABLE = True
except ImportError:
    MINIGRID_AVAILABLE = False


class FlattenObsWrapper(gym.ObservationWrapper):
    """
    将 MiniGrid 的字典观察转换为扁平向量
    """
    
    def __init__(self, env):
        super().__init__(env)
        # 计算扁平化后的观察空间大小
        sample_obs = env.observation_space.sample()
        if isinstance(sample_obs, dict):
            # 典型的 MiniGrid 观察包含 'image', 'direction', 'mission'
            self.obs_shape = np.prod(sample_obs['image'].shape)
            if 'direction' in sample_obs:
                self.obs_shape += 1
        else:
            self.obs_shape = np.prod(sample_obs.shape)
        
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(int(self.obs_shape),), 
            dtype=np.float32
        )
    
    def observation(self, obs):
        if isinstance(obs, dict):
            flat = obs['image'].flatten().astype(np.float32)
            if 'direction' in obs:
                flat = np.concatenate([flat, [obs['direction']]])
            return flat
        return obs.flatten().astype(np.float32)


def make_minigrid_env(env_name):
    """
    创建 MiniGrid 环境并应用必要的封装
    
    常用环境:
    - MiniGrid-Empty-5x5-v0: 空房间导航（简单）
    - MiniGrid-Empty-8x8-v0: 空房间导航（中等）
    - MiniGrid-FourRooms-v0: 四房间导航（困难）
    - MiniGrid-DoorKey-5x5-v0: 开门取钥匙（需要规划）
    """
    if not MINIGRID_AVAILABLE:
        raise ImportError("请安装 minigrid: pip install minigrid")
    
    env = gym.make(env_name)
    env = FlattenObsWrapper(env)
    return env


# 推荐的 MiniGrid 环境列表（按难度排序）
MINIGRID_ENVS = [
    "MiniGrid-Empty-5x5-v0",      # 简单：5x5 空房间
    "MiniGrid-Empty-8x8-v0",      # 中等：8x8 空房间
    "MiniGrid-Empty-16x16-v0",    # 困难：16x16 空房间
    "MiniGrid-FourRooms-v0",      # 复杂：四房间导航
    "MiniGrid-DoorKey-5x5-v0",    # 需要规划：开门取钥匙
]


if __name__ == "__main__":
    # 测试环境
    if MINIGRID_AVAILABLE:
        for env_name in MINIGRID_ENVS[:2]:
            try:
                env = make_minigrid_env(env_name)
                obs, _ = env.reset()
                print(f"{env_name}: 状态维度={obs.shape}, 动作数={env.action_space.n}")
                env.close()
            except Exception as e:
                print(f"{env_name}: 错误 - {e}")
    else:
        print("MiniGrid 未安装，请运行: pip install minigrid")
