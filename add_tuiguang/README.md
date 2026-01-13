# 双曲空间强化学习推广实验

本项目将 HyperbolicLight 中的双曲空间强化学习方法推广到通用 RL 场景。

## 环境要求

```bash
pip install gymnasium torch numpy matplotlib
pip install gymnasium[box2d]  # LunarLander 需要
```

## 运行实验

```bash
# 训练双曲 DQN
python train.py --env CartPole-v1 --agent hyperbolic --episodes 500

# 训练标准 DQN（对比基线）
python train.py --env CartPole-v1 --agent dqn --episodes 500

# 批量运行对比实验
python run_experiments.py
```

## 项目结构

```
add_tuiguang/
├── hyperbolic/          # 双曲空间核心模块
│   ├── manifolds.py     # PoincareBall 流形
│   └── layers.py        # HypLinear, HypAct
├── agents/              # 智能体
│   ├── dqn_agent.py     # 标准 DQN
│   └── hyperbolic_dqn_agent.py  # 双曲 DQN
├── train.py             # 训练脚本
└── run_experiments.py   # 批量实验
```

## 核心创新

- 使用 Poincaré 球模型作为状态表示空间
- 双曲神经网络层（HypLinear）用于 Q 值估计
- 可学习的曲率参数 c
