# add_three Baseline - CrossLight, LLMLight, Prompt2Transfer

本文件夹包含三个最新的 Traffic Signal Control baseline 方法实现，**不修改原有代码**。

## 文件结构

```
add_three/
├── models/
│   ├── __init__.py
│   ├── crosslight_agent.py    # CrossLight (KDD 2024)
│   ├── llmlight_agent.py      # LLMLight (2023)
│   └── promptgat_agent.py     # PromptGAT/Prompt2Transfer (AAAI 2024)
├── utils/
│   └── __init__.py
├── results/                   # 实验结果目录
├── run_crosslight.py          # CrossLight 运行脚本
├── run_llmlight.py            # LLMLight 运行脚本
├── run_promptgat.py           # PromptGAT 运行脚本
├── run_all.py                 # 批量运行脚本
└── README.md                  # 本文件
```

## 方法说明

### CrossLight (KDD 2024)
- **论文**: CrossLight: Offline-to-Online Reinforcement Learning for Cross-City Traffic Signal Control
- **作者**: Qian Sun et al. (KDD 2024)
- **核心技术**:
  - Shared Encoder: 跨城市共享的通用特征编码器
  - City-Specific Adapter: 轻量级城市适配层（类似 LoRA）
  - Meta-Policy Network: 支持快速适配的元策略网络
- **特点**: 解决跨城市迁移问题，从源城市学习可迁移的策略

### LLMLight (arXiv 2023)
- **论文**: LLMLight: Large Language Models as Traffic Signal Control Agents
- **作者**: Siqi Lai et al. (香港科技大学广州)
- **核心技术**:
  - Traffic State Encoder: 将交通状态编码为语义表示
  - Chain-of-Thought Reasoning: 模拟 LLM 的链式推理
  - Knowledge Integration: 嵌入交通控制领域知识
- **特点**: 利用 LLM 推理能力实现可解释的交通控制决策
- **注意**: 本实现为简化版，使用神经网络模拟 LLM 推理过程

### Prompt2Transfer / PromptGAT (AAAI 2024)
- **论文**: Prompt to Transfer: Sim-to-Real Transfer for Traffic Signal Control with Prompt Learning
- **作者**: Longchao Da et al. (AAAI 2024)
- **核心技术**:
  - Dynamic Prompt: 编码环境动态因素（天气、路况等）
  - Graph Attention Network: GAT 处理交叉口间空间关系
  - Grounded Action Transform: 基于 prompt 的动作校正
- **特点**: 解决仿真到真实的迁移问题 (Sim-to-Real)

## 使用方法

### 1. 运行单个 Baseline

```bash
cd HyperbolicLight

# CrossLight (济南数据集，80轮)
python add_three/run_crosslight.py -jinan -rounds 80

# LLMLight (杭州数据集，80轮)
python add_three/run_llmlight.py -hangzhou -rounds 80

# PromptGAT (纽约数据集，80轮)
python add_three/run_promptgat.py -newyork_28_7 -rounds 80
```

### 2. 批量运行所有数据集

```bash
cd HyperbolicLight
python add_three/run_all.py
```

### 3. 快速测试（5轮）

```bash
python add_three/run_crosslight.py -jinan -rounds 5
python add_three/run_llmlight.py -jinan -rounds 5
python add_three/run_promptgat.py -jinan -rounds 5
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-jinan` | 使用济南数据集 (3x4) | - |
| `-hangzhou` | 使用杭州数据集 (4x4) | - |
| `-custom` | 使用 City256 数据集 (16x16) | - |
| `-newyork_28_7` | 使用纽约数据集 (28x7) | - |
| `-rounds` | 训练轮数 | 80 |
| `-mod` | 模型名称 | CrossLight/LLMLight/PromptGAT |
| `-eightphase` | 使用8相位配置 | False |
| `-multi_process` | 多进程运行 | False |

## 网络架构对比

### CrossLight
```
Input Features
    ↓
Shared Encoder (跨城市共享)
    ↓
City-Specific Adapter (LoRA风格)
    ↓
Meta-Policy + Gated Fusion
    ↓
Q-Values Output
```

### LLMLight
```
Input Features
    ↓
Traffic State Encoder
    ↓
Knowledge Embedding
    ↓
Chain-of-Thought Reasoning (多步)
    ↓
Neighbor Context Fusion
    ↓
Action Selection
```

### PromptGAT
```
Input Features
    ↓
Feature Encoder + Dynamic Prompt
    ↓
Prompt-Conditioned Features
    ↓
Graph Attention Network
    ↓
Grounded Action Transform
    ↓
Q-Values Output
```

## 注意事项

1. **需要 Linux 环境**: CityFlow 模拟器只支持 Linux
2. **GPU 加速**: 建议使用 GPU 加速训练
3. **结果位置**: 结果保存在 `HyperbolicLight/records/` 目录
4. **LLMLight 说明**: 本实现为简化版，使用神经网络模拟 LLM 推理，无需 API 调用

## 参考文献

1. Sun, Q., et al. (2024). CrossLight: Offline-to-Online Reinforcement Learning for Cross-City Traffic Signal Control. KDD 2024.

2. Lai, S., et al. (2023). LLMLight: Large Language Models as Traffic Signal Control Agents. arXiv:2312.16044.

3. Da, L., et al. (2024). Prompt to Transfer: Sim-to-Real Transfer for Traffic Signal Control with Prompt Learning. AAAI 2024.
