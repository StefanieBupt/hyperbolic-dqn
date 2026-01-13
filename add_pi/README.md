# Pi-Light Baseline (AAAI 2024)

本文件夹包含 Pi-Light (Programmatic Interpretable RL) 的简化实现。

## 论文信息

- **论文**: π-Light: Programmatic Interpretable Reinforcement Learning for Resource-Limited Traffic Signal Control
- **会议**: AAAI 2024 (CCF-A)
- **作者**: Gu et al. (中国科学技术大学)

## 文件结构

```
add_pi/
├── models/
│   ├── __init__.py
│   └── pilight_agent.py    # Pi-Light Agent (简化版)
├── utils/
│   └── __init__.py
├── results/
├── run_pilight.py          # 运行脚本
└── README.md
```

## 实现说明

**原版 Pi-Light** 使用:
- Domain Specific Language (DSL) 定义程序空间
- Monte Carlo Tree Search (MCTS) 搜索最优程序
- 复杂度较高

**本简化版** 保留核心思想:
- 使用较浅的网络结构（可解释性更强）
- 清晰的特征变换流程
- 压力编码 → 相位感知 → 邻居影响 → 相位评分

## 使用方法

```bash
cd HyperbolicLight

# 运行 Pi-Light (济南数据集，5轮测试)
python add_pi/run_pilight.py -jinan -rounds 5

# 正式运行 80 轮
python add_pi/run_pilight.py -jinan -rounds 80
python add_pi/run_pilight.py -hangzhou -rounds 80
```

## 网络架构

```
Input Features
    ↓
Pressure Encoder (可解释：压力特征编码)
    ↓
Phase Awareness (可解释：相位感知)
    ↓
Neighbor Influence (可解释：邻居影响)
    ↓
Local-Neighbor Fusion (可解释：本地+邻居融合)
    ↓
Phase Scores (输出每个相位的得分)
```
