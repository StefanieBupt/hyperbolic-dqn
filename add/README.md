# Add Baseline - AttendLight & PRGLight

本文件夹包含新增的 baseline 方法实现，**不修改原有代码**。

## 文件结构

```
add/
├── models/
│   ├── __init__.py
│   ├── attendlight_agent.py    # AttendLight (NeurIPS 2020)
│   └── prglight_agent.py       # PRGLight (2023-2024)
├── utils/
│   ├── __init__.py
│   └── config_add.py           # 新模型配置
├── results/                    # 实验结果目录
├── run_attendlight.py          # AttendLight 运行脚本
├── run_prglight.py             # PRGLight 运行脚本
├── run_all.py                  # 批量运行脚本
└── README.md                   # 本文件
```

## 方法说明

### AttendLight (NeurIPS 2020)
- **论文**: Universal Attention-Based Reinforcement Learning Model for Traffic Signal Control
- **核心**: Transformer 风格的自注意力机制
- **特点**: 可适应不同交叉口结构

### PRGLight (2023-2024)
- **核心**: 图注意力网络 (GAT) + 策略复用机制
- **特点**: 门控融合本地策略和全局策略

## 使用方法

### 1. 运行 AttendLight
```bash
cd HyperbolicLight
python add/run_attendlight.py -jinan -rounds 80
```

### 2. 运行 PRGLight
```bash
cd HyperbolicLight
python add/run_prglight.py -jinan -rounds 80
```

### 3. 批量运行所有数据集
```bash
cd HyperbolicLight
python add/run_all.py
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-jinan` | 使用济南数据集 | - |
| `-hangzhou` | 使用杭州数据集 | - |
| `-custom` | 使用 City256 数据集 | - |
| `-newyork_28_7` | 使用纽约数据集 | - |
| `-rounds` | 训练轮数 | 80 |
| `-mod` | 模型名称 | AttendLight/PRGLight |

## 注意事项

1. **需要 Linux 环境**: CityFlow 模拟器只支持 Linux
2. **GPU 加速**: 建议使用 GPU 加速训练
3. **结果位置**: 结果保存在 `HyperbolicLight/records/` 目录
