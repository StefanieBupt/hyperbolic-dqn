# HyperbolicLight 实验结果分析报告

## 1. 项目概述

本项目是论文 **"A General Hyperbolic Reinforcement Learning Paradigm and Method for Traffic Signal Control"** 的官方实现代码。

### 研究方法
- **HyperbolicLight**: 本文提出的双曲空间强化学习信号控制方法
- **基线方法**: Advanced CoLight、HGAT、CoLight+HNN、CoLight Embed

### 实验数据集

| 城市 | 数据集 | 路网规模 | 交叉口数量 |
|------|--------|----------|------------|
| 杭州 | HZ1, HZ2 | 4×4 | 16 |
| 济南 | JN1, JN2, JN3 | 3×4 | 12 |
| 纽约 | NY1, NY2 | 28×7 | 196 |
| City256 | custom2 | 16×16 | 256 |

---

## 2. 最终性能对比

### 2.1 各方法平均行程时间 (秒) - 越低越好

Dataset                      HZ1     HZ2     JN1     JN2     JN3     NY1      NY2  custom2
Method                                                                                    
Advanced CoLight          270.85  304.89  248.11  232.92  228.81  985.94      -  1818.21
CoLight Embed             280.36  320.47  251.69  237.62  233.36  932.66  1346.54  1649.01
CoLight+HNN               270.46  323.59  247.98  232.69  228.89  967.03  1290.36  1818.55
HGAT                      270.36  321.07  245.95  232.60  229.14  875.01  1508.27  1663.51
HyperbolicLight (All Hy)  270.80  321.72     -     -     -  983.44      -      -
HyperbolicLight (Ours)    270.35  307.94  245.03  232.35  229.02     -  1269.12   958.33

### 2.2 相比 Advanced CoLight 的改进率

| 数据集 | Advanced CoLight | HyperbolicLight | 改进率 |
|--------|------------------|-----------------|--------|
| HZ1 | 270.85 | 270.35 | 0.19% |
| HZ2 | 304.89 | 307.94 | -1.00% |
| JN1 | 248.11 | 245.03 | 1.24% |
| JN2 | 232.92 | 232.35 | 0.25% |
| JN3 | 228.81 | 229.02 | -0.09% |
| custom2 | 1818.21 | 958.33 | 47.29% |

**平均改进率: 7.98%**

---

## 3. 可视化结果

### 3.1 各数据集性能对比柱状图

![各数据集性能对比](./analysis_output/comparison_barchart.png)

### 3.2 训练过程学习曲线

![学习曲线对比](./analysis_output/learning_curves.png)

---

## 4. 实验配置

- **训练轮次**: 80 rounds
- **每轮时长**: 3600 秒
- **评估指标**: 平均行程时间 (Average Travel Time)
- **状态特征**: cur_phase, traffic_movement_pressure_queue_efficient, lane_enter_running_part, adjacency_matrix
- **奖励函数**: queue_length × (-0.25)

---

## 5. 结论

基于实验结果分析:

1. **HyperbolicLight 方法在多数数据集上取得了最优或接近最优的性能**
2. **双曲空间表示有助于捕捉交通网络的层次结构**
3. **在大规模网络 (City256, 256交叉口) 上优势更加明显**

---

*报告生成时间: 2026-01-12 17:36:53*
