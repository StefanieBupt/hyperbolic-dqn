# 曲率消融实验 (Curvature Ablation Study)

## 实验目的

测试不同曲率参数 c 对 HyperbolicLight 性能的影响，验证默认曲率 c=1.0 是合理的选择。

## 测试的曲率值

```python
curvatures = [0.5, 1.0, 2.0, 4.0]
```

## 运行方式

```bash
# 在服务器上运行
cd /path/to/HyperbolicLight/add_curvature

# 运行所有曲率实验
nohup python -u run_curvature_ablation.py > curvature_ablation.log 2>&1 &

# 或者单独运行某个曲率
python -u run_curvature_ablation.py --curvature 0.5 --dataset jinan
```

## 预期结果

- 曲率在 0.5-2.0 范围内性能稳定
- 曲率过大 (c > 4.0) 或过小 (c < 0.5) 会导致性能下降
- 证明 c=1.0 是合理的默认选择

## 结果位置

结果保存在 `results/` 目录下
