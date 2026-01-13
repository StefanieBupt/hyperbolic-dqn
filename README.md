# HyperbolicDQN-TSC

A General Hyperbolic Reinforcement Learning Paradigm and Method for Large-Scale Traffic Signal Control.

## Overview

This repository contains the implementation of **Hyperbolic DQN** for Traffic Signal Control (TSC). Our method leverages hyperbolic space to better capture the hierarchical structure of traffic networks, achieving state-of-the-art performance especially on large-scale networks.

## Key Features

- **GH-RL Paradigm**: General Hyperbolic Reinforcement Learning paradigm with H-MDP
- **Hyperbolic DQN**: Deep Q-Network operating in hyperbolic space using HMLP
- **70% fewer parameters** than attention-based methods
- **49% improvement** on large-scale networks (256 intersections)

## Installation

```bash
pip install -r requirements.txt
```

## Datasets

- **Jinan**: 12 intersections (3×4)
- **Hangzhou**: 16 intersections (4×4)
- **New York**: 196 intersections (28×7)
- **City256**: 256 intersections (16×16)

## Usage

### Run Hyperbolic DQN

```bash
# Jinan dataset
python run_hyperboliclight.py -jinan -mod HyperbolicLight -memo test

# Hangzhou dataset
python run_hyperboliclight.py -hangzhou -mod HyperbolicLight -memo test

# New York dataset
python run_hyperboliclight.py -newyork_28_7 -mod HyperbolicLight -memo test

# City256 dataset
python run_hyperboliclight.py -custom -mod HyperbolicLight -memo test
```

## Results

| Dataset | Hyperbolic DQN | Improvement |
|---------|----------------|-------------|
| Jinan | 245.03s | 0.6% |
| Hangzhou | 270.34s | 0.4% |
| New York | 882.77s | 4.5% |
| City256 | 926.25s | **49.1%** |

## Citation

```
@article{hyperbolicdqn2026,
  title={Hyperbolic DQN4TSC: A General Hyperbolic Reinforcement Learning Paradigm and Method for Large-Scale Traffic Signal Control},
  year={2026}
}
```

## License

MIT License
