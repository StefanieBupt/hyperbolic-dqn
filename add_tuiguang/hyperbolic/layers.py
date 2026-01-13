# -*- coding: utf-8 -*-
"""
双曲神经网络层
从 HyperbolicLight 项目提取并模块化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import math

from .manifolds import PoincareBall


class HypLinear(nn.Module):
    """
    双曲线性层
    在双曲空间中执行线性变换（使用 Möbius 矩阵-向量乘法）
    """

    def __init__(self, manifold, in_features, out_features, c, dropout=0, use_bias=True):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.use_bias = use_bias
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))
        init.constant_(self.bias, 0)

    def forward(self, x):
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        mv = self.manifold.mobius_matvec(drop_weight, x, self.c)
        res = self.manifold.proj(mv, self.c)
        
        if self.use_bias:
            bias = self.manifold.proj_tan0(self.bias.view(1, -1), self.c)
            hyp_bias = self.manifold.expmap0(bias, self.c)
            hyp_bias = self.manifold.proj(hyp_bias, self.c)
            res = self.manifold.mobius_add(res, hyp_bias, c=self.c)
            res = self.manifold.proj(res, self.c)
        return res

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, c={self.c}'


class HypAct(nn.Module):
    """
    双曲激活层
    logmap -> 激活函数 -> expmap
    """

    def __init__(self, manifold, c_in, c_out, act='relu'):
        super().__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
        self.act = getattr(F, act)

    def forward(self, x):
        # 对数映射到切空间
        xt = self.act(self.manifold.logmap0(x, c=self.c_in))
        # 投影到切空间
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        # 指数映射回双曲空间
        return self.manifold.proj(self.manifold.expmap0(xt, c=self.c_out), c=self.c_out)

    def extra_repr(self):
        return f'c_in={self.c_in}, c_out={self.c_out}'


class HNNLayer(nn.Module):
    """
    双曲神经网络层 = HypLinear + HypAct
    """

    def __init__(self, manifold, in_features, out_features, c, dropout=0, act='relu', use_bias=True):
        super().__init__()
        self.linear = HypLinear(manifold, in_features, out_features, c, dropout, use_bias)
        self.hyp_act = HypAct(manifold, c, c, act)

    def forward(self, x):
        h = self.linear(x)
        h = self.hyp_act(h)
        return h


class HyperbolicMLP(nn.Module):
    """
    双曲 MLP 网络
    用于 Q 值估计的双曲神经网络
    """

    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=None, dropout=0):
        super().__init__()
        self.manifold = PoincareBall()
        # 可学习的曲率参数
        self.c = nn.Parameter(torch.Tensor([1.0]))
        
        # 构建双曲 MLP 层
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(HNNLayer(self.manifold, dims[i], dims[i+1], self.c, dropout, 'relu', True))
        self.hnn_layers = nn.ModuleList(layers)
        
        # 输出层（欧氏空间）
        self.output_dim = output_dim
        if output_dim is not None:
            self.fc_out = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x):
        # 输入：欧氏空间 -> 双曲空间
        x = x.to(torch.float32)
        x = self.manifold.proj(
            self.manifold.expmap0(
                self.manifold.proj_tan0(x, self.c), 
                c=self.c
            ), 
            c=self.c
        )
        
        # 双曲 MLP 层
        for layer in self.hnn_layers:
            x = layer(x)
        
        # 输出：双曲空间 -> 欧氏空间
        x = self.manifold.proj_tan0(self.manifold.logmap0(x, c=self.c), self.c)
        
        if self.output_dim is not None:
            x = self.fc_out(x)
        
        return x


class EuclideanMLP(nn.Module):
    """
    标准欧氏 MLP 网络（用于对比）
    """

    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=None, dropout=0):
        super().__init__()
        
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        self.mlp = nn.Sequential(*layers)
        
        self.output_dim = output_dim
        if output_dim is not None:
            self.fc_out = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.mlp(x)
        if self.output_dim is not None:
            x = self.fc_out(x)
        return x
