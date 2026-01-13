# -*- coding: utf-8 -*-
"""
Poincaré Ball Manifold - 双曲空间的核心数学操作
从 HyperbolicLight 项目提取并模块化
"""

import torch
import torch.nn as nn


def artanh(x):
    """反双曲正切函数"""
    return Artanh.apply(x)


def tanh(x, clamp=15):
    """带裁剪的双曲正切函数"""
    return x.clamp(-clamp, clamp).tanh()


class Artanh(torch.autograd.Function):
    """自定义反双曲正切函数，支持自动微分"""
    
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(-1 + 1e-15, 1 - 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (torch.log_(1 + z).sub_(torch.log_(1 - z))).mul_(0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (1 - input ** 2)


class Manifold:
    """流形基类 - 定义双曲空间的抽象接口"""

    def __init__(self):
        self.eps = 10e-8

    def sqdist(self, p1, p2, c):
        """两点之间的平方距离"""
        raise NotImplementedError

    def proj(self, p, c):
        """将点 p 投影到流形上"""
        raise NotImplementedError

    def expmap0(self, u, c):
        """从原点的指数映射"""
        raise NotImplementedError

    def logmap0(self, p, c):
        """到原点的对数映射"""
        raise NotImplementedError

    def mobius_add(self, x, y, c, dim=-1):
        """Möbius 加法"""
        raise NotImplementedError

    def mobius_matvec(self, m, x, c):
        """Möbius 矩阵-向量乘法"""
        raise NotImplementedError


class PoincareBall(Manifold):
    """
    Poincaré 球流形
    
    使用约定: x0^2 + x1^2 + ... + xd^2 < 1/c
    其中 1/sqrt(c) 是 Poincaré 球的半径
    """

    def __init__(self):
        super().__init__()
        self.name = 'PoincareBall'
        self.min_norm = 1e-15
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    def sqdist(self, p1, p2, c):
        """计算双曲空间中两点的平方距离"""
        sqrt_c = c ** 0.5
        dist_c = artanh(
            sqrt_c * self.mobius_add(-p1, p2, c, dim=-1).norm(dim=-1, p=2, keepdim=False)
        )
        dist = dist_c * 2 / sqrt_c
        return dist ** 2

    def _lambda_x(self, x, c):
        """计算共形因子 λ_x"""
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def proj(self, x, c):
        """将点投影到 Poincaré 球内部"""
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def proj_tan0(self, u, c):
        """将向量投影到原点的切空间"""
        return u

    def expmap0(self, u, c):
        """从原点的指数映射：切空间 -> 双曲空间"""
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        gamma_1 = tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
        return gamma_1

    def logmap0(self, p, c):
        """到原点的对数映射：双曲空间 -> 切空间"""
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        scale = 1. / sqrt_c * artanh(sqrt_c * p_norm) / p_norm
        return scale * p

    def expmap(self, u, p, c):
        """从点 p 的指数映射"""
        sqrt_c = c ** 0.5
        u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        second_term = (
            tanh(sqrt_c / 2 * self._lambda_x(p, c) * u_norm)
            * u
            / (sqrt_c * u_norm)
        )
        gamma_1 = self.mobius_add(p, second_term, c)
        return gamma_1

    def logmap(self, p1, p2, c):
        """从点 p1 到点 p2 的对数映射"""
        sub = self.mobius_add(-p1, p2, c)
        sub_norm = sub.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        lam = self._lambda_x(p1, c)
        sqrt_c = c ** 0.5
        return 2 / sqrt_c / lam * artanh(sqrt_c * sub_norm) * sub / sub_norm

    def mobius_add(self, x, y, c, dim=-1):
        """Möbius 加法：双曲空间中的向量加法"""
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / denom.clamp_min(self.min_norm)

    def mobius_matvec(self, m, x, c):
        """Möbius 矩阵-向量乘法：双曲空间中的线性变换"""
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res_c = tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype, device=res_c.device)
        res = torch.where(cond, res_0, res_c)
        return res

    def init_weights(self, w, c, irange=1e-5):
        """初始化权重"""
        w.data.uniform_(-irange, irange)
        return w
