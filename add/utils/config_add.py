# -*- coding: utf-8 -*-
"""
新增 Baseline 的配置文件
包含 AttendLight 和 PRGLight 的模型注册
"""
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入原有配置
from utils.config import DIC_PATH, dic_traffic_env_conf, DIC_BASE_AGENT_CONF

# 导入新的 Agent
from add.models.attendlight_agent import AttendLightAgent
from add.models.prglight_agent import PRGLightAgent

# 导入原有的 Agent (用于对比)
from models.hyperbolic_agent import HyperbolicAgent
from models.colight_agent import CoLightAgent

# 扩展的 Agent 字典
DIC_AGENTS_ADD = {
    # 新增方法
    "AttendLight": AttendLightAgent,
    "PRGLight": PRGLightAgent,
    
    # 原有方法 (保持兼容)
    "AdvancedColight": CoLightAgent,
    "HyperbolicLight": HyperbolicAgent,
}
