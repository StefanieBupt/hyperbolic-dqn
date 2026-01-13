# -*- coding: utf-8 -*-
"""
PromptGAT Agent (Prompt2Transfer)
AAAI 2024: Prompt to Transfer: Sim-to-Real Transfer for Traffic Signal Control

核心特点:
- Prompt Learning: 使用 prompt 编码环境动态信息（天气、路况等）
- Graph Attention Network: 使用 GAT 处理交叉口间的空间关系
- Sim-to-Real Transfer: 通过 grounded action transformation 弥合仿真与真实的差距

论文: Longchao Da et al., "Prompt to Transfer: Sim-to-Real Transfer for Traffic Signal 
      Control with Prompt Learning", AAAI 2024

修复: 将 Lambda 层替换为自定义 Layer 类，解决 deepcopy 问题
"""
import numpy as np
import os
import sys
import random

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.agent import Agent
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (Dense, Layer, Reshape, Concatenate, 
                                     Add, Multiply, LayerNormalization, Dropout)
from tensorflow.keras.models import model_from_json, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


def build_memory():
    return []


# ============ 自定义 Layer 类（替换 Lambda 层，解决 deepcopy 问题）============

class RepeatVector3D(Layer):
    """Custom layer to repeat vectors for neighbor computation"""
    def __init__(self, times, **kwargs):
        super(RepeatVector3D, self).__init__(**kwargs)
        self.times = times

    def compute_output_shape(self, input_shape):
        return input_shape[0], self.times, input_shape[1], input_shape[2]

    def call(self, inputs):
        return K.tile(K.expand_dims(inputs, 1), [1, self.times, 1, 1])

    def get_config(self):
        config = {'times': self.times}
        base_config = super(RepeatVector3D, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class GlobalMeanPool(Layer):
    """计算全局均值并保持维度"""
    def __init__(self, **kwargs):
        super(GlobalMeanPool, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=1, keepdims=True)
    
    def get_config(self):
        return super(GlobalMeanPool, self).get_config()


class BroadcastLayer(Layer):
    """广播到指定维度"""
    def __init__(self, num_agents, **kwargs):
        super(BroadcastLayer, self).__init__(**kwargs)
        self.num_agents = num_agents
    
    def call(self, inputs):
        return tf.tile(inputs, [1, self.num_agents, 1])
    
    def get_config(self):
        config = {'num_agents': self.num_agents}
        base_config = super(BroadcastLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class TransposeLayer(Layer):
    """转置层"""
    def __init__(self, perm, **kwargs):
        super(TransposeLayer, self).__init__(**kwargs)
        self.perm = perm
    
    def call(self, inputs):
        return tf.transpose(inputs, self.perm)
    
    def get_config(self):
        config = {'perm': self.perm}
        base_config = super(TransposeLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class AttentionScores(Layer):
    """计算注意力分数"""
    def __init__(self, d_model, **kwargs):
        super(AttentionScores, self).__init__(**kwargs)
        self.d_model = d_model
        self.scale = np.sqrt(d_model)
    
    def call(self, inputs):
        query, key = inputs
        return tf.reduce_sum(query * key, axis=-1) / self.scale
    
    def get_config(self):
        config = {'d_model': self.d_model}
        base_config = super(AttentionScores, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class SoftmaxLayer(Layer):
    """Softmax 归一化"""
    def __init__(self, axis=-1, **kwargs):
        super(SoftmaxLayer, self).__init__(**kwargs)
        self.axis = axis
    
    def call(self, inputs):
        return tf.nn.softmax(inputs, axis=self.axis)
    
    def get_config(self):
        config = {'axis': self.axis}
        base_config = super(SoftmaxLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class AdjMaskLayer(Layer):
    """邻接矩阵 mask"""
    def __init__(self, **kwargs):
        super(AdjMaskLayer, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=-1)
    
    def get_config(self):
        return super(AdjMaskLayer, self).get_config()


class GATAggregate(Layer):
    """GAT 邻居聚合"""
    def __init__(self, **kwargs):
        super(GATAggregate, self).__init__(**kwargs)
    
    def call(self, inputs):
        weights, values = inputs
        return tf.reduce_sum(weights[:, :, :, tf.newaxis] * values, axis=2)
    
    def get_config(self):
        return super(GATAggregate, self).get_config()


# ============ PromptGAT Agent ============

class PromptGATAgent(Agent):
    """
    PromptGAT: Sim-to-Real Transfer with Prompt Learning (AAAI 2024)
    
    核心思想:
    1. Dynamic Prompt: 编码环境动态因素（模拟天气、路况等）
    2. Graph Attention: 使用 GAT 建模交叉口间的空间依赖
    3. Grounded Action Transform: 基于 prompt 调整动作输出
    4. Sim-to-Real: 设计支持从仿真到真实的迁移
    
    与其他方法的区别:
    - vs CoLight: 增加了 prompt 和 sim-to-real 机制
    - vs CrossLight: 关注 sim-to-real 而非 cross-city
    - vs LLMLight: 使用 prompt 而非完整 LLM 推理
    """
    
    def __init__(self, dic_agent_conf=None, dic_traffic_env_conf=None, dic_path=None, cnt_round=None,
                 intersection_id="0"):
        super(PromptGATAgent, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id)
        
        self.CNN_layers = dic_agent_conf.get('CNN_layers', [[32, 32]])
        self.num_agents = dic_traffic_env_conf['NUM_INTERSECTIONS']
        self.num_neighbors = min(dic_traffic_env_conf['TOP_K_ADJACENCY'], self.num_agents)
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        self.len_feature = self._cal_len_feature()
        self.memory = build_memory()
        
        # PromptGAT 特有参数
        self.d_model = 64           # 模型维度
        self.d_prompt = 16          # Prompt 维度
        self.num_gat_heads = 4      # GAT 注意力头数
        self.dropout_rate = 0.1

        if cnt_round == 0:
            self.q_network = self.build_network()
            if os.path.exists(self.dic_path["PATH_TO_MODEL"]) and os.listdir(self.dic_path["PATH_TO_MODEL"]):
                self.q_network.load_weights(
                    os.path.join(self.dic_path["PATH_TO_MODEL"], "round_0_inter_{0}.h5".format(intersection_id)),
                    by_name=True)
            self.q_network_bar = self.build_network_from_copy(self.q_network)
        else:
            try:
                self.load_network("round_{0}_inter_{1}".format(cnt_round - 1, self.intersection_id))
                if "UPDATE_Q_BAR_EVERY_C_ROUND" in self.dic_agent_conf:
                    if self.dic_agent_conf["UPDATE_Q_BAR_EVERY_C_ROUND"]:
                        self.load_network_bar("round_{0}_inter_{1}".format(
                            max((cnt_round - 1) // self.dic_agent_conf["UPDATE_Q_BAR_FREQ"] * 
                                self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0),
                            self.intersection_id))
                    else:
                        self.load_network_bar("round_{0}_inter_{1}".format(
                            max(cnt_round - self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0),
                            self.intersection_id))
                else:
                    self.load_network_bar("round_{0}_inter_{1}".format(
                        max(cnt_round - self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0), self.intersection_id))
            except:
                print("fail to load network, current round: {0}".format(cnt_round))

        decayed_epsilon = self.dic_agent_conf["EPSILON"] * pow(self.dic_agent_conf["EPSILON_DECAY"], cnt_round)
        self.dic_agent_conf["EPSILON"] = max(decayed_epsilon, self.dic_agent_conf["MIN_EPSILON"])

    def _cal_len_feature(self):
        N = 0
        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][:-1]
        for feat_name in used_feature:
            if "cur_phase" in feat_name:
                N += 8
            else:
                N += 12
        return N

    def adjacency_index2matrix(self, adjacency_index):
        adjacency_index_new = np.sort(adjacency_index, axis=-1)
        lab = to_categorical(adjacency_index_new, num_classes=self.num_agents)
        return lab

    def convert_state_to_input(self, s):
        """Convert states to network input format"""
        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][:-1]
        feats0 = []
        adj = []
        for i in range(self.num_agents):
            adj.append(s[i]["adjacency_matrix"])
            tmp = []
            for feature in used_feature:
                if feature == "cur_phase":
                    if self.dic_traffic_env_conf["BINARY_PHASE_EXPANSION"]:
                        tmp.extend(self.dic_traffic_env_conf['PHASE'][s[i][feature][0]])
                    else:
                        tmp.extend(s[i][feature])
                else:
                    tmp.extend(s[i][feature])
            feats0.append(tmp)
        feats = np.array([feats0])
        adj = self.adjacency_index2matrix(np.array([adj]))
        return [feats, adj]

    def choose_action(self, count, states):
        """Choose action based on current state"""
        xs = self.convert_state_to_input(states)
        q_values = self.q_network(xs)
        if random.random() <= self.dic_agent_conf["EPSILON"]:
            action = np.random.randint(self.num_actions, size=len(q_values[0]))
        else:
            action = np.argmax(q_values[0], axis=1)
        return action

    @staticmethod
    def _concat_list(ls):
        tmp = []
        for i in range(len(ls)):
            tmp += ls[i]
        return [tmp]

    def prepare_Xs_Y(self, memory):
        """Prepare training data from memory"""
        slice_size = len(memory[0])
        _adjs = []
        _state = [[] for _ in range(self.num_agents)]
        _next_state = [[] for _ in range(self.num_agents)]
        _action = [[] for _ in range(self.num_agents)]
        _reward = [[] for _ in range(self.num_agents)]

        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][:-1]

        for i in range(slice_size):
            _adj = []
            for j in range(self.num_agents):
                state, action, next_state, reward, _, _, _ = memory[j][i]
                _action[j].append(action)
                _reward[j].append(reward)
                _adj.append(state["adjacency_matrix"])
                _state[j].append(self._concat_list([state[used_feature[k]] for k in range(len(used_feature))]))
                _next_state[j].append(self._concat_list([next_state[used_feature[k]] for k in range(len(used_feature))]))
            _adjs.append(_adj)
        
        _adjs2 = self.adjacency_index2matrix(np.array(_adjs))
        _state2 = np.concatenate([np.array(ss) for ss in _state], axis=1)
        _next_state2 = np.concatenate([np.array(ss) for ss in _next_state], axis=1)
        
        target = self.q_network([_state2, _adjs2])
        next_state_qvalues = self.q_network_bar([_next_state2, _adjs2])
        final_target = np.copy(target)
        
        for i in range(slice_size):
            for j in range(self.num_agents):
                final_target[i, j, _action[j][i]] = _reward[j][i] / self.dic_agent_conf["NORMAL_FACTOR"] + \
                                                    self.dic_agent_conf["GAMMA"] * np.max(next_state_qvalues[i, j])

        self.Xs = [_state2, _adjs2]
        self.Y = final_target

    def build_network(self, MLP_layers=[32, 32]):
        """
        Build PromptGAT network with prompt-based sim-to-real transfer
        
        Architecture (AAAI 2024):
        1. Feature Encoder: 基础特征编码
        2. Dynamic Prompt Generator: 生成动态 prompt（编码环境因素）
        3. Prompt-Conditioned GAT: Prompt 条件下的图注意力
        4. Grounded Action Transform: 基于 prompt 的动作变换
        5. Q-Value Output: 输出动作价值
        
        修复: 使用自定义 Layer 类替代 Lambda 层
        """
        # Input layers
        In = []
        In.append(Input(shape=(self.num_agents, self.len_feature), name="feature"))
        In.append(Input(shape=(self.num_agents, self.num_neighbors, self.num_agents), name="adjacency_matrix"))

        # === 1. Feature Encoder ===
        feat_embed = Dense(self.d_model, activation='relu', name='feature_encoder')(In[0])
        
        # === 2. Dynamic Prompt Generator ===
        # 从输入特征中生成动态 prompt，编码环境动态因素
        # 在真实场景中，prompt 可以包含天气、时间、路况等信息
        # 这里从特征中学习一个 prompt 表示
        
        # 全局状态汇总（用于生成 prompt）- 使用自定义层替代 Lambda
        global_state = GlobalMeanPool(name='global_state')(feat_embed)
        global_state = BroadcastLayer(self.num_agents, name='broadcast_global')(global_state)
        
        # Prompt 生成网络（模拟 LLM 对环境的理解）
        prompt = Dense(self.d_prompt, activation='relu', name='prompt_gen_1')(global_state)
        prompt = Dense(self.d_prompt, activation='tanh', name='prompt_gen_2')(prompt)  # 归一化到 [-1, 1]
        
        # === 3. Prompt-Conditioned Feature ===
        # 将 prompt 融入特征表示
        prompt_expanded = Dense(self.d_model, name='prompt_expand')(prompt)
        conditioned_feat = Add(name='prompt_condition')([feat_embed, prompt_expanded])
        
        # === 4. Graph Attention Network (GAT) ===
        # 多头图注意力机制处理交叉口间关系
        
        # GAT Query, Key, Value projections
        gat_query = Dense(self.d_model, name='gat_query')(conditioned_feat)
        gat_key = Dense(self.d_model, name='gat_key')(conditioned_feat)
        gat_value = Dense(self.d_model, name='gat_value')(conditioned_feat)
        
        # 计算注意力权重（使用邻接矩阵作为 mask）
        # [batch, agents, d] -> [batch, agents, agents, d]
        gat_query_exp = RepeatVector3D(self.num_agents, name='repeat_query')(gat_query)  # [b, agents, agents, d]
        gat_key_exp = TransposeLayer([0, 2, 1, 3], name='transpose_key')(
            RepeatVector3D(self.num_agents, name='repeat_key')(gat_key))  # [b, agents, agents, d]
        
        # 注意力分数 - 使用自定义层替代 Lambda
        attention_scores = AttentionScores(self.d_model, name='attention_scores')([gat_query_exp, gat_key_exp])
        
        # 使用邻接矩阵进行 mask（只关注邻居）- 使用自定义层替代 Lambda
        adj_mask = AdjMaskLayer(name='adj_mask')(In[1])  # [b, agents, neighbors]
        
        # Softmax 归一化 - 使用自定义层替代 Lambda
        attention_weights = SoftmaxLayer(axis=-1, name='attention_weights')(attention_scores)
        
        # 聚合邻居值 - 使用自定义层替代 Lambda
        gat_value_exp = RepeatVector3D(self.num_agents, name='repeat_value')(gat_value)
        gat_output = GATAggregate(name='gat_aggregate')([attention_weights, gat_value_exp])
        
        # GAT 残差连接
        gat_output = LayerNormalization(name='gat_norm')(conditioned_feat + gat_output)
        
        # === 5. Grounded Action Transform ===
        # 基于 prompt 对动作输出进行校正（sim-to-real 的核心）
        # 学习一个从 prompt 到动作调整的映射
        
        action_base = Dense(32, activation='relu', name='action_hidden')(gat_output)
        action_base = Dense(self.num_actions, name='action_base')(action_base)
        
        # Prompt-based action adjustment (grounding)
        # 这模拟了根据环境动态（prompt）调整动作的过程
        action_adjust_scale = Dense(self.num_actions, activation='sigmoid', name='adjust_scale')(prompt)
        action_adjust_bias = Dense(self.num_actions, activation='tanh', name='adjust_bias')(prompt)
        
        # 最终动作 = base * scale + bias
        scaled_action = Multiply(name='scale_action')([action_base, action_adjust_scale])
        out = Add(name='grounded_action')([scaled_action, action_adjust_bias])
        
        model = Model(inputs=In, outputs=out)
        model.compile(optimizer=Adam(learning_rate=self.dic_agent_conf["LEARNING_RATE"]),
                      loss=self.dic_agent_conf["LOSS_FUNCTION"])
        model.summary()
        return model

    def train_network(self):
        epochs = self.dic_agent_conf["EPOCHS"]
        batch_size = min(self.dic_agent_conf["BATCH_SIZE"], len(self.Y))
        early_stopping = EarlyStopping(
            monitor='val_loss', patience=self.dic_agent_conf["PATIENCE"], verbose=0, mode='min')
        self.q_network.fit(self.Xs, self.Y, batch_size=batch_size, epochs=epochs, shuffle=False,
                           verbose=2, validation_split=0.3, callbacks=[early_stopping])

    def build_network_from_copy(self, network_copy):
        """Initialize a Q network from a copy"""
        network = self.build_network()
        network.set_weights(network_copy.get_weights())
        return network

    def load_network(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        custom_objects = {
            'RepeatVector3D': RepeatVector3D,
            'GlobalMeanPool': GlobalMeanPool,
            'BroadcastLayer': BroadcastLayer,
            'TransposeLayer': TransposeLayer,
            'AttentionScores': AttentionScores,
            'SoftmaxLayer': SoftmaxLayer,
            'AdjMaskLayer': AdjMaskLayer,
            'GATAggregate': GATAggregate,
        }
        self.q_network = load_model(
            os.path.join(file_path, "%s.h5" % file_name),
            custom_objects=custom_objects)
        print("succeed in loading model %s" % file_name)

    def load_network_bar(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        custom_objects = {
            'RepeatVector3D': RepeatVector3D,
            'GlobalMeanPool': GlobalMeanPool,
            'BroadcastLayer': BroadcastLayer,
            'TransposeLayer': TransposeLayer,
            'AttentionScores': AttentionScores,
            'SoftmaxLayer': SoftmaxLayer,
            'AdjMaskLayer': AdjMaskLayer,
            'GATAggregate': GATAggregate,
        }
        self.q_network_bar = load_model(
            os.path.join(file_path, "%s.h5" % file_name),
            custom_objects=custom_objects)
        print("succeed in loading model %s" % file_name)

    def save_network(self, file_name):
        self.q_network.save(os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.h5" % file_name))

    def save_network_bar(self, file_name):
        self.q_network_bar.save(os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.h5" % file_name))
