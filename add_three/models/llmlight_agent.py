# -*- coding: utf-8 -*-
"""
LLMLight Agent (Simplified Version)
arXiv 2023: Large Language Models as Traffic Signal Control Agents

核心特点:
- LLM 推理: 使用语言模型理解交通状态并做出决策
- 可解释性: 生成人类可理解的决策理由
- 泛化能力: 利用 LLM 的预训练知识实现少样本泛化

论文: Siqi Lai et al., "LLMLight: Large Language Models as Traffic Signal Control Agents", 2023

注意: 由于真实 LLM API 调用代价高昂，本实现使用神经网络模拟 LLM 的推理过程，
      保留 LLMLight 的架构设计思想。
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
from tensorflow.keras.layers import (Dense, Lambda, Layer, Reshape, Concatenate, 
                                     LayerNormalization, Dropout, MultiHeadAttention)
from tensorflow.keras.models import model_from_json, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


def build_memory():
    return []


class LLMLightAgent(Agent):
    """
    LLMLight: LLMs as Traffic Signal Control Agents (Simplified Version)
    
    核心思想:
    1. Traffic State Encoder: 将交通状态编码为"文本表示"（向量形式）
    2. Reasoning Module: 模拟 LLM 的链式推理过程
    3. Knowledge Integration: 嵌入交通控制的领域知识
    4. Interpretable Decision: 生成可解释的动作选择
    
    与其他方法的区别:
    - vs CoLight: 模拟 LLM 推理而非纯注意力
    - vs AttendLight: 增加知识嵌入和链式推理
    - vs RL 方法: 更强调可解释性和泛化
    """
    
    def __init__(self, dic_agent_conf=None, dic_traffic_env_conf=None, dic_path=None, cnt_round=None,
                 intersection_id="0"):
        super(LLMLightAgent, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id)
        
        self.CNN_layers = dic_agent_conf.get('CNN_layers', [[32, 32]])
        self.num_agents = dic_traffic_env_conf['NUM_INTERSECTIONS']
        self.num_neighbors = min(dic_traffic_env_conf['TOP_K_ADJACENCY'], self.num_agents)
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        self.len_feature = self._cal_len_feature()
        self.memory = build_memory()
        
        # LLMLight 特有参数 (模拟 LLM 架构)
        self.d_model = 64           # 模型维度（模拟 LLM hidden size）
        self.num_heads = 4          # 注意力头数（模拟 LLM attention）
        self.num_reasoning_steps = 2  # 链式推理步数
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
        Build LLMLight network simulating LLM reasoning
        
        Architecture (模拟 LLM 推理):
        1. Traffic State Encoder: 将交通状态编码为"语义表示"
        2. Knowledge Embedding: 嵌入交通控制领域知识
        3. Chain-of-Thought Reasoning: 模拟链式推理
        4. Neighbor Context: 考虑邻居交叉口上下文
        5. Action Selection: 生成可解释的动作选择
        """
        # Input layers
        In = []
        In.append(Input(shape=(self.num_agents, self.len_feature), name="feature"))
        In.append(Input(shape=(self.num_agents, self.num_neighbors, self.num_agents), name="adjacency_matrix"))

        # === 1. Traffic State Encoder (模拟 LLM 对交通状态的理解) ===
        # 类似 LLM 将文本编码为向量
        state_embed = Dense(self.d_model, activation='relu', name='state_encoder')(In[0])
        state_embed = LayerNormalization(name='state_norm')(state_embed)
        
        # === 2. Knowledge Embedding (交通控制领域知识) ===
        # 模拟 LLM 的预训练知识：相位关系、压力概念等
        knowledge_embed = Dense(self.d_model, activation='relu', name='knowledge_embed')(state_embed)
        
        # 知识融合
        state_with_knowledge = state_embed + 0.3 * knowledge_embed
        
        # === 3. Chain-of-Thought Reasoning (链式推理) ===
        # 模拟 LLM 的多步推理过程
        reasoning_state = state_with_knowledge
        
        for step in range(self.num_reasoning_steps):
            # Self-attention (模拟 LLM 的上下文理解)
            attention_output = MultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=self.d_model // self.num_heads,
                name=f'reasoning_attention_{step}'
            )(reasoning_state, reasoning_state)
            
            # Residual + LayerNorm
            reasoning_state = LayerNormalization(name=f'reasoning_norm_{step}')(
                reasoning_state + attention_output
            )
            
            # Feed-forward (模拟 LLM 的推理变换)
            ff_output = Dense(self.d_model * 2, activation='gelu', name=f'reasoning_ff1_{step}')(reasoning_state)
            ff_output = Dense(self.d_model, name=f'reasoning_ff2_{step}')(ff_output)
            reasoning_state = LayerNormalization(name=f'reasoning_ff_norm_{step}')(
                reasoning_state + ff_output
            )
        
        # === 4. Neighbor Context (邻居上下文) ===
        # 模拟 LLM 理解"附近交叉口情况"
        neighbor_repr = RepeatVector3D(self.num_agents)(reasoning_state)
        neighbor_repr = Lambda(lambda x: tf.matmul(x[0], x[1]))([In[1], neighbor_repr])
        neighbor_context = Dense(self.d_model, activation='relu', name='neighbor_context')(neighbor_repr)
        neighbor_context = Lambda(lambda x: tf.reduce_mean(x, axis=2), name='avg_neighbor')(neighbor_context)
        
        # 融合推理结果和邻居上下文
        final_repr = Dense(self.d_model, activation='relu', name='context_fusion')(
            Concatenate()([reasoning_state, neighbor_context])
        )
        
        # === 5. Action Selection (动作选择) ===
        # 模拟 LLM 生成决策
        decision_layer = Dense(32, activation='relu', name='decision_layer')(final_repr)
        out = Dense(self.num_actions, kernel_initializer='random_normal', name='action_layer')(decision_layer)
        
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
        self.q_network = load_model(
            os.path.join(file_path, "%s.h5" % file_name),
            custom_objects={'RepeatVector3D': RepeatVector3D})
        print("succeed in loading model %s" % file_name)

    def load_network_bar(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        self.q_network_bar = load_model(
            os.path.join(file_path, "%s.h5" % file_name),
            custom_objects={'RepeatVector3D': RepeatVector3D})
        print("succeed in loading model %s" % file_name)

    def save_network(self, file_name):
        self.q_network.save(os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.h5" % file_name))

    def save_network_bar(self, file_name):
        self.q_network_bar.save(os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.h5" % file_name))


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
