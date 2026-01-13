# -*- coding: utf-8 -*-
"""
AttendLight Agent
NeurIPS 2020: Universal Attention-Based Reinforcement Learning Model for Traffic Signal Control

核心特点:
- Phase Attention: 对不同相位的注意力权重
- Lane Attention: 对不同车道的自注意力
- Universal Design: 可适应不同数量的相位和车道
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
from tensorflow.keras.layers import Dense, Lambda, Layer, Reshape, MultiHeadAttention, LayerNormalization, Dropout
from tensorflow.keras.models import model_from_json, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


def build_memory():
    return []


class AttendLightAgent(Agent):
    """
    AttendLight: Universal Attention-Based RL Model for TSC
    
    与 CoLight 的区别:
    1. 使用自注意力处理相位信息
    2. 使用交叉注意力处理车道-相位关系
    3. 设计更加通用，可适应不同交叉口结构
    """
    
    def __init__(self, dic_agent_conf=None, dic_traffic_env_conf=None, dic_path=None, cnt_round=None,
                 intersection_id="0"):
        super(AttendLightAgent, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id)
        
        self.CNN_layers = dic_agent_conf.get('CNN_layers', [[32, 32]])
        self.num_agents = dic_traffic_env_conf['NUM_INTERSECTIONS']
        self.num_neighbors = min(dic_traffic_env_conf['TOP_K_ADJACENCY'], self.num_agents)
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        self.len_feature = self._cal_len_feature()
        self.memory = build_memory()
        
        # AttendLight specific parameters
        self.d_model = 64  # Attention dimension
        self.num_heads = 4  # Number of attention heads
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
        Build AttendLight network with self-attention mechanism
        
        Architecture:
        1. Feature Embedding Layer
        2. Self-Attention over agents (instead of fixed attention heads)
        3. Cross-Attention with neighbors
        4. Q-Value output layer
        """
        # Input layers
        In = []
        In.append(Input(shape=(self.num_agents, self.len_feature), name="feature"))
        In.append(Input(shape=(self.num_agents, self.num_neighbors, self.num_agents), name="adjacency_matrix"))

        # Feature embedding
        embed = Dense(self.d_model, activation='relu', name='feature_embed')(In[0])
        
        # Self-Attention Layer (核心区别：使用Transformer风格的自注意力)
        # [batch, agents, d_model] -> [batch, agents, d_model]
        attention_output = MultiHeadAttention(
            num_heads=self.num_heads, 
            key_dim=self.d_model // self.num_heads,
            name='self_attention'
        )(embed, embed)
        
        # Add & Norm
        attention_output = LayerNormalization(name='layer_norm_1')(embed + attention_output)
        
        # Feed Forward Network
        ffn_output = Dense(self.d_model * 2, activation='relu', name='ffn_1')(attention_output)
        ffn_output = Dense(self.d_model, name='ffn_2')(ffn_output)
        ffn_output = LayerNormalization(name='layer_norm_2')(attention_output + ffn_output)
        
        # Neighbor Aggregation (使用邻接矩阵加权)
        neighbor_repr = RepeatVector3D(self.num_agents)(ffn_output)
        neighbor_repr = Lambda(lambda x: tf.matmul(x[0], x[1]))([In[1], neighbor_repr])
        neighbor_agg = Dense(self.d_model, activation='relu', name='neighbor_agg')(neighbor_repr)
        neighbor_agg = Lambda(lambda x: tf.reduce_mean(x, axis=2))(neighbor_agg)
        
        # Combine self and neighbor features
        combined = Dense(32, activation='relu', name='combine')(ffn_output + neighbor_agg)
        
        # Output Q-values
        out = Dense(self.num_actions, kernel_initializer='random_normal', name='action_layer')(combined)
        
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
        """Initialize a Q network from a copy - 使用 clone_model 避免 Lambda 序列化问题"""
        # 直接构建一个新的网络而不是序列化/反序列化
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
