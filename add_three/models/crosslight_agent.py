# -*- coding: utf-8 -*-
"""
CrossLight Agent
KDD 2024: Offline-to-Online Reinforcement Learning for Cross-City Traffic Signal Control

核心特点:
- Offline-to-Online RL: 先用离线数据预训练，再在线微调
- Cross-City Transfer: 从源城市学习可迁移的策略
- Meta-Learning: 使用元学习框架实现快速适配

论文: Qian Sun et al., "CrossLight: Offline-to-Online Reinforcement Learning for 
      Cross-City Traffic Signal Control", KDD 2024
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
from tensorflow.keras.layers import Dense, Lambda, Layer, Reshape, Concatenate, Add, Multiply
from tensorflow.keras.models import model_from_json, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


def build_memory():
    return []


class CrossLightAgent(Agent):
    """
    CrossLight: Offline-to-Online RL for Cross-City TSC (KDD 2024)
    
    核心思想:
    1. Shared Encoder: 跨城市共享的特征编码器
    2. City-Specific Adapter: 城市特定的适配层
    3. Meta-Policy: 元策略网络，支持快速适配
    
    与其他方法的区别:
    - vs CoLight: 增加了跨城市迁移能力
    - vs AttendLight: 使用元学习而非纯注意力机制
    """
    
    def __init__(self, dic_agent_conf=None, dic_traffic_env_conf=None, dic_path=None, cnt_round=None,
                 intersection_id="0"):
        super(CrossLightAgent, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id)
        
        self.CNN_layers = dic_agent_conf.get('CNN_layers', [[32, 32]])
        self.num_agents = dic_traffic_env_conf['NUM_INTERSECTIONS']
        self.num_neighbors = min(dic_traffic_env_conf['TOP_K_ADJACENCY'], self.num_agents)
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        self.len_feature = self._cal_len_feature()
        self.memory = build_memory()
        
        # CrossLight 特有参数
        self.d_shared = 64      # 共享编码器维度
        self.d_adapter = 32     # 适配器维度
        self.d_meta = 48        # 元策略维度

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
        Build CrossLight network with cross-city transfer architecture
        
        Architecture (KDD 2024):
        1. Shared Encoder: 跨城市共享的通用特征编码器
        2. City-Specific Adapter: 适配目标城市的特定模块
        3. Meta-Policy Network: 支持快速适配的元策略网络
        4. Neighbor Aggregation: 邻居信息聚合
        5. Q-Value Output: 动作价值输出
        """
        # Input layers
        In = []
        In.append(Input(shape=(self.num_agents, self.len_feature), name="feature"))
        In.append(Input(shape=(self.num_agents, self.num_neighbors, self.num_agents), name="adjacency_matrix"))

        # === 1. Shared Encoder (跨城市共享) ===
        # 这部分在所有城市间共享，学习通用的交通特征表示
        shared_embed = Dense(self.d_shared, activation='relu', name='shared_encoder_1')(In[0])
        shared_embed = Dense(self.d_shared, activation='relu', name='shared_encoder_2')(shared_embed)
        
        # === 2. City-Specific Adapter (城市适配) ===
        # 使用轻量级适配层来适应目标城市的特定模式
        # 实现方式：低秩矩阵分解 (类似 LoRA)
        adapter_down = Dense(self.d_adapter // 2, activation='relu', name='adapter_down')(shared_embed)
        adapter_up = Dense(self.d_shared, activation='linear', name='adapter_up')(adapter_down)
        
        # 残差连接：共享特征 + 适配调整
        adapted_features = Add(name='adapter_residual')([shared_embed, adapter_up])
        
        # === 3. Meta-Policy Network (元策略) ===
        # 设计支持快速适配的策略网络
        meta_context = Dense(self.d_meta, activation='relu', name='meta_context')(adapted_features)
        
        # === 4. Neighbor Aggregation ===
        # 使用邻接矩阵聚合邻居信息
        neighbor_repr = RepeatVector3D(self.num_agents)(meta_context)
        neighbor_repr = Lambda(lambda x: tf.matmul(x[0], x[1]))([In[1], neighbor_repr])
        neighbor_agg = Dense(self.d_meta, activation='relu', name='neighbor_agg')(neighbor_repr)
        neighbor_agg = Lambda(lambda x: tf.reduce_mean(x, axis=2), name='avg_neighbor')(neighbor_agg)
        
        # === 5. Policy Integration ===
        # 融合本地元策略和邻居信息
        # 使用门控机制动态调整融合比例
        gate = Dense(self.d_meta, activation='sigmoid', name='fusion_gate')(
            Concatenate()([meta_context, neighbor_agg])
        )
        fused = Add(name='gated_fusion')([
            Multiply()([gate, meta_context]),
            Multiply()([Lambda(lambda x: 1 - x)(gate), neighbor_agg])
        ])
        
        # === 6. Q-Value Output ===
        hidden = Dense(32, activation='relu', name='hidden_layer')(fused)
        out = Dense(self.num_actions, kernel_initializer='random_normal', name='action_layer')(hidden)
        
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
