# -*- coding = utf-8 -*-
"""
曲率消融实验专用的 HyperbolicAgent
支持从配置文件读取曲率参数
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import random
import torch.nn.init as init
import math
import torch.nn.functional as F
from torch.nn import Parameter

device = torch.device("cpu")


def build_memory():
    return []


class Agent(object):
    def __init__(self, dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id="0"):
        self.dic_agent_conf = dic_agent_conf
        self.dic_traffic_env_conf = dic_traffic_env_conf
        self.dic_path = dic_path
        self.intersection_id = intersection_id

    def choose_action(self):
        raise NotImplementedError


class HyperbolicAgentCurvature(Agent):
    """支持动态曲率参数的 HyperbolicAgent"""
    
    def __init__(self, dic_agent_conf=None, dic_traffic_env_conf=None, dic_path=None, cnt_round=None,
                 intersection_id="0"):
        super(HyperbolicAgentCurvature, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path, intersection_id)
        
        self.CNN_layers = dic_agent_conf['CNN_layers']
        self.num_agents = dic_traffic_env_conf['NUM_INTERSECTIONS']
        self.num_neighbors = min(dic_traffic_env_conf['TOP_K_ADJACENCY'], self.num_agents)
        
        # 从配置读取曲率参数，默认为 1.0
        self.curvature = dic_traffic_env_conf.get('CURVATURE', 1.0)
        print(f"[CurvatureAblation] 使用曲率 c = {self.curvature}")
        
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        self.len_feature = self._cal_len_feature()
        self.memory = build_memory()
        
        if cnt_round == 0:
            self.q_network = self.build_network()
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.dic_agent_conf["LEARNING_RATE"])
            self.criterion = nn.MSELoss()
            self.q_network_bar = self.build_network_from_copy(self.q_network)
        else:
            try:
                self.load_network("round_{0}_inter_{1}".format(cnt_round - 1, self.intersection_id))
                if "UPDATE_Q_BAR_EVERY_C_ROUND" in self.dic_agent_conf:
                    if self.dic_agent_conf["UPDATE_Q_BAR_EVERY_C_ROUND"]:
                        self.load_network_bar("round_{0}_inter_{1}".format(
                            max((cnt_round - 1) // self.dic_agent_conf["UPDATE_Q_BAR_FREQ"] * self.dic_agent_conf[
                                "UPDATE_Q_BAR_FREQ"], 0),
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
        lab = torch.tensor(adjacency_index_new).to(device)
        lab = torch.nn.functional.one_hot(lab, num_classes=self.num_agents).float()
        return lab

    def convert_state_to_input(self, s):
        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][:-1]
        inputs = []
        for i in range(len(used_feature)):
            inputs.append(s[used_feature[i]])
        return self._concat_list(inputs)

    def _concat_list(self, list_to_concat):
        result_array = np.concatenate(list_to_concat)
        return result_array

    def choose_action(self, state):
        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][:-1]
        _adj = state["adjacency_matrix"]
        _adj2 = self.adjacency_index2matrix(np.array([_adj]))
        
        _state = self.convert_state_to_input(state)
        _state2 = torch.tensor(np.array([[_state]])).to(device)
        
        q_values = self.q_network(_state2, _adj2)
        
        if random.random() <= self.dic_agent_conf["EPSILON"]:
            return random.randrange(self.num_actions)
        else:
            return torch.argmax(q_values[0, 0]).item()

    def remember(self, state, action, reward, next_state, done, cur_agent, action_rest):
        self.memory.append([state, action, reward, next_state, done, cur_agent, action_rest])

    def prepare_Xs_Y(self, memory):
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
                _state[j].append(self._concat_list([state[used_feature[i]] for i in range(len(used_feature))]))
                _next_state[j].append(
                    self._concat_list([next_state[used_feature[i]] for i in range(len(used_feature))]))
            _adjs.append(_adj)
        
        _adjs2 = self.adjacency_index2matrix(np.array(_adjs))
        _state2 = torch.tensor(np.concatenate([np.array(ss) for ss in _state], axis=1)).to(device)
        _next_state2 = torch.tensor(np.concatenate([np.array(ss) for ss in _next_state], axis=1)).to(device)
        target = self.q_network(_state2, _adjs2)
        next_state_qvalues = self.q_network_bar(_next_state2, _adjs2).detach()
        final_target = target.clone().detach()
        
        for i in range(slice_size):
            for j in range(self.num_agents):
                final_target[i, j, _action[j][i]] = _reward[j][i] / self.dic_agent_conf["NORMAL_FACTOR"] + \
                                                    self.dic_agent_conf["GAMMA"] * torch.max(next_state_qvalues[i, j])

        self.Xs = [_state2, _adjs2]
        self.Y = final_target

    def build_network(self, MLP_layers=[32, 32]):
        # 使用自定义曲率值
        model = NetworkCurvature(MLP_layers, self.dic_agent_conf, self.dic_traffic_env_conf, 
                                 self.len_feature, self.curvature)
        model.to(device)
        return model

    def train_network(self):
        with torch.no_grad():
            epochs = self.dic_agent_conf["EPOCHS"]
            batch_size = min(self.dic_agent_conf["BATCH_SIZE"], len(self.Y))
            min_loss = np.array([2, 3, 1, 4, 5], dtype='float')
            min_loss = np.sort(min_loss)

        for epoch in range(epochs):
            perm = np.arange(self.Xs[0].size(0))
            np.random.shuffle(perm)
            loss_epoch = 0

            for i in range(0, len(perm), batch_size):
                indices = perm[i:i + batch_size]
                batch_Xs = [X[indices].to(device) for X in self.Xs]
                batch_Y = self.Y[indices].to(device)

                q_values = self.q_network(batch_Xs[0], batch_Xs[1])
                loss = self.criterion(q_values, batch_Y)
                self.optimizer.zero_grad()
                loss.backward(retain_graph=True)
                self.optimizer.step()

                loss_epoch += loss.item()

            average_loss = loss_epoch / len(perm)
            print("Epoch: {}/{}, Loss: {:.5f}".format(epoch + 1, epochs, average_loss))

            if average_loss > min_loss[4]:
                print("验证损失没有改善。停止训练。")
                break
            else:
                min_loss[4] = average_loss
                min_loss = np.sort(min_loss)

    def build_network_from_copy(self, network_copy):
        network = self.build_network()
        network.load_state_dict(network_copy.state_dict())
        return network

    def load_network(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        self.q_network = self.build_network()
        self.q_network.load_state_dict(torch.load(os.path.join(file_path, "%s.pt" % file_name)))
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.dic_agent_conf["LEARNING_RATE"])
        self.criterion = nn.MSELoss()

    def load_network_bar(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        self.q_network_bar = self.build_network()
        self.q_network_bar.load_state_dict(torch.load(os.path.join(file_path, "%s.pt" % file_name)))

    def save_network(self, file_name):
        torch.save(self.q_network.state_dict(), os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.pt" % file_name))


class NetworkCurvature(nn.Module):
    """支持自定义曲率的网络"""
    
    def __init__(self, MLP_layers=[32, 32], dic_agent_conf=None, dic_traffic_env_conf=None, 
                 len_feature=20, curvature=1.0):
        super(NetworkCurvature, self).__init__()
        self.dic_agent_conf = dic_agent_conf
        self.dic_traffic_env_conf = dic_traffic_env_conf
        self.num_actions = len(self.dic_traffic_env_conf["PHASE"])
        
        self.len_feature = len_feature
        self.Poincare = PoincareBall()
        
        # 使用传入的曲率值，而不是固定为 1.0
        self.c = nn.Parameter(torch.Tensor([curvature]))
        print(f"[NetworkCurvature] 初始化曲率 c = {curvature}")
        
        self.HNN = HNN_MLP(self.c, self.Poincare, len_feature)
        self.fc = nn.Linear(32, self.num_actions)

    def forward(self, feats, adj):
        feats = feats.to(torch.float32)
        out = self.HNN(feats)
        out = self.Poincare.proj_tan0(self.Poincare.logmap0(out, c=self.c), self.c)
        out = self.fc(out)
        return out


# ============================================
# Poincare Ball 和 HNN 相关类
# ============================================

class PoincareBall:
    def __init__(self):
        self.min_norm = 1e-15
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    def sqdist(self, p1, p2, c):
        sqrt_c = c ** 0.5
        dist_c = self.artanh(
            sqrt_c * self.mobius_add(-p1, p2, c, dim=-1).norm(dim=-1, p=2, keepdim=False)
        )
        dist = dist_c * 2 / sqrt_c
        return dist ** 2

    def _lambda_x(self, x, c):
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def egrad2rgrad(self, p, dp, c):
        lambda_p = self._lambda_x(p, c)
        dp /= lambda_p.pow(2)
        return dp

    def proj(self, x, c):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def proj_tan(self, u, p, c):
        return u

    def proj_tan0(self, u, c):
        return u

    def expmap(self, u, p, c):
        sqrt_c = c ** 0.5
        u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        second_term = (
            self.tanh(sqrt_c / 2 * self._lambda_x(p, c) * u_norm)
            * u
            / (sqrt_c * u_norm)
        )
        gamma_1 = self.mobius_add(p, second_term, c)
        return gamma_1

    def logmap(self, p1, p2, c):
        sub = self.mobius_add(-p1, p2, c)
        sub_norm = sub.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        lam = self._lambda_x(p1, c)
        sqrt_c = c ** 0.5
        return 2 / sqrt_c / lam * self.artanh(sqrt_c * sub_norm) * sub / sub_norm

    def expmap0(self, u, c):
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        gamma_1 = self.tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
        return gamma_1

    def logmap0(self, p, c):
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        scale = 1. / sqrt_c * self.artanh(sqrt_c * p_norm) / p_norm
        return scale * p

    def mobius_add(self, x, y, c, dim=-1):
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / denom.clamp_min(self.min_norm)

    def mobius_matvec(self, m, x, c):
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res_c = self.tanh(mx_norm / x_norm * self.artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype, device=res_c.device)
        res = torch.where(cond, res_0, res_c)
        return res

    def tanh(self, x):
        return x.clamp(-15, 15).tanh()

    def artanh(self, x):
        return Artanh.apply(x)


class Artanh(torch.autograd.Function):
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


class HNN_MLP(nn.Module):
    def __init__(self, c, manifold, len_feature):
        super(HNN_MLP, self).__init__()
        self.c = c
        self.manifold = manifold
        self.H_layer1 = HNNLayer(self.manifold, len_feature, 64, self.c, 0, 'relu', 1)
        self.H_layer2 = HNNLayer(self.manifold, 64, 32, self.c, 0, 'relu', 1)

    def forward(self, x):
        x = self.manifold.proj(self.manifold.expmap0(self.manifold.proj_tan0(x, self.c), c=self.c), c=self.c)
        x = self.H_layer1(x)
        x = self.H_layer2(x)
        return x


class HNNLayer(nn.Module):
    def __init__(self, manifold, in_features, out_features, c, dropout, act, use_bias):
        super(HNNLayer, self).__init__()
        self.linear = HypLinear(manifold, in_features, out_features, c, dropout, use_bias)
        self.hyp_act = HypAct(manifold, c, c, act)

    def forward(self, x):
        h = self.linear.forward(x)
        h = self.hyp_act.forward(h)
        return h


class HypLinear(nn.Module):
    def __init__(self, manifold, in_features, out_features, c, dropout, use_bias):
        super(HypLinear, self).__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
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


class HypAct(nn.Module):
    def __init__(self, manifold, c_in, c_out, act):
        super(HypAct, self).__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
        self.act = getattr(F, act)

    def forward(self, x):
        xt = self.act(self.manifold.logmap0(x, c=self.c_in))
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        return self.manifold.proj(self.manifold.expmap0(xt, c=self.c_out), c=self.c_out)
