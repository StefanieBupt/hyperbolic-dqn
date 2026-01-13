# -*- coding: utf-8 -*-
"""
AttendLight 运行脚本
基于 run_hyperboliclight.py 修改

关键修复：在所有 import 之前注入新的 Agent
"""
import sys
import os

# 确保能找到父目录的模块
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

# ============ 关键修复：在导入 pipeline 之前注入新 Agent ============
# 先导入 config 模块
from utils import config

# 导入新的 Agent
from add.models.attendlight_agent import AttendLightAgent
from add.models.prglight_agent import PRGLightAgent

# 注入到 DIC_AGENTS（在其他模块 import 之前）
config.DIC_AGENTS["AttendLight"] = AttendLightAgent
config.DIC_AGENTS["PRGLight"] = PRGLightAgent

# 更新 LIST_MODEL_NEED_TO_UPDATE
if "AttendLight" not in config.dic_traffic_env_conf["LIST_MODEL_NEED_TO_UPDATE"]:
    config.dic_traffic_env_conf["LIST_MODEL_NEED_TO_UPDATE"].append("AttendLight")
if "PRGLight" not in config.dic_traffic_env_conf["LIST_MODEL_NEED_TO_UPDATE"]:
    config.dic_traffic_env_conf["LIST_MODEL_NEED_TO_UPDATE"].append("PRGLight")

print("[INFO] Injected AttendLight and PRGLight into DIC_AGENTS")
# ============ 关键修复2：修补 generator.py 的模型检查列表 ============
# generator.py 在第54-56行硬编码了模型列表，需要 monkey-patch
import utils.generator as generator_module
original_generate = generator_module.Generator.generate

def patched_generate(self):
    """Patched generate method to handle AttendLight/PRGLight correctly"""
    from utils.cityflow_env import CityFlowEnv
    import time
    
    reset_env_start_time = time.time()
    done = False
    state = self.env.reset()
    step_num = 0
    reset_env_time = time.time() - reset_env_start_time
    running_start_time = time.time()
    
    while not done and step_num < int(self.dic_traffic_env_conf["RUN_COUNTS"] /
                                      self.dic_traffic_env_conf["MIN_ACTION_TIME"]):
        action_list = []
        step_start_time = time.time()
        for i in range(self.dic_traffic_env_conf["NUM_AGENTS"]):
            # 修改：将 AttendLight 和 PRGLight 添加到特殊处理列表
            if self.dic_traffic_env_conf["MODEL_NAME"] in ["EfficientPressLight", "EfficientColight",
                                                           "EfficientMPLight", "HyperbolicLight",
                                                           "AdvancedMPLight", "AdvancedColight", "AdvancedDQN",
                                                           "AttendLight", "PRGLight"]:
                one_state = state
                action = self.agents[i].choose_action(step_num, one_state)
                action_list = action
            else:
                one_state = state[i]
                action = self.agents[i].choose_action(step_num, one_state)
                action_list.append(action)

        next_state, reward, done, _ = self.env.step(action_list)
        print("time: {0}, running_time: {1}".format(self.env.get_current_time() -
                                                    self.dic_traffic_env_conf["MIN_ACTION_TIME"],
                                                    time.time()-step_start_time))
        state = next_state
        step_num += 1
        
    running_time = time.time() - running_start_time
    log_start_time = time.time()
    print("start logging.......................")
    self.env.bulk_log_multi_process()
    log_time = time.time() - log_start_time
    self.env.end_cityflow()
    print("reset_env_time: ", reset_env_time)
    print("running_time: ", running_time)
    print("log_time: ", log_time)

generator_module.Generator.generate = patched_generate
print("[INFO] Patched Generator.generate to support AttendLight/PRGLight")

# ============ 关键修复3：修补 updater.py 的 load_sample_for_agents ============
import utils.updater as updater_module

def patched_load_sample_for_agents(self):
    """Patched method to handle AttendLight/PRGLight correctly"""
    import time
    start_time = time.time()
    print("Start load samples at", start_time)
    
    # 将 AttendLight/PRGLight 添加到 EfficientColight 相同的处理路径
    if self.dic_traffic_env_conf['MODEL_NAME'] in ["EfficientPressLight", "EfficientMPLight",
                                                   "AdvancedMPLight", "AdvancedDQN"]:
        sample_set_all = []
        for i in range(self.dic_traffic_env_conf['NUM_INTERSECTIONS']):
            sample_set = self.load_sample_with_forget(i)
            sample_set_all.extend(sample_set)
        self.agents[0].prepare_Xs_Y(sample_set_all)
    elif self.dic_traffic_env_conf['MODEL_NAME'] in ["PressLight"]:
        for i in range(self.dic_traffic_env_conf['NUM_INTERSECTIONS']):
            sample_set = self.load_sample_with_forget(i)
            self.agents[i].prepare_Xs_Y(sample_set)
    elif self.dic_traffic_env_conf['MODEL_NAME'] in ["EfficientColight", "AdvancedColight", "HyperbolicLight",
                                                     "AttendLight", "PRGLight"]:  # 添加新模型
        samples_list = []
        for i in range(self.dic_traffic_env_conf['NUM_INTERSECTIONS']):
            sample_set = self.load_sample_with_forget(i)
            samples_list.append(sample_set)
        self.agents[0].prepare_Xs_Y(samples_list)

updater_module.Updater.load_sample_for_agents = patched_load_sample_for_agents
print("[INFO] Patched Updater.load_sample_for_agents to support AttendLight/PRGLight")
# ============ 修补完成 ============

# 现在再导入其他模块（它们会使用已注入的 DIC_AGENTS）
from utils.utils import pipeline_wrapper, merge
import time
from multiprocessing import Process
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-memo",       type=str,           default='AttendLight_exp')
    parser.add_argument("-mod",        type=str,           default="AttendLight")
    parser.add_argument("-eightphase",  action="store_true", default=False)
    parser.add_argument("-gen",        type=int,            default=1)
    parser.add_argument("-multi_process", action="store_true", default=False)
    parser.add_argument("-workers",    type=int,            default=3)
    parser.add_argument("-hangzhou",    action="store_true", default=False)
    parser.add_argument("-jinan",       action="store_true", default=False)
    parser.add_argument("-custom",       action="store_true", default=False)
    parser.add_argument("-newyork_28_7",       action="store_true", default=False)
    parser.add_argument("-rounds",      type=int,            default=80)
    return parser.parse_args()


def main(in_args=None):
    if in_args.hangzhou:
        count = 3600
        road_net = "4_4"
        traffic_file_list = ["anon_4_4_hangzhou_real.json", "anon_4_4_hangzhou_real_5816.json"]
        num_rounds = in_args.rounds
        template = "Hangzhou"
    elif in_args.jinan:
        count = 3600
        road_net = "3_4"
        traffic_file_list = ["anon_3_4_jinan_real.json", "anon_3_4_jinan_real_2000.json",
                             "anon_3_4_jinan_real_2500.json"]
        num_rounds = in_args.rounds
        template = "Jinan"
    elif in_args.custom:
        count = 3600
        road_net = "16_16"
        traffic_file_list = ["anon_16_16_custom_sumo_2.json"]
        num_rounds = in_args.rounds
        template = "SumoConstruct2"
    elif in_args.newyork_28_7:
        count = 3600
        road_net = "28_7"
        traffic_file_list = ["anon_28_7_newyork_real_double.json", "anon_28_7_newyork_real_triple.json"]
        num_rounds = in_args.rounds
        template = "newyork_28_7"
    else:
        # 默认使用 Jinan 小数据集测试
        count = 3600
        road_net = "3_4"
        traffic_file_list = ["anon_3_4_jinan_real.json"]
        num_rounds = in_args.rounds
        template = "Jinan"

    NUM_COL = int(road_net.split('_')[1])
    NUM_ROW = int(road_net.split('_')[0])
    num_intersections = NUM_ROW * NUM_COL
    print('=' * 60)
    print(f'[AttendLight] Model: {in_args.mod}')
    print(f'[AttendLight] num_intersections: {num_intersections}')
    print(f'[AttendLight] traffic_files: {traffic_file_list}')
    print('=' * 60)
    
    process_list = []
    for traffic_file in traffic_file_list:
        dic_agent_conf_extra = {
            "CNN_layers": [[32, 32]],
        }
        deploy_dic_agent_conf = merge(getattr(config, "DIC_BASE_AGENT_CONF"), dic_agent_conf_extra)

        dic_traffic_env_conf_extra = {
            "NUM_ROUNDS": num_rounds,
            "NUM_GENERATORS": in_args.gen,
            "NUM_AGENTS": 1,
            "NUM_INTERSECTIONS": num_intersections,
            "RUN_COUNTS": count,
            "MODEL_NAME": in_args.mod,
            "NUM_ROW": NUM_ROW,
            "NUM_COL": NUM_COL,
            "TRAFFIC_FILE": traffic_file,
            "ROADNET_FILE": "roadnet_{0}.json".format(road_net),
            "LIST_STATE_FEATURE": [
                "cur_phase",
                "traffic_movement_pressure_queue_efficient",
                "lane_enter_running_part",
                "adjacency_matrix",
            ],
            "DIC_REWARD_INFO": {
                "queue_length": -0.25,
            },
        }
        if in_args.eightphase:
            dic_traffic_env_conf_extra["PHASE"] = {
                1: [0, 1, 0, 1, 0, 0, 0, 0],
                2: [0, 0, 0, 0, 0, 1, 0, 1],
                3: [1, 0, 1, 0, 0, 0, 0, 0],
                4: [0, 0, 0, 0, 1, 0, 1, 0],
                5: [1, 1, 0, 0, 0, 0, 0, 0],
                6: [0, 0, 1, 1, 0, 0, 0, 0],
                7: [0, 0, 0, 0, 0, 0, 1, 1],
                8: [0, 0, 0, 0, 1, 1, 0, 0]
            }
            dic_traffic_env_conf_extra["PHASE_LIST"] = ['WT_ET', 'NT_ST', 'WL_EL', 'NL_SL',
                                                        'WL_WT', 'EL_ET', 'SL_ST', 'NL_NT']
        
        dic_path_extra = {
            "PATH_TO_MODEL": os.path.join(BASE_DIR, "model", in_args.memo, traffic_file + "_" +
                                          time.strftime('%m_%d_%H_%M_%S', time.localtime(time.time()))),
            "PATH_TO_WORK_DIRECTORY": os.path.join(BASE_DIR, "records", in_args.memo, traffic_file + "_"
                                                   + time.strftime('%m_%d_%H_%M_%S', time.localtime(time.time()))),
            "PATH_TO_DATA": os.path.join(BASE_DIR, "data", template, str(road_net)),
            "PATH_TO_ERROR": os.path.join(BASE_DIR, "errors", in_args.memo)
        }
        deploy_dic_traffic_env_conf = merge(config.dic_traffic_env_conf, dic_traffic_env_conf_extra)
        deploy_dic_path = merge(config.DIC_PATH, dic_path_extra)

        if in_args.multi_process:
            ppl = Process(target=pipeline_wrapper,
                          args=(deploy_dic_agent_conf,
                                deploy_dic_traffic_env_conf,
                                deploy_dic_path))
            process_list.append(ppl)
        else:
            pipeline_wrapper(dic_agent_conf=deploy_dic_agent_conf,
                             dic_traffic_env_conf=deploy_dic_traffic_env_conf,
                             dic_path=deploy_dic_path)

    if in_args.multi_process:
        for i in range(0, len(process_list), in_args.workers):
            i_max = min(len(process_list), i + in_args.workers)
            for j in range(i, i_max):
                print(j)
                print("start_traffic")
                process_list[j].start()
                print("after_traffic")
            for k in range(i, i_max):
                print("traffic to join", k)
                process_list[k].join()
                print("traffic finish join", k)

    return in_args.memo


if __name__ == "__main__":
    args = parse_args()
    main(args)
