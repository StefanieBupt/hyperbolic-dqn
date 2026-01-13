"""
曲率消融实验脚本 (Curvature Ablation Study)
测试不同曲率参数 c 对 HyperbolicLight 性能的影响
"""

import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.utils import pipeline_wrapper, merge
from utils import config
import time
from multiprocessing import Process
import argparse
import json
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Curvature Ablation Study')
    parser.add_argument("-memo", type=str, default='curvature_ablation')
    parser.add_argument("-mod", type=str, default="HyperbolicLight")
    parser.add_argument("-curvature", type=float, default=1.0, help="Curvature value to test")
    parser.add_argument("-eightphase", action="store_true", default=False)
    parser.add_argument("-gen", type=int, default=1)
    parser.add_argument("-multi_process", action="store_true", default=False)
    parser.add_argument("-workers", type=int, default=3)
    parser.add_argument("-rounds", type=int, default=80, help="Number of training rounds")
    # 数据集选择
    parser.add_argument("-hangzhou", action="store_true", default=False)
    parser.add_argument("-jinan", action="store_true", default=False)
    parser.add_argument("-newyork", action="store_true", default=False)
    parser.add_argument("-all_curvatures", action="store_true", default=False, 
                        help="Run all curvature values [0.5, 1.0, 2.0, 4.0]")
    return parser.parse_args()


def run_experiment(curvature, dataset_config, args):
    """运行单个曲率实验"""
    print(f"\n{'='*60}")
    print(f"开始曲率消融实验: c = {curvature}")
    print(f"数据集: {dataset_config['template']}")
    print(f"{'='*60}\n")
    
    road_net = dataset_config['road_net']
    traffic_file_list = dataset_config['traffic_file_list']
    template = dataset_config['template']
    count = dataset_config['count']
    num_rounds = args.rounds
    
    NUM_COL = int(road_net.split('_')[1])
    NUM_ROW = int(road_net.split('_')[0])
    num_intersections = NUM_ROW * NUM_COL
    
    for traffic_file in traffic_file_list:
        # 在 memo 中包含曲率值
        memo = f"curvature_c{curvature}_{template}"
        
        dic_agent_conf_extra = {
            "CNN_layers": [[32, 32]],
            "CURVATURE": curvature,  # 添加曲率参数
        }
        deploy_dic_agent_conf = merge(getattr(config, "DIC_BASE_AGENT_CONF"), dic_agent_conf_extra)

        dic_traffic_env_conf_extra = {
            "NUM_ROUNDS": num_rounds,
            "NUM_GENERATORS": args.gen,
            "NUM_AGENTS": 1,
            "NUM_INTERSECTIONS": num_intersections,
            "RUN_COUNTS": count,
            "MODEL_NAME": args.mod,
            "NUM_ROW": NUM_ROW,
            "NUM_COL": NUM_COL,
            "TRAFFIC_FILE": traffic_file,
            "ROADNET_FILE": f"roadnet_{road_net}.json",
            "CURVATURE": curvature,  # 添加曲率参数到环境配置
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
        
        dic_path_extra = {
            "PATH_TO_MODEL": os.path.join("model", memo, traffic_file + "_" +
                                          time.strftime('%m_%d_%H_%M_%S', time.localtime(time.time()))),
            "PATH_TO_WORK_DIRECTORY": os.path.join("records", memo, traffic_file + "_"
                                                   + time.strftime('%m_%d_%H_%M_%S', time.localtime(time.time()))),
            "PATH_TO_DATA": os.path.join("..", "data", template, str(road_net)),
            "PATH_TO_ERROR": os.path.join("errors", memo)
        }
        
        deploy_dic_traffic_env_conf = merge(config.dic_traffic_env_conf, dic_traffic_env_conf_extra)
        deploy_dic_path = merge(config.DIC_PATH, dic_path_extra)

        pipeline_wrapper(dic_agent_conf=deploy_dic_agent_conf,
                        dic_traffic_env_conf=deploy_dic_traffic_env_conf,
                        dic_path=deploy_dic_path)
    
    print(f"\n曲率 c = {curvature} 实验完成!")
    return curvature


def get_dataset_config(args):
    """根据参数获取数据集配置"""
    if args.jinan:
        return {
            'count': 3600,
            'road_net': "3_4",
            'traffic_file_list': ["anon_3_4_jinan_real.json"],
            'template': "Jinan"
        }
    elif args.hangzhou:
        return {
            'count': 3600,
            'road_net': "4_4",
            'traffic_file_list': ["anon_4_4_hangzhou_real.json"],
            'template': "Hangzhou"
        }
    elif args.newyork:
        return {
            'count': 3600,
            'road_net': "28_7",
            'traffic_file_list': ["anon_28_7_newyork_real_double.json"],
            'template': "newyork_28_7"
        }
    else:
        # 默认使用 Jinan
        return {
            'count': 3600,
            'road_net': "3_4",
            'traffic_file_list': ["anon_3_4_jinan_real.json"],
            'template': "Jinan"
        }


def main():
    args = parse_args()
    dataset_config = get_dataset_config(args)
    
    # 测试的曲率值
    if args.all_curvatures:
        curvatures = [0.5, 1.0, 2.0, 4.0]
    else:
        curvatures = [args.curvature]
    
    print("\n" + "="*60)
    print("曲率消融实验 (Curvature Ablation Study)")
    print("="*60)
    print(f"数据集: {dataset_config['template']}")
    print(f"训练轮数: {args.rounds}")
    print(f"测试曲率: {curvatures}")
    print("="*60 + "\n")
    
    results = {}
    for c in curvatures:
        result = run_experiment(c, dataset_config, args)
        results[c] = result
    
    # 保存实验配置
    result_summary = {
        'curvatures': curvatures,
        'dataset': dataset_config['template'],
        'rounds': args.rounds,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    os.makedirs('results', exist_ok=True)
    with open(f"results/curvature_ablation_{dataset_config['template']}.json", 'w') as f:
        json.dump(result_summary, f, indent=2)
    
    print("\n" + "="*60)
    print("所有曲率实验完成!")
    print("="*60)


if __name__ == "__main__":
    main()
