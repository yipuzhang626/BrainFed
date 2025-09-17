import numpy as np
import torch
import os
# import copy
# import matplotlib.pyplot as plt
# from model_BrainFed import OurModel
import argparse
# from BrainFed_test import test
# from collections import deque
# from torch_geometric.data import DataLoader
# from MyOwnDataset import MyOwnDataset
# from Cross_validation import train_test_split
import warnings
warnings.filterwarnings("ignore")
import sys
import random
import functools
import shutil

from logger import Logger
from train_fold import train_fold

def mkdir_if_not_exist(path):
    if not os.path.exists(path):
        os.makedirs(path)

def rmdir_if_exists(path):
    if os.path.exists(path) and os.path.isdir(path):
        shutil.rmtree(path)

def parse_args():
    parser = argparse.ArgumentParser() 
    parser.add_argument('--maxepoch', type=int, default=300, help='the max number of epochs of training')
    parser.add_argument('--lr', type = float, default=1e-3, help='learning rate')  #1e-2
    parser.add_argument('--depth', type = int, default=3, help='depth of Transformer')
    parser.add_argument('--heads', type = int, default=8, help='heads of attention') 
    parser.add_argument('--weight_decay', type = float, default=1e-3, help='weight decay')  #
    parser.add_argument('--ep', type=int, default=1e-3, help='condition of convergence')
    parser.add_argument('--temperature', type=float, default=1,
                        help='the temperature parameter for contrastive loss')
    parser.add_argument('--queue_size', type=int, default=1, help='size of model queue')
    parser.add_argument('--mu', type=float, default=0.1, help='the mu parameter for Contrastive loss') #0.5
    parser.add_argument('--mi_coeff', type=float, default=1, help='the parameter for MI')
    parser.add_argument('--fold', type=int, default=5, help='training which fold')
    parser.add_argument('--nclass', type=int, default=2, help='num of classes')

    parser.add_argument('--random_seed', type=int, default=999, help='random seed')

    opt = parser.parse_args()
    return opt

def seed_everything(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    os.environ['PYTHONHASHSEED'] = str(random_seed)
    random.seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)


if __name__ == "__main__":
    
    # print("Hello, World!")
    opt = parse_args()

    # random_seed = 1
    seed_everything(opt.random_seed)

    # print = functools.partial(print, flush=True)
    output_path = f"/home/ziyuzhou/nas_ziyu/project_code/code_repo_others/yipuzhang_fed_learning/new_version/BrainFed/output/bsnip_random_seed_{opt.random_seed}"

    rmdir_if_exists(output_path)
    mkdir_if_not_exist(output_path)
    mkdir_if_not_exist(f'{output_path}/best')

    sys.stdout = Logger(f"{output_path}/log.txt")  # 修改参数来确定是覆盖写还是追加写


    device=torch.device("cuda:1")                               # 定义训练设备

    #define the site information
    # SITE = ["Philips","Siemens","GE"]                         # TR=3  3  3
    # n_sub = [173,288,383]                                     # 各站点被试人数
    # n_time = [187,200,190]                                    # 各站点采样时间点
    # seq_len = [20,20,20]                                      # 滑窗大小取20-100


    SITE = ["NYU", "UCLA_1" ,"UM_1", "USM"]
    n_sub = [167, 63, 88, 52]                                   # 各站点被试人数
    n_time = [176, 116, 296, 236]                               # 各站点采样时间点
    seq_len = [20, 20, 20, 20]                                  # 滑窗大小

              


    # folder = os.getcwd()                                      # 获得当前的路径
    data_path = f'/media/nas_shared/datasets/ABIDE/fc_dr_zhang_fed_learning'
    model_root = '/home/ziyuzhou/nas_ziyu/project_code/code_repo_others/yipuzhang_fed_learning/new_version/BrainFed/models' #模型保存路径

    print(f'Random seed is {opt.random_seed}')
    

for k in range(opt.fold):
    # Each loop is a fold
    train_fold(SITE, k, n_sub, n_time, seq_len, data_path, model_root, opt, device, output_path)