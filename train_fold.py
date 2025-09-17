# import numpy as np
import torch
# import os
# import copy
import matplotlib.pyplot as plt
from model_BrainFed import OurModel
# import argparse
# from BrainFed_test import test
from collections import deque
from torch_geometric.data import DataLoader
from MyOwnDataset import MyOwnDataset
from Cross_validation import train_test_split
import warnings
warnings.filterwarnings("ignore")

from train_epoch import train_epoch

def train_fold(SITE, k, n_sub, n_time, seq_len, data_path, model_root, opt, device, output_path):


    # 训练

    # name = 'ADNI'
    name = 'ABIDE'

    len_train_dataset, train_loader, test_loader = [],[],[]
    n_patches = [] #补丁数量

    ###################### 三站点数据加载 ######################
    for i in range(len(SITE)):
        site = SITE[i]
        site_data_path = f'{data_path}/{site}'

        n = n_time[i] - seq_len[i] + 1
        n_patches.append(n)
        dataset = MyOwnDataset(site_data_path, name)
        dataset.data.y = dataset.data.y.squeeze()
        dataset.data.x[dataset.data.x == float('inf')] = 0
        
        train_index,test_index = train_test_split(n_sub[i], opt.fold, k, n)
        train_dataset = dataset[torch.from_numpy(train_index).long()]
        test_dataset = dataset[torch.from_numpy(test_index).long()]
        
        len_train_dataset.append(len(train_dataset))
        train_loader.append(DataLoader(train_dataset, batch_size=n_patches[i]*int((len_train_dataset[i]/(8*n_patches[i]))), shuffle=False, drop_last=True))
        test_loader.append(DataLoader(test_dataset, batch_size=n, shuffle=False))

    ###################### 构建模型 ######################
    # lr = opt.lr #学习率
    # weight_decay = opt.weight_decay
    #模型


    my_net = []
    trainers = []

    # 模型各部分的loss
    err_label = []
    err_domain = []
    err_contrastive = []
    err_mi = []
    total_loss = []

    # 定义模型队列
    model_queue = []

    for i in range(len(SITE)-1):
        net = OurModel(num_classes=opt.nclass, dim=256, depth=opt.depth, heads=opt.heads, mlp_dim=128,
                     pool='mean', dim_head=32, dropout=0.1, emb_dropout=0.1).to(device)
        my_net.append(net)
        trainers.append(torch.optim.Adam(net.parameters(), lr=opt.lr, weight_decay=opt.weight_decay))
        err_label.append(list())
        err_domain.append(list())
        err_contrastive.append(list())
        err_mi.append(list())
        total_loss.append(list())
        model_queue.append(deque(maxlen=opt.queue_size))

    model_queue_global = deque(maxlen=1)

    model = OurModel(num_classes=opt.nclass, dim=256, depth=opt.depth, heads=opt.heads, mlp_dim=128,
                    pool='mean', dim_head=32, dropout=0.1, emb_dropout=0.1).to(device)
    ############### 将初始化的全局模型参数传递给各个本地模型 ###############
    with torch.no_grad(): 
        for key in model.state_dict().keys():
            for s in range(len(SITE)-1):
                my_net[s].state_dict()[key].data.copy_(model.state_dict()[key])

    #####定义三个站点的训练集准确率和测试集准确率
    train_acc = []
    test_acc = []
    for i in range(len(SITE)):
        train_acc.append(list())
        test_acc.append(list())

    # 损失函数
    criterions = dict()
    criterions['loss_class'] = torch.nn.CrossEntropyLoss()
    criterions['loss_domain'] = torch.nn.CrossEntropyLoss()
    criterions['cross_entropy'] = torch.nn.CrossEntropyLoss()

    best_acc = 0 #记录最佳acc及轮次
    best_epoch = 0
    flag = True #模型收敛标志
    for epoch in range(opt.maxepoch): # 共扫 n_epoch 遍
        if flag:
            print(f'Fold {k} Epoch {epoch}')
            flag, best_acc, best_epoch = train_epoch(criterions, train_loader, trainers, my_net, epoch, n_patches, model_queue_global, model_queue, err_domain, err_label, err_contrastive, err_mi, total_loss, model, train_acc, len_train_dataset, test_acc, test_loader, device, opt, model_root, k, SITE, best_acc, best_epoch, output_path)
