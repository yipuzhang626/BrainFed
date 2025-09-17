import numpy as np
import torch
import os
import copy
import matplotlib.pyplot as plt
from model_BrainFed import OurModel
import argparse
from BrainFed_test import test
from collections import deque
from torch_geometric.data import DataLoader
from MyOwnDataset import MyOwnDataset
from Cross_validation import train_test_split
import warnings
warnings.filterwarnings("ignore")
import sys
import shutil
import random
from logger import Logger
# import functools
# print = functools.partial(print, flush=True)

def mkdir_if_not_exist(path):
    if not os.path.exists(path):
        os.makedirs(path)

def rmdir_if_exists(path):
    if os.path.exists(path) and os.path.isdir(path):
        shutil.rmtree(path)

def seed_everything(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    os.environ['PYTHONHASHSEED'] = str(random_seed)
    random.seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)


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
parser.add_argument('--seed', type=int, default=999, help='random seed')
parser.add_argument('--gpuid', type=int, default=0, help='index of gpu to use')
parser.add_argument('--batch_size_base', type=int, default=6, help='index of gpu to use')
opt = parser.parse_args()

seed = opt.seed
seed_everything(seed)

output_path = f'/home/ziyuzhou/nas_ziyu/project_code/code_repo_others/fed_learning/yipuzhang_fed_learning/new_version/BrainFed/output/adapted_BSNIP_MCIC_{seed}_lr_{opt.lr}'
rmdir_if_exists(output_path)        # 删除旧的输出文件夹
mkdir_if_not_exist(output_path)     # 创建新的输出文件夹

sys.stdout = Logger(f'{output_path}/log.txt')  # 修改参数来确定是覆盖写还是追加写

device=torch.device(f"cuda:{opt.gpuid}")       # 定义训练设备

#define the site information
# SITE = ["Philips","Siemens","GE"] #TR=3  3  3
# n_sub = [173,288,383] ### 各站点被试人数
# n_time = [187,200,190] ### 各站点采样时间点
# seq_len = [20,20,20] ###滑窗大小取20-100

# SITE = ["NYU", "UCLA_1" ,"UM_1", "USM"]
# n_sub = [167, 63, 88, 52]                                     # 各站点被试人数
# n_time = [176, 116, 296, 236]                                 # 各站点采样时间点
# seq_len = [20, 20, 20, 20]                                    # 滑窗大小
# dataset_path = '/media/nas_shared/datasets/ABIDE/fc_dr_zhang_fed_learning'

# SITE = ["Baltimore", "Boston" ,"Chicago", "Dallas", "Detroit_204", "Detroit_210", "Hartford"]
# n_sub = [117, 14, 84, 83, 31, 14, 99]                           # 各站点被试人数
# n_time = [134, 100, 204, 204, 204, 210, 204]                    # 各站点采样时间点
# seq_len = [20, 20, 20, 20, 20, 20, 20]                          # 滑窗大小
# dataset_path = '/home/ziyuzhou/nas_ziyu/my_datasets/bsnip/fmri_sliding_window_fed_learning'
# name = 'BSNIP'


SITE = ["Baltimore" ,"Chicago", "Dallas", "Hartford", "MCIC"]
n_sub = [117, 84, 83, 99, 208]                                  # 各站点被试人数
n_time = [134, 204, 204, 204, 96]                               # 各站点采样时间点
seq_len = [20, 20, 20, 20, 20]                                  # 滑窗大小
dataset_path = '/home/ziyuzhou/nas_ziyu/my_datasets/bsnip/fmri_sliding_window_fed_learning'
name = 'BSNIP'

num_sites = len(SITE)                                           # 站点数目

# folder = os.getcwd() #获得当前的路径
# model_root = folder + '/' + 'models' #模型保存路径
model_root = '/home/ziyuzhou/nas_ziyu/project_code/code_repo_others/fed_learning/yipuzhang_fed_learning/new_version/BrainFed/models'



# batch_size_base = 16 #基础batch_size
# batch_size_base = 6 #基础batch_size
batch_size_base = opt.batch_size_base #基础batch_size


# 损失函数
loss_class = torch.nn.CrossEntropyLoss()
loss_domain = torch.nn.CrossEntropyLoss()

loss_class = loss_class.to(device)
loss_domain = loss_domain.to(device)


# 训练 

n_epoch = opt.maxepoch
eps = opt.ep

cuda = True

c = opt.fold



for k in range(c):

    len_train_dataset,train_loader,test_loader = [],[],[]
    n_patches = [] #补丁数量
    ###################### 三站点数据加载 ######################
    for i in range(num_sites):
        site = SITE[i]
        path = f'{dataset_path}/{site}'

        n = n_time[i] - seq_len[i] + 1
        n_patches.append(n)
        dataset = MyOwnDataset(path,name)
        dataset.data.y = dataset.data.y.squeeze()
        dataset.data.x[dataset.data.x == float('inf')] = 0
        
        train_index,test_index = train_test_split(n_sub[i],c,k,n)
        train_dataset = dataset[torch.from_numpy(train_index).long()]
        test_dataset = dataset[torch.from_numpy(test_index).long()]
        
        len_train_dataset.append(len(train_dataset))
        train_loader.append(DataLoader(train_dataset,batch_size=n_patches[i]*int((len_train_dataset[i]/(batch_size_base*n_patches[i]))), shuffle=False, drop_last=True))
        test_loader.append(DataLoader(test_dataset, batch_size=n, shuffle=False))

    ###################### 构建模型 ######################
    lr = opt.lr #学习率
    weight_decay = opt.weight_decay

    #模型
    my_net = []
    trainers = []
    err_label = []
    err_domain = []
    err_contrastive = []
    err_mi = []
    total_loss = []
    model_queue = []
    queue_size = opt.queue_size
    for i in range(num_sites-1):
        net0 = OurModel(
                        num_classes = opt.nclass,    #要分类的类别数
                        dim = 256,          #线性变换 `nn.Linear(..., dim)` 后输出张量的最后维数
                        depth = opt.depth,          #Transfomer块数
                        heads = opt.heads,          #多头注意层中的头数
                        mlp_dim = 128,      #MLP（前馈）层的维度
                        pool = 'mean',       #选择池化方式 'cls'(cls token) or 'mean'(mean pooling)
                        dim_head = 32,    #多头自注意力机制中每个头的特征维度,默认为64
                        dropout = 0.1,      #dropout率,默认为 0 
                        emb_dropout = 0.1   #嵌入时的dropout率,默认为 0
                        ).to(device)
        trainer0 = torch.optim.Adam(net0.parameters(),lr=lr,weight_decay=weight_decay)
        err_label0 = []
        err_domain0 = []
        err_contrastive0 = []
        err_mi0 = []
        loss0 = []
        model_queue0 = deque(maxlen=queue_size)

        my_net.append(net0)
        trainers.append(trainer0)
        err_label.append(err_label0)
        err_domain.append(err_domain0)
        err_contrastive.append(err_contrastive0)
        err_mi.append(err_mi0)
        total_loss.append(loss0)
        model_queue.append(model_queue0)

    model = OurModel(num_classes = opt.nclass,dim = 256,depth = opt.depth,heads = opt.heads,mlp_dim = 128,
                     pool = 'mean',dim_head = 32,dropout = 0.1,emb_dropout = 0.1   
                     ).to(device) 
    
    # 定义模型队列
    model_queue_global = deque(maxlen=1)
    ###############将初始化的全局模型参数传递给各个本地模型###############
    with torch.no_grad(): 
        for key in model.state_dict().keys():
            for s in range(num_sites-1):
                my_net[s].state_dict()[key].data.copy_(model.state_dict()[key])


    train_acc = []
    test_acc = []
    for i in range(num_sites):
        train_acc0 = []
        test_acc0 = []

        train_acc.append(train_acc0)
        test_acc.append(test_acc0)



    flag = True #模型收敛标志

    criterion = torch.nn.CrossEntropyLoss().to(device) #定义分类损失函数
    #grad_magnitudes = [] #保存监控的梯度大小

    num = 1 #记录训练轮次  
    best_acc = 0 #记录最佳acc及轮次
    best_epoch = 0         
    for epoch in range(n_epoch): # 共扫 n_epoch 遍

        print('训练轮次:',num,' 学习率：',lr)
        '''
        ####warm-up学习率衰减方法
        if num % 5 == 0:
            #学习率预热(warm_up)
            if num <= 20:
                lr = lr*2.5  
            if 20 < num <= 40:
                lr = lr
            #学习率衰减
            if 60 >= num > 40:
                lr = lr*0.7
            if 90 >= num > 60:
                lr = lr*0.9    
            if num > 90:
                lr = lr
        '''

        ####固定步长衰减方法
        if num % 5 == 0:
            if num <= 20:
                lr = lr*0.7  
            if 100 >= num > 20:
                lr = lr*0.95
            if num > 100:
                lr = lr

        q = 0 #定义当前站点  
        for j in range(num_sites-1):
            len_dataloader = min(len(train_loader[num_sites-1]), len(train_loader[j]))

            # 优化算法    
            trainers[q] = torch.optim.Adam(my_net[q].parameters(),lr=lr,weight_decay=weight_decay)

            s_train_loader = iter(train_loader[num_sites-1])
            t_train_loader = iter(train_loader[j])      

            err_s_label_acc,err_s_domain_acc,err_t_label_acc,err_t_domain_acc = 0,0,0,0
            err_contrastive_source_acc,err_contrastive_target_acc = 0,0
            err_s_mi_acc, err_t_mi_acc = 0,0
            n_s_total,n_t_total = 0,0

            num_dataloader = 0

            while num_dataloader < len_dataloader:

                p = float(num_dataloader + epoch * len_dataloader) / (0.5*n_epoch) / len_dataloader 
                alpha = min(2. / (1. + np.exp(-10 * p)) - 1 , 1)      
                
                #####################################  使用源数据训练模型 #####################################
                data_source = next(s_train_loader)
                s_feature, s_label = data_source.x,data_source.y
                
                input_data = torch.FloatTensor()  
                s_domain_label = torch.zeros(len(s_label))         #全零                         
                s_domain_label = s_domain_label.long()


                if cuda:
                    s_feature = s_feature.to(device)
                    s_label = s_label.to(device)
                    input_data = input_data.to(device)
                    s_domain_label = s_domain_label.to(device)

                ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
                # 计算新的张量的大小
                s_new_size_label = s_label.size(0) // n_patches[num_sites-1]
                # 初始化新的张量
                s_new_tensor_label = torch.zeros(s_new_size_label, 1).to(device)
                # 从原始张量中每n个值中提取第一个值
                for i in range(s_new_size_label):
                    s_new_tensor_label[i] = s_label[i*n_patches[num_sites-1]]

                # 计算新的张量的大小
                s_new_size_domain = s_domain_label.size(0) // n_patches[num_sites-1]
                # 初始化新的张量
                s_new_tensor_domain = torch.zeros(s_new_size_domain, 1).to(device)
                # 从原始张量中每n个值中提取第一个值
                for i in range(s_new_size_domain):
                    s_new_tensor_domain[i] = s_domain_label[i*n_patches[num_sites-1]]
                ########


                batch_size_s = len(s_new_tensor_label)     
                n_s_total = n_s_total + batch_size_s


                input_data_source = input_data.resize_as_(s_feature).copy_(s_feature)                             

                class_output, domain_output,features_source,feature_s_di,feature_s_ds,joint_s,marginal_s,_ = my_net[q](input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),num,n_patches[num_sites-1],alpha=alpha)
                err_s_label = loss_class(class_output, s_new_tensor_label.to(torch.int64).squeeze().to(device))                       #标签分类损失
                err_s_domain = loss_domain(domain_output, s_new_tensor_domain.to(torch.int64).squeeze().to(device))                  #域分类损失
                
                err_s_mi = abs(torch.mean(joint_s) - torch.log(torch.mean(torch.exp(marginal_s)))) #互信息损失
                #################################### 使用目标数据训练模型 ####################################
                data_target = next(t_train_loader)
                t_feature, t_label = data_target.x,data_target.y   
                
                input_data = torch.FloatTensor()  
                t_domain_label = torch.ones(len(t_label))          #全1
                t_domain_label = t_domain_label.long()


                if cuda:
                    t_feature = t_feature.to(device)
                    t_label = t_label.to(device)
                    input_data = input_data.to(device)
                    t_domain_label = t_domain_label.to(device)

                ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
                # 计算新的张量的大小
                t_new_size_label = t_label.size(0) // n_patches[q]
                # 初始化新的张量
                t_new_tensor_label = torch.zeros(t_new_size_label, 1).to(device)
                # 从原始张量中每n个值中提取第一个值
                for i in range(t_new_size_label):
                    t_new_tensor_label[i] = t_label[i*n_patches[q]]

                # 计算新的张量的大小
                t_new_size_domain = t_domain_label.size(0) // n_patches[q]
                # 初始化新的张量
                t_new_tensor_domain = torch.zeros(t_new_size_domain, 1).to(device)
                # 从原始张量中每n个值中提取第一个值
                for i in range(t_new_size_domain):
                    t_new_tensor_domain[i] = t_domain_label[i*n_patches[q]]
                ########

                batch_size_t = len(t_new_tensor_label) #其实和源域是同一个size
                n_t_total = n_t_total + batch_size_t

                input_data_target = input_data.resize_as_(t_feature).copy_(t_feature)   
                class_output, domain_output,features_target,feature_t_di,feature_t_ds,joint_t,marginal_t,_ = my_net[q](input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),num,n_patches[q],alpha=alpha)

                err_t_domain = loss_domain(domain_output, t_new_tensor_domain.to(torch.int64).squeeze().to(device))  

                err_t_mi = abs(torch.mean(joint_t) - torch.log(torch.mean(torch.exp(marginal_t))))

                err_1 = err_s_label + (1-alpha) * (err_t_domain + err_s_domain) 
                err_2 = 0.5 * (err_s_mi + err_t_mi) * opt.mi_coeff

                if epoch == 0:
                    err = err_1 + err_2
                if epoch >= 1:
                    # 加载保存的模型参数到新的模型实例
                    net_glob = OurModel(num_classes = opt.nclass,dim = 256,depth = opt.depth,heads = opt.heads,mlp_dim = 128,
                                     pool = 'mean',dim_head = 32,dropout = 0.1,emb_dropout = 0.1   
                                     ).to(device)
                    net_glob.load_state_dict(model_queue_global[0])
                    for param in net_glob.parameters():
                            param.requires_grad = False
                    with torch.no_grad():
                        _,_,_,features_source_glob,_,_,_,_ = net_glob(input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),num,n_patches[num_sites-1], alpha=alpha)
                        _,_,_,features_target_glob,_,_,_,_ = net_glob(input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),num,n_patches[q], alpha=alpha)

                    posi_source = torch.einsum('nc,nc->n', [feature_s_di, features_source_glob]).unsqueeze(-1)
                    logits_source = posi_source.reshape(-1, 1)
                    posi_target = torch.einsum('nc,nc->n', [feature_t_di, features_target_glob]).unsqueeze(-1)
                    logits_target = posi_target.reshape(-1, 1)
                    #########提取之前队列模型的所有负样本########
                    for model_state_dict in model_queue[q]:
                        negative_model = OurModel(num_classes = opt.nclass,dim = 256,depth = opt.depth,heads = opt.heads,mlp_dim = 128,
                                         pool = 'mean',dim_head = 32,dropout = 0.1,emb_dropout = 0.1   
                                         ).to(device)
                        negative_model.load_state_dict(model_state_dict)
                        for param in negative_model.parameters():
                                param.requires_grad = False
                        with torch.no_grad():
                            _,_,_, features_source_prev,_,_,_,_ = negative_model(input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),num,n_patches[num_sites-1], alpha=alpha)
                            _,_,_, features_target_prev,_,_,_,_ = negative_model(input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),num,n_patches[q], alpha=alpha) 

                        nega_source = torch.einsum('nc,nc->n', [feature_s_di, features_source_prev]).unsqueeze(-1)
                        nega_target = torch.einsum('nc,nc->n', [feature_t_di, features_target_prev]).unsqueeze(-1)
                        logits_source = torch.cat((logits_source, nega_source.reshape(-1, 1)),dim=1)
                        logits_target = torch.cat((logits_target, nega_target.reshape(-1, 1)),dim=1)
   
                    ############源域对比损失############   
                    logits_source /= opt.temperature
                    #print(logits_source.shape)
                    labels_source = torch.zeros(features_source.size(0)).to(device).long()
                    err_contrastive_source = opt.mu * criterion(logits_source, labels_source)

                    ############目标域对比损失############ 
                    logits_target /= opt.temperature
                    labels_target = torch.zeros(features_target.size(0)).to(device).long()
                    err_contrastive_target = opt.mu * criterion(logits_target, labels_target)

                    err_3 = err_contrastive_source + err_contrastive_target
                    err = err_1 + err_2 + err_3

                trainers[q].zero_grad()
                err.backward()                                                           #误差反传
                trainers[q].step()

                num_dataloader = num_dataloader + 1


                if epoch == 0:
                    err_contrastive_source,err_contrastive_target = 0,0
                err_s_label_acc = err_s_label_acc + err_s_label * batch_size_s
                err_s_domain_acc = err_s_domain_acc + err_s_domain * batch_size_s
                
                err_t_domain_acc = err_t_domain_acc + err_t_domain * batch_size_t
                err_contrastive_source_acc = err_contrastive_source_acc + err_contrastive_source * batch_size_s
                err_contrastive_target_acc = err_contrastive_target_acc + err_contrastive_target * batch_size_t
                err_s_mi_acc = err_s_mi_acc + err_s_mi * batch_size_s
                err_t_mi_acc = err_t_mi_acc + err_t_mi * batch_size_t
                
            torch.save(my_net[q], '{}/BrainTransformer_{}_{}_model_{}.pth'.format(model_root,SITE[num_sites-1],SITE[j],k))##保存模型参数
            '''
            #####检测梯度异常情况
            if q == 0:                        
                #检测每轮训练结束后指定层梯度的相对值
                test_1_layer_grad = my_net[q].vit.JCGNN.conv1.lin.weight.grad.abs().mean()
                test_2_layer_grad = my_net[q].vit.JCGNN.conv2.lin.weight.grad.abs().mean()
                test_3_layer_grad = my_net[q].vit.JCGNN.conv3.lin.weight.grad.abs().mean()
                test_4_layer_grad = my_net[q].vit.JCGNN.conv4.lin.weight.grad.abs().mean()
                grad_magnitudes.append((test_1_layer_grad.item(),test_2_layer_grad.item()
                                        ,test_3_layer_grad.item(),test_4_layer_grad.item()))
             '''  
            # 保存模型状态字典到队列
            model_queue[q].append(copy.deepcopy(my_net[q].state_dict()))
            if len(model_queue[q]) > queue_size:
                   model_queue[q].popleft()

            err_domain_ls = err_s_domain_acc / n_s_total + err_t_domain_acc / n_t_total 
            err_domain[q].append(err_domain_ls.cpu().detach().numpy().tolist())

            err_label_ls = err_s_label_acc / n_s_total
            err_label[q].append(err_label_ls.cpu().detach().numpy().tolist())

            err_contrastive_ls = err_contrastive_source_acc / n_s_total + err_contrastive_target_acc / n_t_total
            err_contrastive[q].append(torch.tensor(err_contrastive_ls).cpu().detach().numpy().tolist())

            err_mi_ls = err_s_mi_acc / n_s_total + err_t_mi_acc / n_t_total
            err_mi[q].append(err_mi_ls.cpu().detach().numpy().tolist())

            err_total = err_label_ls + err_domain_ls + err_contrastive_ls + err_mi_ls
            total_loss[q].append(err_total.cpu().detach().numpy().tolist())

            print("{}_总分类损失：{}".format(q,err_label_ls.item()))
            print("{}_总域分类损失：{}".format(q,err_domain_ls.item()))
            print("{}_总对比损失：{}".format(q,err_contrastive_ls))
            print("{}_总互信息损失：{}".format(q,err_mi_ls.item()))

            q = q + 1


        ####参数平均
        with torch.no_grad(): 
            for key in model.state_dict().keys():

                temp = torch.zeros_like(model.state_dict()[key])
                
                for i in range(num_sites-1):
                    temp += my_net[i].state_dict()[key] 
                temp = temp / (num_sites-1)
                model.state_dict()[key].data.copy_(temp)
                #print(model.state_dict()[key])
                for s in range(num_sites-1):
                    my_net[s].state_dict()[key].data.copy_(model.state_dict()[key])
        torch.save(model, '{}/BrainTransformer_model_{}.pth'.format(model_root,k))##保存模型参数

        # 保存全局模型状态字典到队列
        model_queue_global.append(copy.deepcopy(model.state_dict()))
        if len(model_queue_global) > 1:
               model_queue_global.popleft()

        #########################################训练集、测试集准确率#####################
        for i in range(num_sites):
            train_acc[i].append(test(True,train_loader[i],len_train_dataset[i]/n_patches[i],k,n_patches[i],num, device, model=model).cpu().detach().numpy().tolist())
            test_acc[i].append(test(False,test_loader[i],len(test_loader[i]),k,n_patches[i],num, device, model=model).cpu().detach().numpy().tolist())

        # acc1 = test_acc[0]
        # acc2 = test_acc[1]
        # acc3 = test_acc[2]
        # acc4 = test_acc[3]
        all_acc = [item[-1] for item in test_acc]
        cur_ave_acc = sum(all_acc) / len(all_acc)
        if cur_ave_acc > best_acc:
            best_acc = cur_ave_acc
            best_epoch = num
            torch.save(model, '{}/best/BrainTransformer_model_{}.pth'.format(model_root,k))##保存模型参数

        ######### loss 可视化
        # fig = plt.figure()
        # x = [x for x in range(len(total_loss[0]))]
        
        # plt.ion()                                      # 开启一个画图的窗口
        # plt.rcParams['font.sans-serif']=['SimHei']     #用来正常显示中文标签
        # plt.rcParams['axes.unicode_minus']=False       #用来正常显示负号 #有中文出现的情况，需要u'内容'
        # plt.clf()                                  # 清除之前画的图

        # ay1 = fig.add_subplot(111)# 指的是将plot界面分成1行1列(单图)，此子图占据从左到右从上到下的1位置 
        # plt.title('最佳轮次：{}，\n平均最佳acc:{:.3f}，\n{}站点acc为：{:.3f}，\n{}站点acc为：{:.3f}，\n{}站点acc为：{:.3f}'.format(best_epoch,best_acc,
        #                             SITE[0],acc1[best_epoch-1], 
        #                             SITE[1],acc2[best_epoch-1],
        #                             SITE[2],acc3[best_epoch-1],
        #                             SITE[2],acc3[best_epoch-1]))                   # 折线图标题
        # plt.xlabel('迭代轮数')                      # x轴标题
        # plt.ylabel('loss')                      # y轴标题
        # ay1.plot(x,total_loss[0],c='red',label='total_loss_0')   # c 定义颜色
        # ay1.plot(x,total_loss[1],c='blue',label='total_loss_1')   

        # ay2 = fig.add_subplot(111, sharex=ay1,frameon=False)#其本质就是添加坐标系，设置共享ax1的x轴，ax2背景透明 
        # ay2.yaxis.tick_right()               # 开启右边的y坐标
        # ay2.yaxis.set_label_position("right")#轴标签在坐标轴上的位置
        # plt.ylabel('acc')  
        # ay2.plot(x,test_acc[0],c='yellow',label='test_acc_{}'.format(SITE[0]))
        # ay2.plot(x,test_acc[1],c='orange',label='test_acc_{}'.format(SITE[1]))
        # ay2.plot(x,test_acc[2],c='purple',label='test_acc_{}'.format(SITE[2])) 

        # fig.legend(loc='upper right',ncol=1) # 图例位置 右上,ncol 列数
        # plt.pause(0.1)# 暂停一秒





        acc_string = ''
        for i in range(len(SITE)):
            acc_string += f'{SITE[i]} acc :{test_acc[i][best_epoch-1]:.3f},'

        color_list = ['red', 'blue', 'yellow', 'orange', 'purple']

        x = [x for x in range(len(total_loss[0]))]
        title = f'Best epoch:{best_epoch}, Ave best acc:{best_acc:.3f}\n{acc_string}'
        
        # plt.ion()                                                   # 开启一个画图的窗口
        # plt.rcParams['font.sans-serif']=['SimHei']                  # 用来正常显示中文标签
        # plt.rcParams['axes.unicode_minus']=False                    # 用来正常显示负号 #有中文出现的情况，需要u'内容'
        plt.clf()                                                   # 清除之前画的图
        fig = plt.figure()

        ay1 = fig.add_subplot(111)                                  # 指的是将plot界面分成1行1列(单图)，此子图占据从左到右从上到下的1位置
        
        plt.title(title)                                            # 折线图标题
        plt.xlabel('iterations')                                    # x轴标题
        plt.ylabel('loss')                                          # y轴标题
        for i in range(len(SITE)-1):
            ay1.plot(x, total_loss[i], c=color_list[i], label=f'total_loss_{i}')      # c 定义颜色
        fig.legend(loc='lower right',ncol=1)                        # 图例位置 右上, ncol 列数
        fig.savefig(f'{output_path}/fig_loss.png', dpi=300)         # save the figure to file

        plt.clf()                                                   # 清除之前画的图
        fig = plt.figure()

        ay2 = fig.add_subplot(111)                                  # 其本质就是添加坐标系，设置共享ax1的x轴，ax2背景透明 
        # ay2.yaxis.tick_right()                                    # 开启右边的y坐标
        # ay2.yaxis.set_label_position("right")                     # 轴标签在坐标轴上的位置
        plt.title(title)
        plt.xlabel('iterations')                                    # x轴标题
        plt.ylabel('acc')
        for i in range(len(SITE)):
            ay2.plot(x, test_acc[i], c=color_list[i], label=f'test_acc_{SITE[i]}')
        fig.legend(loc='lower right',ncol=1)                        # 图例位置 右上, ncol 列数
        # plt.pause(0.1)                                            # 暂停一秒


        fig.savefig(f'{output_path}/fig_acc.png', dpi=300)          # save the figure to file



        
        print(f'Total loss: {[loss[-1] for loss in total_loss]}')
        print(f'Test acc: {[acc[-1] for acc in test_acc]}')

        num = num + 1 #训练轮次计数

        print_str_best_site_acc = f'Best epoch: {best_epoch}, best ave acc:{best_acc}'
        print_str_each_site_acc = [f'{SITE[i]}站点acc为: {acc[best_epoch-1]}' for i, acc in enumerate(test_acc)]
        print_str_each_site_acc = ', '.join(print_str_each_site_acc)

        # "{}站点acc为：{}，{}站点acc为：{}，{}站点acc为：{}".format(
        #                    SITE[0],acc1[best_epoch-1], 
        #                    SITE[1],acc2[best_epoch-1],
        #                    SITE[2],acc3[best_epoch-1])

        if 0.6*n_epoch < epoch < n_epoch-1 :
            for i in range(num_sites-1):
                loss = total_loss[i]
                acc = test_acc[i]
                if abs((loss[-1]-loss[-2])/loss[-2])<eps*10:
                    if i == 1:
                        flag = False
                        print("未达最大轮数,收敛")
                        print(print_str_best_site_acc)
                        print(print_str_each_site_acc)
                else:
                    break

        if 100 < epoch < n_epoch-1 :
            for i in range(num_sites-1):
                loss = total_loss[i]
                if abs((loss[-1]-loss[-2])/loss[-2])<eps:
                    if i == 1:
                        flag = False
                        print("未达最大轮数,已收敛")
                        print(print_str_best_site_acc)
                        print(print_str_each_site_acc)
                else:
                    break

        if epoch >= n_epoch-1:
            flag = False
            print("已达最大轮数")
            print(print_str_best_site_acc)
            print(print_str_each_site_acc)

        if flag == False:
            break
