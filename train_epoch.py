import numpy as np
import torch
# import os
import copy
import matplotlib.pyplot as plt
# from model_BrainFed import OurModel
# import argparse
from BrainFed_test import test
# from collections import deque
# from torch_geometric.data import DataLoader
# from MyOwnDataset import MyOwnDataset
# from Cross_validation import train_test_split
import warnings
warnings.filterwarnings("ignore")


from calc_err import calc_err1_err2_components, calc_err3

def train_epoch(criterions, train_loader, trainers, my_net, epoch, n_patches, model_queue_global, model_queue, err_domain, err_label, err_contrastive, err_mi, total_loss, model, train_acc, len_train_dataset, test_acc, test_loader, device, opt, model_root, k, SITE, best_acc, best_epoch, output_path):

    queue_size = opt.queue_size
    n_epoch = opt.maxepoch
    eps = opt.ep
    mi_coeff = opt.mi_coeff
    lr = opt.lr
    weight_decay = opt.weight_decay

    print()
    print('---------------------------')
    print('训练轮次:',epoch,' 学习率：',lr)
    '''
    ####warm-up学习率衰减方法
    if epoch % 5 == 0:
        #学习率预热(warm_up)
        if epoch <= 20:
            lr = lr*2.5  
        if 20 < epoch <= 40:
            lr = lr
        #学习率衰减
        if 60 >= epoch > 40:
            lr = lr*0.7
        if 90 >= epoch > 60:
            lr = lr*0.9    
        if epoch > 90:
            lr = lr
    '''

    ####固定步长衰减方法
    # if epoch % 5 == 0:
    #     if epoch <= 20:
    #         lr = lr*0.7  
    #     if 100 >= epoch > 20:
    #         lr = lr*0.95
    #     if epoch > 100:
    #         lr = lr


    # cur_site_index = 0 #定义当前站点  
    for cur_site_index in range(len(SITE)-1):
        len_dataloader = min(len(train_loader[-1]), len(train_loader[cur_site_index]))

        # 优化算法    
        trainers[cur_site_index] = torch.optim.Adam(my_net[cur_site_index].parameters(), lr=lr, weight_decay=weight_decay)

        s_train_loader = iter(train_loader[-1])
        t_train_loader = iter(train_loader[cur_site_index])      

        err_s_label_acc, err_s_domain_acc, err_t_label_acc, err_t_domain_acc = 0, 0, 0, 0
        err_contrastive_source_acc, err_contrastive_target_acc = 0, 0
        err_s_mi_acc, err_t_mi_acc = 0, 0
        n_s_total, n_t_total = 0, 0

        num_dataloader = 0

        while num_dataloader < len_dataloader:

            p = float(num_dataloader + epoch * len_dataloader) / (0.5*n_epoch) / len_dataloader 
            alpha = min(2. / (1. + np.exp(-10 * p)) - 1 , 1)      
            
            ##################################### 使用源数据计算loss #####################################
            data_source = next(s_train_loader)
            # batch_size_s = len(data_source.y) // n_patches[-1]
            # n_s_total = n_s_total + batch_size_s

            # [input_data_source, feature_s_di, features_source], [err_s_label, err_s_domain, err_s_mi] = calc_err1_err2_components(data_source, 'source', device, n_patches, my_net, cur_site_index, epoch, alpha, criterions)
            
            
            
            s_feature, s_label = data_source.x,data_source.y
                
            input_data = torch.FloatTensor()  
            s_domain_label = torch.zeros(len(s_label))         #全零                         
            s_domain_label = s_domain_label.long()


            # if cuda:
            s_feature = s_feature.cuda()
            s_label = s_label.cuda()
            input_data = input_data.cuda()
            s_domain_label = s_domain_label.cuda()

            ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
            # 计算新的张量的大小
            s_new_size_label = s_label.size(0) // n_patches[3]
            # 初始化新的张量
            s_new_tensor_label = torch.zeros(s_new_size_label, 1).to(device)
            # 从原始张量中每n个值中提取第一个值
            for i in range(s_new_size_label):
                s_new_tensor_label[i] = s_label[i*n_patches[3]]

            # 计算新的张量的大小
            s_new_size_domain = s_domain_label.size(0) // n_patches[3]
            # 初始化新的张量
            s_new_tensor_domain = torch.zeros(s_new_size_domain, 1).to(device)
            # 从原始张量中每n个值中提取第一个值
            for i in range(s_new_size_domain):
                s_new_tensor_domain[i] = s_domain_label[i*n_patches[3]]
            ########


            batch_size_s = len(s_new_tensor_label)     
            n_s_total = n_s_total + batch_size_s


            input_data_source = input_data.resize_as_(s_feature).copy_(s_feature)                             

            class_output, domain_output,features_source,feature_s_di,feature_s_ds,joint_s,marginal_s,_ = my_net[cur_site_index](input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),epoch,n_patches[3],alpha=alpha)
            err_s_label = criterions['loss_class'](class_output, s_new_tensor_label.to(torch.int64).squeeze().to(device))                       #标签分类损失
            err_s_domain = criterions['loss_domain'](domain_output, s_new_tensor_domain.to(torch.int64).squeeze().to(device))                  #域分类损失
            
            err_s_mi = abs(torch.mean(joint_s) - torch.log(torch.mean(torch.exp(marginal_s)))) #互信息损失
            ##################################### 使用目标数据计算loss #####################################
            data_target = next(t_train_loader)
            # batch_size_t = len(data_target.y) // n_patches[cur_site_index]
            # n_t_total = n_t_total + batch_size_t

            # [input_data_target, feature_t_di, features_target], [err_t_domain, err_t_mi] = calc_err1_err2_components(data_target, 'target', device, n_patches, my_net, cur_site_index, epoch, alpha, criterions)
            
            t_feature, t_label = data_target.x,data_target.y   
                
            input_data = torch.FloatTensor()  
            t_domain_label = torch.ones(len(t_label))          #全1
            t_domain_label = t_domain_label.long()


            # if cuda:
            t_feature = t_feature.cuda()
            t_label = t_label.cuda()
            input_data = input_data.cuda()
            t_domain_label = t_domain_label.cuda()

            ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
            # 计算新的张量的大小
            t_new_size_label = t_label.size(0) // n_patches[cur_site_index]
            # 初始化新的张量
            t_new_tensor_label = torch.zeros(t_new_size_label, 1).to(device)
            # 从原始张量中每n个值中提取第一个值
            for i in range(t_new_size_label):
                t_new_tensor_label[i] = t_label[i*n_patches[cur_site_index]]

            # 计算新的张量的大小
            t_new_size_domain = t_domain_label.size(0) // n_patches[cur_site_index]
            # 初始化新的张量
            t_new_tensor_domain = torch.zeros(t_new_size_domain, 1).to(device)
            # 从原始张量中每n个值中提取第一个值
            for i in range(t_new_size_domain):
                t_new_tensor_domain[i] = t_domain_label[i*n_patches[cur_site_index]]
            ########

            batch_size_t = len(t_new_tensor_label) #其实和源域是同一个size
            n_t_total = n_t_total + batch_size_t

            input_data_target = input_data.resize_as_(t_feature).copy_(t_feature)   
            class_output, domain_output,features_target,feature_t_di,feature_t_ds,joint_t,marginal_t,_ = my_net[cur_site_index](input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),epoch,n_patches[cur_site_index],alpha=alpha)

            err_t_domain = criterions['loss_domain'](domain_output, t_new_tensor_domain.to(torch.int64).squeeze().to(device))  

            err_t_mi = abs(torch.mean(joint_t) - torch.log(torch.mean(torch.exp(marginal_t))))

            ######################################## 计算最终err ########################################
            err_1 = err_s_label + (1-alpha) * (err_t_domain + err_s_domain) 
            err_2 = 0.5 * (err_s_mi + err_t_mi) * mi_coeff

            if epoch == 0:
                err = err_1 + err_2
            if epoch >= 1:
                err_contrastive_source, err_contrastive_target, err_3 = calc_err3(opt, device, model_queue, model_queue_global, input_data_source, input_data_target, data_source, data_target, feature_s_di, feature_t_di, features_source, features_target, criterions, epoch, n_patches, alpha, cur_site_index)
                err = err_1 + err_2 + err_3

            ######################################## 更新模型参数 ########################################
            trainers[cur_site_index].zero_grad()
            err.backward()                                                           #误差反传
            trainers[cur_site_index].step()

            num_dataloader = num_dataloader + 1


            if epoch == 0:
                err_contrastive_source, err_contrastive_target = 0, 0

            err_s_label_acc = err_s_label_acc + err_s_label * batch_size_s
            err_s_domain_acc = err_s_domain_acc + err_s_domain * batch_size_s
            
            err_t_domain_acc = err_t_domain_acc + err_t_domain * batch_size_t

            err_contrastive_source_acc = err_contrastive_source_acc + err_contrastive_source * batch_size_s
            err_contrastive_target_acc = err_contrastive_target_acc + err_contrastive_target * batch_size_t
            err_s_mi_acc = err_s_mi_acc + err_s_mi * batch_size_s
            err_t_mi_acc = err_t_mi_acc + err_t_mi * batch_size_t
            

        ##保存模型参数
        torch.save(my_net[cur_site_index], f'{model_root}/BrainTransformer_{SITE[-1]}_{SITE[cur_site_index]}_model_{k}.pth')
        '''
        #####检测梯度异常情况
        if cur_site_index == 0:                        
            #检测每轮训练结束后指定层梯度的相对值
            test_1_layer_grad = my_net[cur_site_index].vit.JCGNN.conv1.lin.weight.grad.abs().mean()
            test_2_layer_grad = my_net[cur_site_index].vit.JCGNN.conv2.lin.weight.grad.abs().mean()
            test_3_layer_grad = my_net[cur_site_index].vit.JCGNN.conv3.lin.weight.grad.abs().mean()
            test_4_layer_grad = my_net[cur_site_index].vit.JCGNN.conv4.lin.weight.grad.abs().mean()
            grad_magnitudes.append((test_1_layer_grad.item(),test_2_layer_grad.item()
                                    ,test_3_layer_grad.item(),test_4_layer_grad.item()))
            '''  
        # 保存当前站点模型
        model_queue[cur_site_index].append(copy.deepcopy(my_net[cur_site_index].state_dict()))
        if len(model_queue[cur_site_index]) > queue_size:
                model_queue[cur_site_index].popleft()

        # 统计当前站点acc loss
        err_domain_ls = err_s_domain_acc / n_s_total + err_t_domain_acc / n_t_total 
        err_domain[cur_site_index].append(err_domain_ls.cpu().detach().numpy().tolist())

        err_label_ls = err_s_label_acc / n_s_total
        err_label[cur_site_index].append(err_label_ls.cpu().detach().numpy().tolist())

        err_contrastive_ls = err_contrastive_source_acc / n_s_total + err_contrastive_target_acc / n_t_total
        err_contrastive[cur_site_index].append(torch.tensor(err_contrastive_ls).cpu().detach().numpy().tolist())

        err_mi_ls = err_s_mi_acc / n_s_total + err_t_mi_acc / n_t_total
        err_mi[cur_site_index].append(err_mi_ls.cpu().detach().numpy().tolist())

        err_total = err_label_ls + err_domain_ls + err_contrastive_ls + err_mi_ls
        total_loss[cur_site_index].append(err_total.cpu().detach().numpy().tolist())

        print("{}_总分类损失:\t{}".format(cur_site_index, err_label_ls.item()))
        print("{}_总域分类损失:\t{}".format(cur_site_index, err_domain_ls.item()))
        print("{}_总对比损失:\t{}".format(cur_site_index, err_contrastive_ls))
        print("{}_总互信息损失:\t{}".format(cur_site_index, err_mi_ls.item()))

        # cur_site_index = cur_site_index + 1


    ########################################### 参数平均 ###########################################
    with torch.no_grad(): 
        for key in model.state_dict().keys():

            temp = torch.zeros_like(model.state_dict()[key])
            
            for i in range(len(SITE)-1):
                temp += my_net[i].state_dict()[key] 
            temp = temp / len(SITE)-1
            model.state_dict()[key].data.copy_(temp)
            #print(model.state_dict()[key])
            for s in range(len(SITE)-1):
                my_net[s].state_dict()[key].data.copy_(model.state_dict()[key])
    torch.save(model, '{}/BrainTransformer_model_{}.pth'.format(model_root,k))      # 保存模型参数

    # 保存全局模型状态字典到队列
    model_queue_global.append(copy.deepcopy(model.state_dict()))
    if len(model_queue_global) > 1:
            model_queue_global.popleft()

    ###################################### 训练集、测试集准确率 ######################################
    for i in range(len(SITE)):
        train_acc[i].append(test(True,train_loader[i],len_train_dataset[i]/n_patches[i],k,n_patches[i],epoch, device, model_root))
        test_acc[i].append(test(False,test_loader[i],len(test_loader[i]),k,n_patches[i],epoch, device, model_root))

    ave_acc = 0
    for acc in test_acc:
        ave_acc += acc[-1]
    ave_acc = ave_acc / len(test_acc)

    if ave_acc > best_acc:
        best_acc = ave_acc
        best_epoch = epoch
        torch.save(model, '{}/best/BrainTransformer_model_{}.pth'.format(model_root,k))     # 保存模型参数

    ######################################### loss 可视化 #########################################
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

    # epoch = epoch + 1                                         # 训练轮次计数
    
    ###################################### Early Stopping ######################################
    print_string = f"最佳轮次：{best_epoch}, 平均最佳acc:{best_acc}\n"
    print_string += acc_string

    flag = True
    if 0.6*n_epoch < epoch < n_epoch-1 :
        for i in range(len(SITE)-1):
            loss = total_loss[i]
            # acc = test_acc[i]
            if abs((loss[-1] - loss[-2]) / loss[-2]) < eps*10:
                if i == 1:
                    flag = False
                    print("未达最大轮数, 收敛\n")
                    print(print_string)
            else:
                break

    if 100 < epoch < n_epoch-1 :
        for i in range(len(SITE)-1):
            loss = total_loss[i]
            if abs((loss[-1]-loss[-2])/loss[-2])<eps:
                if i == 1:
                    flag = False
                    print("未达最大轮数, 收敛\n")
                    print(print_string)
            else:
                break

    if epoch >= n_epoch-1:
        flag = False
        print("已达最大轮数")
        print(print_string)

    return flag, best_acc, best_epoch