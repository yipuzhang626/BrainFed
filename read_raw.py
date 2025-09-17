import torch
import numpy as np
import os 
import networkx as nx
import deepdish as dd
import os.path as osp
from functools import partial
import multiprocessing                            #多进程并行计算包
from networkx import from_numpy_array
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops
from torch_sparse import coalesce
import torch_geometric.transforms as T

##############################将数据按照给定的batch大小进行拆分###########################
def split(data, batch):
    #求出每个批号中节点的起始位置和数量
    node_slice = torch.cumsum(torch.from_numpy(np.bincount(batch)), 0)  #bincount函数用来统计列表中元素出现的个数，cumsum函数返回指定轴上元素的累积和。
    node_slice = torch.cat([torch.tensor([0]), node_slice])             #将两个张量按指定维度拼接在一起
    
    #得到每个批号中边的数量。然后使用torch.cumsum对边的批号进行累积和操作，得到每个批号中边的起始位置和数量
    row, _ = data.edge_index
    edge_slice = torch.cumsum(torch.from_numpy(np.bincount(batch[row])), 0)
    edge_slice = torch.cat([torch.tensor([0]), edge_slice])

    # Edge indices should start at zero for every graph.
    data.edge_index -= node_slice[batch[row]].unsqueeze(0)

    slices = {'edge_index': edge_slice}
    if data.x is not None:
        slices['x'] = node_slice
    if data.edge_attr is not None:
        slices['edge_attr'] = edge_slice
    if data.y is not None:
        if data.y.size(0) == batch.size(0):
            slices['y'] = node_slice
        else:
            slices['y'] = torch.arange(0, batch[-1] + 2, dtype=torch.long)
    if data.pos is not None:
        slices['pos'] = node_slice

    return data, slices

###########################读取raw文件中.h5文件的内容并生成图###########################
def read_sigle_data(data_dir,filename,use_gdc =False):

    temp = dd.io.load(osp.join(data_dir, filename))  #获取raw中文件的内容

    # read edge and edge attribute
    pcorr = np.abs(temp['pcorr'][()])                #读取偏相关性矩阵（邻接矩阵）
    num_nodes = pcorr.shape[0]                       #读取节点个数（ROI个数）
    G = from_numpy_array(pcorr)                      #从二维NumPy数组（图形的邻接矩阵）返回图形
    A = nx.to_scipy_sparse_array(G)                  #使用稀疏矩阵的方式存储图
    adj = A.tocoo()                                  #tocoo()是稀疏矩阵的一个方法，用于将稀疏矩阵转换为COO格式（坐标格式）的稀疏矩阵。
                                                     #将矩阵中非零元素的行、列坐标和值分别存储在三个一维数组中。
    edge_att = np.zeros(len(adj.row))               
    for i in range(len(adj.row)):
        edge_att[i] = pcorr[adj.row[i], adj.col[i]]  #edge_att以向量的形式保存邻接矩阵中的非零值

    edge_index = np.stack([adj.row, adj.col])        #对两个数组进行堆叠，axis默认为0，edge_index用来保存节点的相连关系
    edge_index, edge_att = remove_self_loops(torch.from_numpy(edge_index), torch.from_numpy(edge_att))#从图中删除自环，例如节点1和节点1
    edge_index = edge_index.long()
    edge_index, edge_att = coalesce(edge_index, edge_att, num_nodes,num_nodes)  #对相同索引的多个值求和(通过将重复项映射到一起来删除重复项)
    att = temp['corr'][()]                           #读取皮尔逊相关性矩阵（特征矩阵）
    #print(att.shape)
    # label = temp['label'][()]                        #读取对应标签
    label = temp['y'][()]                        #读取对应标签
    att_torch = torch.from_numpy(att).float()        #将特征矩阵从数组类型转为张量类型
    y_torch = torch.from_numpy(np.array(label)).long()  # 将标签转为张量类型
    data = Data(x=att_torch, edge_index=edge_index.long(), y=y_torch, edge_attr=edge_att) #利用特征矩阵，节点之间的边，标签，边的权重四个属性来构建图
    ###用GDC来强化图
    data.edge_attr = data.edge_attr.squeeze()
    gdc = T.GDC(self_loop_weight=1, normalization_in='sym',
              normalization_out='col',
              diffusion_kwargs=dict(method='ppr', alpha=0.2),
              sparsification_kwargs=dict(method='topk', k=20,dim=0), exact=True)
    data = gdc(data)
    return edge_att.data.numpy(),edge_index.data.numpy(),att,label,num_nodes


def read_data(data_dir):
    onlyfiles = [f for f in os.listdir(data_dir) if osp.isfile(osp.join(data_dir, f))] #将data_dir中的文件名称读出
    onlyfiles.sort()         #对list中元素的排序（按升序）
    batch = []
    pseudo = []
    y_list = []
    edge_att_list, edge_index_list,att_list = [], [], []

    # parallar computing
    cores = multiprocessing.cpu_count()         #使用multiprocessing库获取CPU核数
    pool = multiprocessing.Pool(processes=cores) #采用Pool进程池对任务并行处理更加方便，我们可以指定并行的CPU个数，然后 Pool 会自动把任务放到进程池中运行。 Pool 包含了多个并行函数。
    #pool =  MyPool(processes = cores)
    func = partial(read_sigle_data, data_dir)    #用来固定参数的函数，可以扩展函数的功能。
    import timeit
    start = timeit.default_timer()
    res = pool.map(func, onlyfiles)   #第一个参数传的是函数，第二个参数传的是数据列表。通过该函数进行多进程传参
    pool.close()                      #关闭Pool，使之不再接受新任务。
    pool.join()                       #等待子进程结束后再继续往下运行（主进程堵塞，等待子进程退出）
    stop = timeit.default_timer()     
    print('Time: ', stop - start)     #总耗时
    for j in range(len(res)):
        edge_att_list.append(res[j][0])               #保存所有样本边的权重
        edge_index_list.append(res[j][1]+j*res[j][4]) #不同样本节点的编号不同，比如节点1:0-110之间，节点2:111-221
        att_list.append(res[j][2])                    #保存所有特征矩阵
        y_list.append(res[j][3])                      #保存所有标签
        batch.append([j]*res[j][4])                   #用于后续操作时划分样本
        pseudo.append(np.diag(np.ones(res[j][4])))    #保存样本个单位矩阵
    edge_att_arr = np.concatenate(edge_att_list)            #对array进行拼接
    edge_index_arr = np.concatenate(edge_index_list, axis=1)
    att_arr = np.concatenate(att_list, axis=0)
    pseudo_arr = np.concatenate(pseudo, axis=0)
    y_arr = np.stack(y_list)                                #对多个数组进行堆叠，axis默认为0
    edge_att_torch = torch.from_numpy(edge_att_arr.reshape(len(edge_att_arr), 1)).float()
    att_torch = torch.from_numpy(att_arr).float()
    y_torch = torch.from_numpy(y_arr).long()  # classification
    print(y_torch[y_torch==2].shape)
    print(y_torch)
    batch_torch = torch.from_numpy(np.hstack(batch)).long() #按水平方向进行叠加
    edge_index_torch = torch.from_numpy(edge_index_arr).long()
    pseudo_torch = torch.from_numpy(pseudo_arr).float()
    data = Data(x=att_torch, edge_index=edge_index_torch, y=y_torch, edge_attr=edge_att_torch, pos = pseudo_torch )
    #利用特征矩阵，节点之间的边，标签，边的权重，节点的坐标五个属性来构建图数据集
    data, slices = split(data, batch_torch)

    return data, slices



if __name__ == "__main__":
    folder = os.getcwd() #获得当前的路径
    data_dir = os.path.join(folder,'correlation_matrix/NYU/raw')
    filename = '50952.h5'
    read_sigle_data(data_dir, filename)
    #read_data(data_dir)
    
