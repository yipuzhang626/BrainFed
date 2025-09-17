import torch.nn as nn
from functions import ReverseLayerF
import torch.nn.functional as F
import torch
from model_BrainFed_ViT import ViT



# 定义注意力机制，使用多头自注意力
class MultiheadAttention(nn.Module):
    # n_heads：多头注意力的数量
    # hid_dim：每个词输出的向量维度
    def __init__(self, hid_dim, n_heads, dropout):
        super(MultiheadAttention, self).__init__()
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        #self.sigmoid = nn.Sigmoid()
        # 强制 hid_dim 必须整除 h
        assert hid_dim % n_heads == 0
        # 定义 W_q 矩阵
        self.w_q = nn.Linear(hid_dim, hid_dim * n_heads, bias=False)
        # 定义 W_k 矩阵
        self.w_k = nn.Linear(hid_dim, hid_dim * n_heads, bias=False)
        # 定义 W_v 矩阵
        self.w_v = nn.Linear(hid_dim, hid_dim * n_heads, bias=False)
 
        self.fc = nn.Linear(hid_dim * n_heads, hid_dim)
        self.do = nn.Dropout(dropout)
        # 缩放
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim]))

    def forward(self, inputs, mask=None):
        # K,Q,V: [556,2,256], batch_size 为 556，有 2 个词，每个词的 Query 向量是 256 维
        bsz = inputs.shape[0]
        Q = self.w_q(inputs)
        K = self.w_k(inputs)
        V = self.w_v(inputs)
        # 这里把 K Q V 矩阵拆分为多组注意力，变成了一个 4 维的矩阵（增加了一个维度）
        # 556 表示 batch size，8 表示有 8组注意力，1 表示有 1 词，16 表示每组注意力的词的向量长度
        # Q: [556,2,256*8] 拆分多组注意力 -> [556,2,8,256] 转置得到 -> [556,8,2,256]
        # K: [556,2,256*8] 拆分多组注意力 -> [556,2,8,256] 转置得到 -> [556,8,2,256]
        # V: [556,2,256*8] 拆分多组注意力 -> [556,2,8,256] 转置得到 -> [556,8,2,256]
        # 转置是为了把注意力的数量 8 放到前面，把 1 和 16 放到后面，方便下面计算
        Q = Q.view(bsz, -1, self.n_heads, self.hid_dim).permute(0, 2, 1, 3)
        K = K.view(bsz, -1, self.n_heads, self.hid_dim).permute(0, 2, 1, 3)
        V = V.view(bsz, -1, self.n_heads, self.hid_dim).permute(0, 2, 1, 3)       
        # 第 1 步：Q 乘以 K的转置，除以scale
        # [556,8,2,256] * [556,8,256,2] = [556,8,2,2]
        # attention：[556,8,2,2]
        attention = torch.matmul(Q.cuda(), K.cuda().permute(0, 1, 3, 2)) / self.scale.cuda()
        #attention = torch.matmul(Q.to(DEVICE), K.to(DEVICE).permute(0, 1, 3, 2)) 
        # 第 2 步：计算上一步结果的 softmax，再经过 dropout，得到 attention。
        # 注意，这里是对最后一维做 softmax，也就是在输入序列的维度做 softmax
        # attention: [556,8,2,2]
        attention = F.softmax(attention, dim=-1)
        attention = self.do(attention)
        # 第三步，attention结果与V相乘，得到多头注意力的结果
        # [556,8,2,2] * [556,8,2,256] = [556,8,2,256]
        # x: [556,8,2,256]
        x = torch.matmul(attention, V)
        # 因为 query 有 2 个词，所以把 2 放到前面，把 8 和 256 放到后面(即将8个头的注意力拼接起来)，方便下面拼接多组的结果
        # x: [556,8,2,256] 转置-> [556,2,8,256]
        x = x.permute(0, 2, 1, 3).contiguous()
        # 这里的矩阵转换就是：把多组注意力的结果拼接起来
        # 最终结果就是 [556,2,8*256]
        # x: [556,2,8,256] -> [556,2,8*256]
        x = x.view(bsz, -1, self.n_heads * self.hid_dim)
        x = self.fc(x)
        x = x.reshape(bsz,-1)
        return F.elu(x)
class Mine(nn.Module):
    def __init__(self):
        super(Mine, self).__init__()
        self.fc1_x = nn.Linear(64, 32)
        self.fc1_y = nn.Linear(64, 32)
        self.batchnorm1 = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32,1)
        self.batchnorm2 = nn.BatchNorm1d(1)
        
    def forward(self, x,y):
        h1 = F.leaky_relu(self.batchnorm1(self.fc1_x(x)+self.fc1_y(y)))
        h2 = F.leaky_relu(self.batchnorm2(self.fc2(h1)))    
        return h2
class OurModel(nn.Module):
    def __init__(self,*, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', dim_head = 64, dropout = 0., emb_dropout = 0.):
        super(OurModel, self).__init__()
        self.vit = ViT(
            num_classes = num_classes,    #要分类的类别数
            dim = dim,          #线性变换 `nn.Linear(..., dim)` 后输出张量的最后维数
            depth = depth,          #Transfomer块数
            heads = heads,          #多头注意层中的头数
            mlp_dim = mlp_dim,      #MLP（前馈）层的维度
            pool = pool,       #选择池化方式 'cls'(cls token) or 'mean'(mean pooling)
            dim_head = dim_head,    #多头自注意力机制中每个头的特征维度,默认为64
            dropout = dropout,      #dropout率,默认为 0 
            emb_dropout = emb_dropout   #嵌入时的dropout率,默认为 0
        )
        self.mi = Mine()
        
        self.disentangler_di = nn.Sequential()
        self.disentangler_di.add_module('di_Lin1', nn.Linear(256, 320))
        self.disentangler_di.add_module('di_bn1', nn.BatchNorm1d(320))
        self.disentangler_di.add_module('di_relu1', nn.ReLU(True))
        self.disentangler_di.add_module('di_drop1', nn.Dropout(0.2))
        self.disentangler_di.add_module('di_Lin2', nn.Linear(320, 64))
        self.disentangler_di.add_module('di_bn2', nn.BatchNorm1d(64))
        self.disentangler_di.add_module('di_relu2', nn.ReLU(True))
        
        self.disentangler_ds = nn.Sequential()
        self.disentangler_ds.add_module('ds_Lin1', nn.Linear(256, 320))
        self.disentangler_ds.add_module('ds_bn1', nn.BatchNorm1d(320))
        self.disentangler_ds.add_module('ds_relu1', nn.ReLU(True))
        self.disentangler_ds.add_module('ds_drop1', nn.Dropout(0.2))
        self.disentangler_ds.add_module('ds_Lin2', nn.Linear(320, 64))
        self.disentangler_ds.add_module('ds_bn2', nn.BatchNorm1d(64))
        self.disentangler_ds.add_module('ds_relu2', nn.ReLU(True))

        self.class_classifier = nn.Sequential()
        self.class_classifier.add_module('c_Lin1', nn.Linear(128, 160))
        self.class_classifier.add_module('c_bn1', nn.BatchNorm1d(160))
        self.class_classifier.add_module('c_relu1', nn.ReLU(True))
        self.class_classifier.add_module('c_drop2', nn.Dropout(0.4))
        self.class_classifier.add_module('c_Lin3', nn.Linear(160, 2))

        self.domain_classifier = nn.Sequential()
        self.domain_classifier.add_module('d_Lin1', nn.Linear(64, 80))
        self.domain_classifier.add_module('d_bn1', nn.BatchNorm1d(80))
        self.domain_classifier.add_module('d_relu1', nn.ReLU(True))
        self.domain_classifier.add_module('d_drop2', nn.Dropout(0.3))
        self.domain_classifier.add_module('d_Lin3', nn.Linear(80,2))
        
        # 定义多头自注意力机制
        self.attention = MultiheadAttention(hid_dim=64, n_heads=8, dropout=0)
    def forward(self, x , edge_index, batch , num, num_patches, alpha):
        self.num_patches = num_patches
        x,_,_,_,_ = self.vit(x,edge_index,batch,num,self.num_patches)
        feature = x
        
        feature_di = self.disentangler_di(x)
        feature_ds = self.disentangler_ds(x)
        
        #feature_ensemble = feature_di + feature_ds
        feature_concat = torch.cat([feature_di,feature_ds], dim=1)
        
        feature_concat = feature_concat.view(feature_concat.shape[0],2,-1)
        feature_concat = self.attention(feature_concat)
        
        feature_ds_shuffle = torch.index_select(feature_ds, 0, torch.randperm(feature_ds.shape[0]).cuda())
        ##### mi_estimator #####
        joint, marginal = self.mi(feature_di, feature_ds), self.mi(feature_di, feature_ds_shuffle)
        
        #print('1',feature.shape)
        reverse_feature = ReverseLayerF.apply(feature_di, alpha)
        class_output = self.class_classifier(feature_concat)
        domain_output = self.domain_classifier(reverse_feature)
        
        #test_output = self.class_classifier(feature_ensemble)

        return class_output, domain_output, feature, feature_di, feature_ds, joint, marginal, class_output 
