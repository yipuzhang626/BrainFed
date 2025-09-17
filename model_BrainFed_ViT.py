import torch
from torch import nn

import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


def pair(t):
    return t if isinstance(t, tuple) else (t, t)

##前馈神经网络，接受输入维度 dim 和隐藏层维度 hidden_dim
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

##多头自注意力机制
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity() #表示直接返回输入

    def forward(self, x):
        x = self.norm(x) #先对输入进行层归一化

        qkv = self.to_qkv(x).chunk(3, dim = -1) #生成QKV，并使用chunk拆分为三个矩阵
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv) #使用rearrange将这些矩阵重新排列为适合多头注意力的形式

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

#Transformer 由多个层组成，每层包括一个 Attention 和一个 FeedForward 模块
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x #残差连接
            x = ff(x) + x

        return self.norm(x)
    
#定义注意力机制以获得JCGNN的每层权重
class attention(nn.Module):
    def __init__(self, dim1, dim2, dim3, dim4):
        super(attention, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.dim3 = dim3
        self.dim4 = dim4
        self.tanh = nn.Tanh()
        # 定义映射矩阵
        self.w_1 = nn.Linear(dim1, 1)
        self.w_2 = nn.Linear(dim2, 1)
        self.w_3 = nn.Linear(dim3, 1)
        self.w_4 = nn.Linear(dim4, 1)

    def forward(self, input1, input2, input3, input4):
        att1 = self.w_1(input1)
        att1 = torch.exp(self.tanh(att1))
        att2 = self.w_2(input2)
        att2 = torch.exp(self.tanh(att2))
        att3 = self.w_3(input3)
        att3 = torch.exp(self.tanh(att3))
        att4 = self.w_4(input4)
        att4 = torch.exp(self.tanh(att4))
        
        att_1 = att1/(att1+att2+att3+att4)
        att_2 = att2/(att1+att2+att3+att4)
        att_3 = att3/(att1+att2+att3+att4)
        att_4 = att4/(att1+att2+att3+att4)

        input1 = att_1*input1
        input2 = att_2*input2
        input3 = att_3*input3
        input4 = att_4*input4
        return input1,input2,input3,input4,att_1,att_2,att_3,att_4
    
#定义JCGNN模型
class gcn(nn.Module):
    def __init__(self):
        super(gcn,self).__init__()
        #self.weight1 = nn.Parameter(torch.Tensor(111, 32))
        # self.conv1 = GCNConv(116, 128)
        # self.conv1 = GCNConv(111, 128)
        self.conv1 = GCNConv(264, 128)
        self.conv2 = GCNConv(128, 64)
        self.conv3 = GCNConv(64, 32)
        self.conv4 = GCNConv(32, 16)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)
        self.bn4 = nn.BatchNorm1d(16)
       
        #定义注意力机制以获得每层权重
        self.att = attention(dim1=256,dim2=128,dim3=64,dim4=32)
    def forward(self,x,edge_index,batch):
        x = F.dropout(x, p=0, training=self.training)
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = self.relu(x)
        
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = self.relu(x)
        
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
 
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = self.relu(x)
        x3 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv4(x, edge_index)
        x = self.bn4(x)
        x = self.relu(x)
        x4 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
         
        x1,x2,x3,x4,weight1,weight2,weight3,weight4 = self.att(x1,x2,x3,x4)
        
        x = torch.cat([x1,x2,x3,x4], dim=1)       
        return x,weight1,weight2,weight3,weight4

class ViT(nn.Module):
    def __init__(self, *, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()

        patch_dim = 480 #patch_dim为每个patch展平后的特征维度,设置dim为输入的展平特征维度
        
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.dim = dim
        self.JCGNN = gcn()
            
        # 用线性层将每个 patch 转换为嵌入
        self.to_patch_embedding = nn.Sequential(
            nn.LayerNorm(patch_dim),           # 对每个 patch 的特征做标准化
            nn.Linear(patch_dim, dim),         # 线性变换到 Transformer 所需的维度
            nn.LayerNorm(dim)                  # 再次标准化
        )
        
        #生成一个形状为 (1, num_patches + 1, dim) 的张量，num_patches+1是为了包括一个额外的分类token
        #里面的值是从标准正态分布随机采样的浮点数，dim代表每个补丁的位置信息维度
        #self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim)) #一个分类 token，它用于汇总所有 patch 的信息，汇总全局信息并用于最终的分类任务
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        #self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self,x,edge_index,batch,num,num_patches): #x:(batch*n*ROIs,feature_dim)
        '''
        if num > 10:
            #停止对第一个卷积层的梯度更新
            #print(num)
            self.JCGNN.conv1.lin.weight.requires_grad = False
            self.JCGNN.conv1.bias.requires_grad = False
        '''
        assert num_patches > 0, 'The number of patches must be positive.'
        self.num_patches = num_patches
        self.pos_embedding = torch.randn(1, num_patches + 1, self.dim)

        x,weight1,weight2,weight3,weight4 = self.JCGNN(x,edge_index,batch) # x:(batch*n,patch_dim)
        x = self.to_patch_embedding(x)          # x:(batch*n,dim)
        x = x.view(-1,self.num_patches,self.dim)# x:(batch, n, dim)
        b, n, _ = x.shape # 获取 batch size 和 patch 数量

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1) # x:(batch, n + 1, dim)
        x += self.pos_embedding[:, :(n + 1)].cuda()  #加入位置嵌入
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0] #x:(batch,1,dim)
        x = x.view(-1,self.dim)
        x = self.to_latent(x) #占位符模块，它不会对输入 x 做任何变换，直接将输入返回，方便后续在模型扩展时替换其他的层
        return x,weight1,weight2,weight3,weight4


