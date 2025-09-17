import numpy as np
import deepdish as dd

######################对邻接矩阵进行处理###################
def keep_top_10_percent(matrix):
    matrix = np.mat(matrix)           #数组类型转为矩阵类型
    flat = matrix.flatten()           #对矩阵展开（默认以行优先展平）
    flat = flat.A                     #将矩阵类型转为数组类型
    threshold = np.percentile(flat, 90) #作用：找到一组数的分位数值，如四分位数等
    print('阈值设定为{}'.format(threshold))
    flat[flat < threshold] = 0        #低于阈值的数置零
    matrix[:] = flat.reshape(matrix.shape) #恢复矩阵
    matrix = matrix.A                 #矩阵转换为数组类型
    return matrix


if __name__ == '__main__':
    matrix = dd.io.load('C:/Users/Lenovo/Desktop/GNN_code/correlation_matrix/0050952/partial_correlation_matrix.1D')
    matrix_1 = keep_top_10_percent(matrix)