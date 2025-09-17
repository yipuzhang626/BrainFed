from sklearn.model_selection import KFold
import numpy as np

######################划分训练集和测试集##########################    
def train_test_split(n_sub,kfold, fold,n):
    
    id = list(range(n_sub))
    import random
    random.seed(123)      #设置相同生成随机数的种子，使得每次随机函数生成的结果一样
    random.shuffle(id)    #每次打乱的顺序相同
    kf = KFold(n_splits=kfold, random_state=123,shuffle = True) #划分为kfold等份，并设置随机种子数，每次运行结果都是一样的
    test_index = list()
    train_index = list()
    for tr,te in kf.split(np.array(id)):
        test_index.append(te)
        train_index.append(tr)
    
    train_id = []
    for num in train_index[fold]:
        for i in range(n):
            train_id.append(num*n + i)
    
    test_id = []
    for num in test_index[fold]:
        for i in range(n):
            test_id.append(num*n + i)    
    
    train_id = np.array(train_id)
    test_id = np.array(test_id)
    return train_id,test_id