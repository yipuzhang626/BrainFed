import torch
site = 'UCLA_1'
data_path = f'/media/nas_shared/datasets/ABIDE/fc_dr_zhang_fed_learning/{site}/processed/data.pt'
data = torch.load(data_path, weights_only=False)

# print(data.shape)
print('End')