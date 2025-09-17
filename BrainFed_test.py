import torch
import os
import torch.backends.cudnn as cudnn


cudnn.benchmark = True
#cudnn.enabled = True

def test(is_train, loader, count, k, n, num, device, model_root=None, model=None):  #####  count 为 人数
    total_accuracy = 0 
    
    if model is not None:
        my_net = model
    else:
        assert model_root is not None, "model_root must be provided if model is not given"
        my_net = torch.load(os.path.join(model_root, 'BrainTransformer_model_{}.pth'.format(k)), weights_only=False) 
    
    my_net = my_net.eval()  #测试模式
    my_net = my_net.to(device)

    
    if is_train == True: 
        with torch.no_grad():
            for dataloader in loader:
                inputs,targets = dataloader.x,dataloader.y
                inputs = inputs.to(device)
                targets = targets.to(device)
                dataloader.edge_index = dataloader.edge_index.to(device)
                dataloader.batch = dataloader.batch.to(device)

                ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
                # 计算新的张量的大小
                new_size = targets.size(0) // n
                # 初始化新的张量
                new_tensor = torch.zeros(new_size, 1)
                # 从原始张量中每n个值中提取第一个值
                for i in range(new_size):
                    new_tensor[i] = targets[i*n]
                new_tensor = new_tensor.to(torch.int64).squeeze()
		########

                class_output,_,_,_,_,_,_,_ = my_net(inputs,dataloader.edge_index,dataloader.batch,num,n,alpha=0)
                accuracy = ((class_output).argmax(1) == new_tensor.to(device).reshape(-1)).cpu().sum()
                total_accuracy = total_accuracy + accuracy 
        acc = total_accuracy/count
        
    else:
        with torch.no_grad():
            for dataloader in loader:
                inputs,targets = dataloader.x,dataloader.y
                inputs = inputs.to(device)
                targets = targets.to(device)

		########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
                # 计算新的张量的大小
                new_size = targets.size(0) // n
                # 初始化新的张量
                new_tensor = torch.zeros(new_size, 1)
                # 从原始张量中每n个值中提取第一个值
                for i in range(new_size):
                    new_tensor[i] = targets[i*n]
                new_tensor = new_tensor.to(torch.int64).squeeze()
		########

                test_output,_,_,_,_,_,_,_= my_net(inputs,dataloader.edge_index.to(device),dataloader.batch.to(device),num,n,alpha=0)
                accuracy = ((test_output).argmax(1) == new_tensor.to(device).reshape(-1)).cpu().sum()
                total_accuracy = total_accuracy + accuracy 
        acc = total_accuracy/count
    return acc







    
    
    

