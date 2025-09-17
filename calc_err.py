import torch


from model_BrainFed import OurModel


def calc_err1_err2_components(data, source_or_target, device, n_patches, my_net, cur_site_index, epoch, alpha, criterions):

    feature, label = data.x,data.y
    
    input_data = torch.FloatTensor()
    if source_or_target == 'source':
        cur_data_index = -1
        domain_label = torch.zeros(len(label))         #全零
    elif source_or_target == 'target':
        cur_data_index = cur_site_index
        domain_label = torch.ones(len(label))          #全1
    domain_label = domain_label.long()

    feature = feature.to(device)
    label = label.to(device)
    input_data = input_data.to(device)
    domain_label = domain_label.to(device)

    ########下述操作是因为滑窗个子样本均有标签，而最终只需取一个标签即可
    new_size_label = label.size(0) // n_patches[cur_data_index]                 # 计算新的张量的大小
    new_tensor_label = torch.zeros(new_size_label, 1).to(device)                # 初始化新的张量
    for i in range(new_size_label):                                             # 从原始张量中每n个值中提取第一个值
        new_tensor_label[i] = label[i*n_patches[cur_data_index]]

    new_size_domain = domain_label.size(0) // n_patches[cur_data_index]         # 计算新的张量的大小
    new_tensor_domain = torch.zeros(new_size_domain, 1).to(device)              # 初始化新的张量
    for i in range(new_size_domain):                                            # 从原始张量中每n个值中提取第一个值
        new_tensor_domain[i] = domain_label[i*n_patches[cur_data_index]]

    input_data = input_data.resize_as_(feature).copy_(feature)

    class_output, domain_output,features,feature_di,feature_ds,joint,marginal,_ = my_net[cur_site_index](input_data,data.edge_index.to(device),data.batch.to(device),epoch,n_patches[cur_data_index],alpha=alpha)

    
    err_domain = criterions['loss_domain'](domain_output, new_tensor_domain.to(torch.int64).squeeze().to(device))   #域分类损失
    err_mi = abs(torch.mean(joint) - torch.log(torch.mean(torch.exp(marginal))))                                    #互信息损失
    if source_or_target == 'source':
        err_label = criterions['loss_class'](class_output, new_tensor_label.to(torch.int64).squeeze().to(device))   #标签分类损失
        err_list = [err_label, err_domain, err_mi]
    elif source_or_target == 'target':
        err_list = [err_domain, err_mi]

    else:
        print('ERROR')

    return [input_data, feature_di, features], err_list

def calc_err3(opt, device, model_queue, model_queue_global, input_data_source, input_data_target, data_source, data_target, feature_s_di, feature_t_di, features_source, features_target, criterions, epoch, n_patches, alpha, cur_site_index):

    # 加载保存的模型参数到新的模型实例
    net_glob = OurModel(num_classes=opt.nclass, dim=256, depth=opt.depth, heads=opt.heads, mlp_dim=128,
            pool='mean', dim_head=32, dropout=0.1, emb_dropout=0.1).to(device)
    net_glob.load_state_dict(model_queue_global[0])
    for param in net_glob.parameters():
            param.requires_grad = False
    with torch.no_grad():
        _,_,_,features_source_glob,_,_,_,_ = net_glob(input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),epoch,n_patches[-1], alpha=alpha)
        _,_,_,features_target_glob,_,_,_,_ = net_glob(input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),epoch,n_patches[cur_site_index], alpha=alpha)

    posi_source = torch.einsum('nc,nc->n', [feature_s_di, features_source_glob]).unsqueeze(-1)
    logits_source = posi_source.reshape(-1, 1)
    posi_target = torch.einsum('nc,nc->n', [feature_t_di, features_target_glob]).unsqueeze(-1)
    logits_target = posi_target.reshape(-1, 1)
    
    #########提取之前队列模型的所有负样本########
    for model_state_dict in model_queue[cur_site_index]:
        negative_model = OurModel(num_classes=opt.nclass, dim=256, depth=opt.depth, heads=opt.heads, mlp_dim=128, pool='mean', dim_head=32, dropout=0.1, emb_dropout=0.1).to(device)
        negative_model.load_state_dict(model_state_dict)
        for param in negative_model.parameters():
                param.requires_grad = False
        with torch.no_grad():
            _,_,_, features_source_prev,_,_,_,_ = negative_model(input_data_source,data_source.edge_index.to(device),data_source.batch.to(device),epoch,n_patches[-1], alpha=alpha)
            _,_,_, features_target_prev,_,_,_,_ = negative_model(input_data_target,data_target.edge_index.to(device),data_target.batch.to(device),epoch,n_patches[cur_site_index], alpha=alpha) 

        nega_source = torch.einsum('nc,nc->n', [feature_s_di, features_source_prev]).unsqueeze(-1)
        nega_target = torch.einsum('nc,nc->n', [feature_t_di, features_target_prev]).unsqueeze(-1)
        logits_source = torch.cat((logits_source, nega_source.reshape(-1, 1)),dim=1)
        logits_target = torch.cat((logits_target, nega_target.reshape(-1, 1)),dim=1)

    ############源域对比损失############
    logits_source /= opt.temperature
    #print(logits_source.shape)
    labels_source = torch.zeros(features_source.size(0)).to(device).long()
    err_contrastive_source = opt.mu * criterions['cross_entropy'](logits_source, labels_source)

    ############目标域对比损失############ 
    logits_target /= opt.temperature
    labels_target = torch.zeros(features_target.size(0)).to(device).long()
    err_contrastive_target = opt.mu * criterions['cross_entropy'](logits_target, labels_target)

    err_3 = err_contrastive_source + err_contrastive_target

    return err_contrastive_source, err_contrastive_target, err_3