import os.path as osp
import os
import torch
from read_raw import read_data
from torch_geometric.data import InMemoryDataset
import argparse
#######################将fMRI数据生成图数据########################
class MyOwnDataset(InMemoryDataset):
    def __init__(self, root,name, transform=None, pre_transform=None):
        self.root = root
        self.name = name
        super(MyOwnDataset, self).__init__(root,transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        data_dir = osp.join(self.root,'raw')
        onlyfiles = [f for f in os.listdir(data_dir) if osp.isfile(osp.join(data_dir, f))]
        onlyfiles.sort()
        return onlyfiles

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        # Download to `self.raw_dir`.
        #path = download_url(url, self.raw_dir)
        return

    def process(self):
        self.data, self.slices = read_data(self.raw_dir)

        if self.pre_filter is not None:
            data_list = [self.get(idx) for idx in range(len(self))]
            data_list = [data for data in data_list if self.pre_filter(data)]
            self.data, self.slices = self.collate(data_list)

        if self.pre_transform is not None:
            data_list = [self.get(idx) for idx in range(len(self))]
            data_list = [self.pre_transform(data) for data in data_list]
            self.data, self.slices = self.collate(data_list)
        torch.save((self.data, self.slices), self.processed_paths[0])
        
    def __repr__(self):
        return '{}({})'.format(self.name, len(self))
    '''
    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
        return data
    '''
if __name__ == "__main__":
    parser = argparse.ArgumentParser() 
    parser.add_argument('--site', type=str, help='site')

    opt = parser.parse_args()
    
    
    # site_list = ["UCLA_1", "UM_1", "USM", "NYU"]
    # site_list = ["UCLA_1", "UM_1", "USM"]
    # site_list = ['Baltimore', 'Boston', 'Chicago', 'Dallas', 'Detroit', 'Hartford']
    
    # for site in site_list:
    site = opt.site
    print(f'Start preprocessing {site}')
    path = f'/home/ziyuzhou/nas_ziyu/my_datasets/bsnip/fmri_sliding_window_fed_learning/{site}'
    # path = f'/media/nas_shared/datasets/ABIDE/fc_dr_zhang_fed_learning/{site}'
    # name = 'ABIDE'
    name = 'BSNIP'
    dataset = MyOwnDataset(path, name)
    print(f'Finish preprocessing {site}')
    
    # print('Finish all')