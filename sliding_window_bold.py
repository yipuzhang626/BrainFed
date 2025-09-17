import os
import numpy as np
import deepdish as dd
import pandas as pd
import threshold
from nilearn.connectome import ConnectivityMeasure
#import multiprocessing   176*111
import pickle
import numpy as np
np.object = np.object_


def df_select(df, site):
    df = df.loc[df['label'].isin([0, 1])]
    # df = df[df.iloc[:, 3].str.contains(site)]

    # print(f"site: {site}")
    # print(f"result_df: {result_df}")

    return df

def mkdir_if_not_exist(path):
    if not os.path.exists(path):
        os.makedirs(path)

def getlabel(phenotype_data):
    '''
    获取标签
    '''
    if 'id' in phenotype_data.columns:
        id_column = 'id'
    elif 'file_name' in phenotype_data.columns:
        id_column = 'file_name'
    else:
        raise ValueError("Phenotype data must contain either 'id' or 'file_name' column.")

    phenotype_id_list = phenotype_data[id_column].to_list()
    phenotype_id_list = [str(id) for id in phenotype_id_list]

    y = phenotype_data['label'].to_list()

    id_to_label_dict = dict()
    for id, label in zip(phenotype_id_list, y):
        id_to_label_dict[id] = label
    
    return id_to_label_dict

def get_local_file_to_id(input_folder_path):
    # local_file_list = list(os.walk(input_folder_path))[0][-1][:]
    local_file_list = os.listdir(input_folder_path)
    local_id_list = [filename[:-4] for filename in local_file_list]

    file_to_id_dict = dict()
    for file_name, id in zip(local_file_list, local_id_list):
        file_to_id_dict[file_name] = id
    
    return file_to_id_dict

####################################求解相关性矩阵并进行预处理##################################

def make_correlation_matrix(bold_data, site, subject_id, label, output_folder_path):
    '''
    计算皮尔逊相关性矩阵和偏相关性矩阵
    '''
    seq_len = 20

    window_total_num = len(bold_data) - seq_len + 1
    time_series = []
    
    for window_index in range(window_total_num):
        # Get bold data of current window
        # lst = []
        # for i in bold_data[window_index:window_index+seq_len]:
            # lst.append(np.array(list(map(float, i.split()))))                                       #保存时间序列(176*111)
        lst = bold_data[window_index:window_index+seq_len]
        time_series.append(np.array(lst))
        
        # Calc Pearson correlation
        correlation_measure = ConnectivityMeasure(kind='correlation')
        correlation_matrix = correlation_measure.fit_transform([time_series[window_index]])[0]      #计算皮尔逊相关性矩阵
        correlation_matrix = np.arctanh(correlation_matrix)                                         #费雪变换 皮尔逊相关系数的非线性修正
        np.fill_diagonal(correlation_matrix, 1)                                                     #主对角线设置为1
        correlation_matrix[correlation_matrix < 0] = 0
        
        # Calc partial correlation
        correlation_measure_1 = ConnectivityMeasure(kind='partial correlation')
        correlation_matrix_1 = correlation_measure_1.fit_transform([time_series[window_index]])[0]  #计算偏相关性矩阵
        correlation_matrix_1 = np.arctanh(correlation_matrix_1)                                     #费雪变换 相关系数的非线性修正
        np.fill_diagonal(correlation_matrix_1, 1)                                                   #主对角线设置为1
        correlation_matrix_1[correlation_matrix_1 < 0] = 0
        correlation_matrix_1 = threshold.keep_top_10_percent(correlation_matrix_1)                  #只保留矩阵中top 10%的数

        # Save Pearson correlation
        path_to_save = f'{output_folder_path}/{site}/{subject_id}/pearson_correlation_matrix_{window_index}.1D'
        # dd.io.save(path_to_save, correlation_matrix)

        # Save partial correlation
        path_to_save = f'{output_folder_path}/{site}/{subject_id}/partial_correlation_matrix_{window_index}.1D'
        # dd.io.save(path_to_save, correlation_matrix_1)

        #将相关性矩阵（特征矩阵），偏相关性矩阵（邻接矩阵）和标签保存在字典中
        dict_to_save = {'corr':correlation_matrix,'pcorr':correlation_matrix_1, 'y':label}
        path_to_save = f'{output_folder_path}/{site}/raw/{subject_id}_{window_index}.h5'
        dd.io.save(path_to_save, dict_to_save)

def truncation(site, phenotype_data, input_folder_path, output_folder_path):
    '''
    创建相应文件夹并将对应大学的相关性矩阵存入
    '''

    # Phenotype: id to label
    id_to_label_dict = getlabel(phenotype_data)
    # Local files: filename to id
    # local_file_list = os.listdir(input_folder_path)
    file_to_id_dict = get_local_file_to_id(input_folder_path)


    # Check intersection
    set_1 = set(id_to_label_dict.keys())
    set_2 = set(file_to_id_dict.values())
    # assert len(set_1.intersection(set_2)) == len(set_1) and len(set_1.intersection(set_2)) == len(set_2)
    # print(f'set 1 length:\t {len(set_1)}')
    # print(f'set 2 length:\t {len(set_2)}')
    # print(f'intersection:\t {len(set_1.intersection(set_2))}')
    # print(f'1 diff 2:\t {len(set_1.difference(set_2))}')
    # print(f'2 diff 1:\t {len(set_2.difference(set_1))}')

    # MKDIRs
    mkdir_if_not_exist(output_folder_path)
    site_correlation_matrix_path = f'{output_folder_path}/{site}'
    mkdir_if_not_exist(site_correlation_matrix_path)
    site_correlation_matrix_raw_path = f'{output_folder_path}/{site}/raw'
    mkdir_if_not_exist(site_correlation_matrix_raw_path)
    # for subject_id in file_to_id_dict.values():
    #     output_id_folder_path = f'{output_folder_path}/{site}/{subject_id}'
    #     mkdir_if_not_exist(output_id_folder_path)

    for local_file_name in file_to_id_dict.keys():
        local_file_path = f'{input_folder_path}/{local_file_name}'
        with open(local_file_path, 'rb') as f:
            bold_data = pickle.load(f)
            bold_data = bold_data.T

        subject_id = file_to_id_dict[local_file_name]
        label = id_to_label_dict[subject_id]
        make_correlation_matrix(bold_data, site, subject_id, label, output_folder_path)

if __name__ == '__main__':
    # site_list = ["UCLA_1", "UM_1", "USM", "NYU"]
    # site_list = ['Baltimore', 'Boston', 'Chicago', 'Dallas', 'Detroit', 'Hartford']
    site_list = ['MCIC']

    for site in site_list:
        print(f'Processing site: {site}')

        # BSNIP sites
        # input_folder_path = f'/media/nas_shared/datasets/BSNIP/fMRI_post_parcellation_BOLD/{site}'
        # phenotype_path = '/media/nas_shared/datasets/BSNIP/labels/label.csv'

        # MCIC site
        input_folder_path = f'/media/nas_shared/datasets/MCIC/fmri_power264_timeseries/task-auditoryoddball_run-02_bold'
        phenotype_path = '/media/nas_shared/datasets/MCIC/phenotypes/clean_data/phenotypes.csv'
        
        output_folder_path = f'/home/ziyuzhou/nas_ziyu/my_datasets/bsnip/fmri_sliding_window_fed_learning'

        phenotype_data = pd.read_csv(phenotype_path)
        phenotype_data = df_select(phenotype_data, site)
        
        truncation(site, phenotype_data, input_folder_path, output_folder_path)