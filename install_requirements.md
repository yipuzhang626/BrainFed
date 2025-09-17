Python 3.9.21
CUDA: 12.4                  # torch.version.cuda
Torch: 2.6.0+cu124          # torch.__version__


https://blog.csdn.net/weixin_47779152/article/details/120570367

```sh
python -m pip install pyg_lib  -f https://data.pyg.org/whl/torch-2.6.0%2Bcu124/pyg_lib-0.4.0%2Bpt26cu124-cp39-cp39-linux_x86_64.whl       

python -m pip install torch_scatter -f https://data.pyg.org/whl/torch-2.6.0%2Bcu124/torch_scatter-2.1.2%2Bpt26cu124-cp39-cp39-linux_x86_64.whl

python -m pip install torch_sparse -f https://data.pyg.org/whl/torch-2.6.0%2Bcu124/torch_sparse-0.6.18%2Bpt26cu124-cp39-cp39-linux_x86_64.whl

python -m pip install torch_cluster -f https://data.pyg.org/whl/torch-2.6.0%2Bcu124/torch_cluster-1.6.3%2Bpt26cu124-cp39-cp39-linux_x86_64.whl

python -m pip install torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0%2Bcu124/torch_spline_conv-1.2.2%2Bpt26cu124-cp39-cp39-linux_x86_64.whl



python -m pip install torch_geometric
```