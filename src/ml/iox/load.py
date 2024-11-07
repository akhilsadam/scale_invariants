import h5py
import torch
from torch.utils.data import DataLoader
import numpy as np

# from utilities.gpu import device

def load_h5(filepath, **kwargs):
    with h5py.File(filepath, 'r') as file:
        data = torch.from_numpy(np.array(list(file['fields'])))#.to(device) # N C H W
    loader = DataLoader(data, **kwargs)
    return loader, data.shape
    
def loaders(folder, **kwargs):
    train, train_shape = load_h5(f'{folder}train.h5', **kwargs, shuffle=True)
    test, test_shape = load_h5(f'{folder}test.h5', **kwargs, shuffle=False)
    infer, infer_shape = load_h5(f'{folder}infer.h5', **kwargs, shuffle=False)
    return (train, test, infer), (train_shape, test_shape, infer_shape)
    
if __name__ == '__main__':
    data = load_h5('data/MassBay/infer.h5')