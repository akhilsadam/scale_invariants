import h5py
import torch
from torch.utils.data import DataLoader
import numpy as np

# from utilities.gpu import device

def load_h5(filepath, **kwargs):
    with h5py.File(filepath, 'r') as file:
        data = torch.from_numpy(np.array(list(file['fields'])))#.to(device) # N C H W
    loader = DataLoader(data, **kwargs)
    return loader
    
def loaders(folder, **kwargs):
    train = load_h5(f'{folder}/train.h5', **kwargs, shuffle=True)
    valid = load_h5(f'{folder}/valid.h5', **kwargs, shuffle=False)
    test = load_h5(f'{folder}/test.h5', **kwargs, shuffle=False)
    return train, valid, test
    
if __name__ == '__main__':
    data = load_h5('data/MassBay/infer.h5')