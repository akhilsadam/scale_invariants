import h5py
import torch
import numpy as np

from utilities.gpu import device


def load_h5(filepath):
    with h5py.File(filepath, 'r') as file:
        data = torch.from_numpy(np.array(list(file['fields']))).to(device) # N C H W
    return data
    
    
if __name__ == '__main__':
    data = load_h5('data/MassBay/infer.h5')