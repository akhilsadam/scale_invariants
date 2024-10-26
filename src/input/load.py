import h5py
import torch
import numpy as np

def load_h5(filepath):
    with h5py.File(filepath, 'r') as file:
        data = torch.from_numpy(np.array(list(file['fields'])))
        print(len(data), data[0].shape)
    
    
if __name__ == '__main__':
    data = load_h5('data/MassBay/infer.h5')