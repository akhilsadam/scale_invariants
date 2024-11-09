import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipConnection(nn.Module):
    def __init__(self, *args):
        super(SkipConnection, self).__init__()
        self.m = nn.Sequential(*args)
        
        self.weight = nn.Parameter(torch.tensor([0.0])) # trainable parameter
        
    def forward(self, x):
        return x + self.m(x) * self.weight