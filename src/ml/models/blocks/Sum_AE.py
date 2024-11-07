import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.sum_compressor import Sum_Compressor

class Sum_AE(nn.Module):
    def __init__(self, in_channels, latent_channels, n_layers, act):
        super(Sum_AE, self).__init__()

        self.code = Sum_Compressor(in_channels, latent_channels, n_layers, act)
        
    def compressor(self, x):
        global_code = self.code.compressor(x)
        return global_code
    
    def decompressor(self, global_code, xshape):
        x = self.code.decompressor(global_code, xshape)
        return x
        
    def forward(self, x):
        z = self.compressor(x)
        x_hat = self.decompressor(z, x.shape)
        return x_hat