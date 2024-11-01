import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.CNN import CNN
from models.layers.sum_compressor import Sum_Compressor

class CNN_AE(nn.Module):
    def __init__(self, in_channels, latent_channels, kernel_size, stride):
        super(CNN_AE, self).__init__()

        self.net = CNN(in_channels, latent_channels, kernel_size, stride)
        self.code = Sum_Compressor(latent_channels, latent_channels*2)
        
    def compressor(self, x):
        local_code = self.net.encode(x)
        global_code = self.code.compressor(local_code)
        return global_code
    
    def decompressor(self, global_code, xshape):
        local_code = self.code.decompressor(global_code, xshape)
        x = self.net.decode(local_code)
        return x
        
    def forward(self, x):
        z = self.compressor(x)
        x_hat = self.decompressor(z, x.shape)
        return x_hat