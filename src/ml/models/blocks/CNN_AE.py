import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.CNN import CNN
from models.layers.sum_compressor import Sum_Compressor

class CNN_AE(nn.Module):
    def __init__(self, in_channels, cnn_chan, latent_channels, kernel_size, n_layers, n_CNN_layers, act):
        super(CNN_AE, self).__init__()

        self.in_channels = in_channels
        self.code_chan = in_channels + cnn_chan

        self.net = CNN(in_channels, cnn_chan, kernel_size, n_CNN_layers, act)
        self.code = Sum_Compressor(self.code_chan, latent_channels, n_layers, act)
        
    def compressor(self, x):
        cnn_code = self.net.encode(x)
        local_code = torch.cat([x, cnn_code], dim=1) # BCHW
        global_code = self.code.compressor(local_code)
        return global_code
    
    def decompressor(self, global_code, _lshape):
        lshape = list(_lshape)
        lshape[1] = self.code_chan
        local_code = self.code.decompressor(global_code, lshape)
        base_code = local_code[:, :self.in_channels, :, :]
        cnn_code = local_code[:, self.in_channels:, :, :]
        cnn_x = self.net.decode(cnn_code)
        return cnn_x + base_code
        
    def forward(self, x):
        z = self.compressor(x)
        x_hat = self.decompressor(z, x.shape)
        return x_hat