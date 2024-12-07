import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.sum_compressor import Sum_Compressor
from models.layers.linear_channel_compressor import Linear_Channel_Compressor
from models.layers.CNN import CNN

from models.loss.wavefunction_pdf import *


class FP_CNN_AE(nn.Module):
    def __init__(self, in_channels, cnn_chan, latent_channels, kernel_size, n_repeat, act):
        super(FP_CNN_AE, self).__init__()

        # note n_layers are mul

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.code_chan = latent_channels + cnn_chan

        self.in_compressor = Linear_Channel_Compressor(in_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        self.out_decompressor = Linear_Channel_Compressor(latent_channels, in_channels, 1, act) # single hidden layer (2 layer) sum compressor
        
        self.sum_compressor = Sum_Compressor(latent_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        
        n_layers = 1
        
        self.fwd_cnns = \
            nn.ModuleList([
                nn.Conv2d(latent_channels, cnn_chan, kernel_size, padding='same') # single layer CNN
                # CNN(latent_channels, cnn_chan, kernel_size)
                for _ in range(n_layers)
            ])
        self.bwd_cnns = \
            nn.ModuleList([
                nn.Conv2d(latent_channels, cnn_chan, kernel_size, padding='same') # single layer CNN
                # CNN(latent_channels, cnn_chan, kernel_size)
                for _ in range(n_layers)
            ])
        self.forward_lins = \
            nn.ModuleList([
                Linear_Channel_Compressor(self.code_chan, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
                for _ in range(n_layers)
            ])
            
        self.backward_lins = \
            nn.ModuleList([
                Linear_Channel_Compressor(self.code_chan, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
                for _ in range(n_layers)
            ])
            
        self.n_layers = n_layers
        
        self.n_repeat = n_repeat
        self.ci = nn.ParameterList([nn.Parameter(torch.tensor(0.001)) for _ in range(n_repeat)])
        self.di = nn.ParameterList([nn.Parameter(torch.tensor(0.001)) for _ in range(n_repeat)])
        
    def intermediate_compressor(self, x, i):
        cnn_code = self.fwd_cnns[i](x)
        mixed_code = torch.cat([x, cnn_code], dim=1) # BCHW
        local_code = self.forward_lins[i].compressor(mixed_code)
        return local_code
    
    def final_compressor(self, x):
        return self.sum_compressor.compressor(x)
    
    def compress_residual(self, z):
        for i in range(self.n_layers):
            z = self.intermediate_compressor(z, i)
        return z
    
    def compress_fp(self, x):
        for i in range(self.n_repeat):
            z = self.compress_residual(x)
            x = x - self.ci[i] * z
        return x
    
    def compressor(self, x):
        z = self.in_compressor(x)
        z = self.compress_fp(z)
        return self.final_compressor(z)
    
    def primary_decompressor(self, global_code, lshape):
        local_code = self.sum_compressor.decompressor(global_code, lshape)
        return local_code

    def intermediate_decompressor(self, local_code, i):
        cnn_x = self.bwd_cnns[i](local_code)
        mixed_code = torch.cat([local_code, cnn_x], dim=1)
        return self.backward_lins[i].compressor(mixed_code)
    
        
    def decompress_residual(self, z):
        for i in range(self.n_layers):
            z = self.intermediate_decompressor(z, i)
        return z
    
    def decompress_fp(self, x):
        for i in range(self.n_repeat):
            z = self.decompress_residual(x)
            x = x - self.di[i] * z
        return x
    
    def decompressor(self, y, _lshape):
        lshape = list(_lshape)
        lshape[1] = self.latent_channels
        z = self.primary_decompressor(y, lshape)
        z = self.decompress_fp(z)
        return self.out_decompressor.compressor(z)
        
    def forward(self, x):
        y = self.compressor(x)
        
        le = latent_entropy(y)
        args = {'latent_entropy': le}

        x_hat = self.decompressor(y, x.shape)
        return x_hat, args