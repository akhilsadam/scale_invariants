import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.sum_compressor import Sum_Compressor
from models.layers.linear_channel_compressor import Linear_Channel_Compressor
from models.layers.CNN import CNN

from models.loss.wavefunction_pdf import *


class MP_AE(nn.Module):
    def __init__(self, in_channels, latent_channels, kernel_size, stride, n_layers, act):
        super(MP_AE, self).__init__()

        # note n_layers are mul

        self.in_channels = in_channels
        self.latent_channels = latent_channels

        self.in_compressor = Linear_Channel_Compressor(in_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        self.out_decompressor = Linear_Channel_Compressor(latent_channels, in_channels, 1, act) # single hidden layer (2 layer) sum compressor
                
        self.n_layers = n_layers
        
        self.fwd_cnns = \
            nn.ModuleList([
                # nn.Conv2d(latent_channels, cnn_chan, kernel_size, padding='same') # single layer CNN
                # CNN(latent_channels, cnn_chan, kernel_size)
                nn.Sequential(
                    nn.AvgPool2d(kernel_size=kernel_size, stride=stride),
                    Linear_Channel_Compressor(latent_channels * (i+1), latent_channels * (i+2), 1, act)
                )
                for i in range(n_layers)
            ])
        self.bwd_cnns = \
            nn.ModuleList([
                # nn.Conv2d(latent_channels, cnn_chan, kernel_size, padding='same') # single layer CNN
                # CNN(latent_channels, cnn_chan, kernel_size)
                Linear_Channel_Compressor(latent_channels * (n_layers-i+1), latent_channels * (n_layers-i), 1, act)
                for i in range(n_layers)
            ])
    
    def compressor(self, x):
        z = self.in_compressor(x)
        shapes = [z.shape]
        for fwd_cnn in self.fwd_cnns:
            z = fwd_cnn(z)
            shapes.append(z.shape)
        z = torch.sum(z, dim=(-2, -1), keepdim=True) 
        self.shapes = shapes
        return z


    def decompressor(self, z, *args, **kwargs):
        for i, bwd_cnn in enumerate(self.bwd_cnns):
            z = torch.nn.functional.interpolate(z, size=self.shapes[-i-1][2:])
            z = bwd_cnn(z)
        z = torch.nn.functional.interpolate(z, size=self.shapes[0][2:])    
        y = self.out_decompressor(z)
        return y
        
    def forward(self, x):
        y = self.compressor(x)
        
        le = latent_entropy(y)
        args = {'latent_entropy': le}

        x_hat = self.decompressor(y)
        return x_hat, args