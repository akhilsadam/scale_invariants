import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule

from models.layers.sum_compressor import Sum_Compressor
from models.layers.linear_channel_compressor import Linear_Channel_Compressor
from models.layers.CNN import CNN
from models.connections.skip import ScaleLayer, SkipConnection

import models.act as _act

from models.loss.wavefunction_pdf import *


class Slim_CNN_AE(nn.Module):
    def __init__(self, in_channels, cnn_chan, latent_channels, kernel_size, n_layers, act='none'):
        super(Slim_CNN_AE, self).__init__()

        # note n_layers are mul
        if isinstance(act, str):
            act = _act.act[act]
            
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.code_chan = latent_channels + cnn_chan

        self.in_compressor = Linear_Channel_Compressor(in_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        self.out_decompressor = Linear_Channel_Compressor(latent_channels, in_channels, 1, act) # single hidden layer (2 layer) sum compressor
        
        self.sum_compressor = Sum_Compressor(latent_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        self.fwd_cnns = \
            nn.Sequential(
                *([
                    SkipConnection(
                        nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'), # single layer CNN
                        ScaleLayer(1.0 / (latent_channels * kernel_size * kernel_size)),
                        act(),
                    )
                    ] * n_layers
                )
            )
        self.bwd_cnns = \
            nn.Sequential(
                *([
                    SkipConnection(
                        nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'), # single layer CNN
                        ScaleLayer(1.0 / (latent_channels * kernel_size * kernel_size)),
                        act(),
                    )
                    ] * n_layers
                )
            )
            
        self.n_layers = n_layers
        
    def final_compressor(self, x):
        return self.sum_compressor.compressor(x)
    
    def compressor(self, x):
        z = self.in_compressor(x)
        z = self.fwd_cnns(z)
        return self.final_compressor(z)
    
    def primary_decompressor(self, global_code, lshape):
        local_code = self.sum_compressor.decompressor(global_code, lshape)
        return local_code
    
    def decompressor(self, y, _lshape):
        lshape = list(_lshape)
        lshape[1] = self.latent_channels
        z = self.primary_decompressor(y, lshape)
        z = self.bwd_cnns(z)
        return self.out_decompressor.compressor(z)
        
    def forward(self, x):
        y = self.compressor(x)
        le = latent_entropy(y)
        args = {'latent_entropy': le}
        x_hat = self.decompressor(y, x.shape)
        return x_hat, args
    
    