import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.sum_compressor import Sum_Compressor
from models.layers.linear_channel_compressor import Linear_Channel_Compressor
from models.layers.CNN import CNN

# splits into two paths:
# Pos-indep. AE
# Pos-dep. (distributional) feature (constant across batch)

class Split_AE(nn.Module):
    def __init__(self, in_channels, cnn_chan, latent_channels, kernel_size, n_layers, act):
        super().__init__()

        # note n_layers are mul

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.code_chan = latent_channels + cnn_chan

        self.in_compressor = Linear_Channel_Compressor(in_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
        self.out_decompressor = Linear_Channel_Compressor(latent_channels, in_channels, 1, act) # single hidden layer (2 layer) sum compressor
        
        self.sum_compressor = Sum_Compressor(latent_channels, latent_channels, 1, act) # single hidden layer (2 layer) sum compressor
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
        
        self._spatial_info_c = Linear_Channel_Compressor(in_channels, latent_channels, 2, act)
        
    def intermediate_compressor(self, x, i):
        cnn_code = self.fwd_cnns[i](x)
        mixed_code = torch.cat([x, cnn_code], dim=1) # BCHW
        local_code = self.forward_lins[i].compressor(mixed_code)
        return local_code
    
    def final_compressor(self, x):
        return self.sum_compressor.compressor(x)
    
    def compressor(self, x):
        z = self.in_compressor(x)
        for i in range(self.n_layers):
            z = self.intermediate_compressor(z, i)
        return self.final_compressor(z)
    
    def primary_decompressor(self, global_code, spatial_info, lshape):
        local_code = self.sum_compressor.decompressor_w_pos(global_code, spatial_info, lshape)
        return local_code

    def intermediate_decompressor(self, local_code, i):
        cnn_x = self.bwd_cnns[i](local_code)
        mixed_code = torch.cat([local_code, cnn_x], dim=1)
        return self.backward_lins[i].compressor(mixed_code)
    
    def decompressor(self, y, spatial_info, _lshape):
        lshape = list(_lshape)
        lshape[1] = self.latent_channels
        z = self.primary_decompressor(y, spatial_info, lshape)
        for i in range(self.n_layers):
            z = self.intermediate_decompressor(z, i)
        return self.out_decompressor.compressor(z)
        
    def spatial_info(self, x):
        si = self._spatial_info_c._compressor_no_sum(x) # B, H, W, C
        return torch.mean(si, dim=0, keepdim=True) # 1, H, W, C # mean over batch
        
    def forward(self, x):
        y = self.compressor(x)
        spatial_info = self.spatial_info(x)
        # print(spatial_info.shape, x.shape)
        x_hat = self.decompressor(y, spatial_info, x.shape)
        return x_hat