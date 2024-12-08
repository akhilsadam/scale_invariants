import torch
import torch.nn as nn
import torch.nn.functional as F

import models.act as _act


class FCN_AE(nn.Module):
    def __init__(self, in_channels, latent_channels):
        super().__init__()

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        
        act = torch.nn.ReLU #_act.act['add_sine']
        
        self.encode = nn.Sequential(
            nn.Linear(in_channels, 1024),
            act(),
            nn.Linear(1024, 512),
            act(),
            nn.Linear(512, latent_channels),
        )
        self.decode = nn.Sequential(
            nn.Linear(latent_channels, 512),
            act(),
            nn.Linear(512, 1024),
            act(),
            nn.Linear(1024, in_channels)
        )

        # self.encode = nn.Sequential(
        #     nn.Linear(in_channels, 512),
        #     act(),
        #     nn.Linear(512, 256),
        #     act(),
        #     nn.Linear(256, 128),
        #     act(),
        #     nn.Linear(128, 64),
        #     act(),
        #     nn.Linear(64, 32),
        #     act(),
        #     nn.Linear(32, 16),
        #     act(),
        #     nn.Linear(16, latent_channels)
        # )
        # self.decode = nn.Sequential(
        #     nn.Linear(latent_channels, 16),
        #     act(),
        #     nn.Linear(16, 32),
        #     act(),
        #     nn.Linear(32, 64),
        #     act(),
        #     nn.Linear(64, 128),
        #     act(),
        #     nn.Linear(128, 256),
        #     act(),
        #     nn.Linear(256, 512),
        #     act(),
        #     nn.Linear(512, in_channels)
        # )
    
    def compressor(self, x):
        return self.encode(x)
     
    def decompressor(self, y):
        return self.decode(y)
        
    def forward(self, x):
        y = self.compressor(x)
        x_hat = self.decompressor(y)
        return x_hat