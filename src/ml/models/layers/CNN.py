import torch
import torch.nn as nn
import torch.nn.functional as F

from models.connections.skip import SkipConnection

import models.act as _act

def init_conv_near_identity(m):
    if isinstance(m, nn.Conv2d):
        with torch.no_grad():
            # Initialize weights to identity
            m.weight *= 0.0
            m.weight[:,:,m.weight.shape[2]//2, m.weight.shape[3]//2] = 1.0/m.weight.shape[0]

            # Add a small amount of noise
            m.weight.data.add_(torch.randn_like(m.weight) * 0.01)

            # Initialize bias to zero
            if m.bias is not None:
                nn.init.zeros_(m.bias)

class CNN(nn.Module):
    def __init__(self, in_channels, latent_channels, kernel_size, n_layers, act=nn.ReLU):
        super(CNN, self).__init__()
        
        if isinstance(act, str):
            act = _act.act[act]
        
        self.encode = nn.Sequential(
            nn.Conv2d(in_channels, latent_channels, kernel_size, padding = 'same'), 
            act(),
            nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
            *([SkipConnection(
                act(),
                nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
                act(),
                nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
            ),] * (n_layers - 1)),
        )
        
        self.decode = nn.Sequential(
            *([SkipConnection(
                nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
                act(),
                nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
                act(),
            ),] * (n_layers - 1)),
            nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
            act(),             
            nn.Conv2d(latent_channels, in_channels, kernel_size, padding='same'),
            
        )
        
        # self.encode.apply(init_conv_near_identity)
        # self.decode.apply(init_conv_near_identity)
        