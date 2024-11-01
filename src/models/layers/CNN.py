import torch
import torch.nn as nn
import torch.nn.functional as F

from models.connections.skip import SkipConnection

class CNN(nn.Module):
    def __init__(self, in_channels, latent_channels, kernel_size, stride=2):
        super(CNN, self).__init__()
        self.encode = nn.Sequential(
            SkipConnection(
                nn.Conv2d(in_channels, latent_channels, kernel_size, padding = 'same'), 
                nn.ReLU(),
                nn.Conv2d(latent_channels, latent_channels, kernel_size, padding='same'),
                nn.ReLU(),
            ),
            SkipConnection(
                nn.Conv2d(latent_channels, latent_channels, kernel_size, stride, padding='same'),
                nn.ReLU(),
            ),
        )
        
        self.decode = nn.Sequential(
            SkipConnection(
                nn.ConvTranspose2d(latent_channels, latent_channels, kernel_size, stride, padding='same'),
                nn.ReLU(),
            ),
            SkipConnection(
                nn.ConvTranspose2d(latent_channels, latent_channels, kernel_size, padding='same'),
                nn.ReLU(),             
                nn.ConvTranspose2d(latent_channels, in_channels, kernel_size, padding='same'),
                nn.ReLU(),
            )
        )
        