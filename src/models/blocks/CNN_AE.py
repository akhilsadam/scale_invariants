import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_AE(nn.Module):
    def __init__(self, in_channels, out_channels, latent, kernel_size, stride):
        super(CNN_AE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding = 'same'), 
            nn.ReLU(),
            nn.Conv2d(out_channels, 1, kernel_size, stride, padding=stride // 2),
            nn.ReLU()
        )
        
        # fully connected layer between encoder and decoder, flattening image
        
        self.fc = nn.Linear(n**2, latent)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1, out_channels, kernel_size, stride, padding = stride // 2),
            nn.ReLU(),
            nn.ConvTranspose2d(out_channels, in_channels, kernel_size, stride, padding='same'),
            nn.ReLU()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x