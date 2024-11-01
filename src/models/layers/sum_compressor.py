import torch
import torch.nn as nn
import torch.nn.functional as F

class Sum_Compressor(nn.Module):
    def __init__(self, in_channels, latent_channels):
        super(Sum_Compressor, self).__init__()
        
        pos = 2
        imd_chan = in_channels + latent_channels + pos
        
        self.encode = nn.Sequential(
            nn.Linear(in_channels+pos, imd_chan),
            nn.ReLU(),
            nn.Linear(imd_chan, latent_channels),
        )
        
        self.decode = nn.Sequential(
            nn.Linear(latent_channels+pos, imd_chan),
            nn.ReLU(),
            nn.Linear(imd_chan, in_channels),
        )
    
    def compressor(self, x):
        # B, C, H, W
        xpos = (torch.arange(x.shape[-2])[None, None, :, None].expand(x.shape) / x.shape[-2]) - 0.5
        ypos = (torch.arange(x.shape[-1])[None, None, None, :].expand(x.shape) / x.shape[-1]) - 0.5
        x = torch.cat([x, xpos, ypos], dim=1)
        xp = x.permute(0, 2, 3, 1) # B, H, W, C
        z = self.encode(xp) # B, H, W, C
        z_sum = z.sum(dim=(1, 2))
        return z_sum
    
    def decompressor(self, z_sum, xshape):
        xpos = (torch.arange(xshape[-2])[None, None, :, None].expand(xshape) / xshape[-2]) - 0.5
        ypos = (torch.arange(xshape[-1])[None, None, None, :].expand(xshape) / xshape[-1]) - 0.5
        z_expand = z_sum[:, None, None, :].expand(xshape)
        z = torch.cat([z_expand, xpos, ypos], dim=1)
        xp = self.decode(z) # B, H, W, C
        x = xp.permute(0, 3, 1, 2) # B, C, H, W
        return x
        
        