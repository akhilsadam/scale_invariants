import torch
import torch.nn as nn

from parameters.parameter import DefaultParameters
from models.interface import NetInterface
from lightning.pytorch import LightningModule
from torch.optim import Adam

from models.blocks.FCN_AE import FCN_AE

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.lr = 0.006
        self.it = 4000
        self.batch_size = 48
        self.crit = nn.MSELoss()
        self.vcrit = nn.MSELoss() 
         
        self.intrinsic_dim = 120
        
class Network(NetInterface, LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__(param)

        self.model = FCN_AE(in_channels=param.in_dim,
                            latent_channels=param.intrinsic_dim)
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)
        
    def forward(self, x):
        x = self.model.forward(x)
        return x
    
    def training_step(self, batch, batch_idx):
        x = batch
        z = self.model.compressor(x)
        x_hat = self.model.decompressor(z)
        loss = self.param.crit(x_hat, x)
        
        # constraint = nn.functional.relu(1.0 - torch.abs(z)).mean()
        
        #instead, VAE constraint on z
        # var = torch.mean(z**2,dim=1) - torch.mean(z,dim=1)**2
        # constraint = torch.mean(torch.abs(var - 1.0))
        # self.log("constraint", constraint)
        
        # Log loss and metric
        # self.log("latent_train_loss", loss + 1e-5 * constraint)
        self.log("latent_only_train_loss", loss)
        return loss #+ constraint
    
    # def configure_optimizers(self):
    #     """defines model optimizer"""
    #     return Adam(self.parameters(), lr=self.param.lr, weight_decay = 1e-8)