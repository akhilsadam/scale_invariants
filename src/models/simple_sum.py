import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from models.blocks.Sum_AE import Sum_AE

from auto.param.parameter import DefaultParameters

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.lr = 0.01
        self.it = 4000
        self.batch_size = 48
        self.crit = nn.MSELoss()
        
        self.latent_channels = 80
        self.n_layers = 1
        self.act = nn.ReLU
        
class SimpleSum(LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__()
        self.param = param

        self.model = Sum_AE(in_channels=param.in_channels, latent_channels=param.latent_channels, n_layers=param.n_layers, act=param.act)
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def forward(self, x):
        return self.model.forward(x)

    def training_step(self, batch, batch_idx):
        x = batch
        x_hat = self(x)
        loss = self.param.crit(x_hat, x)
        # Log loss and metric
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        x_hat = self(x)
        loss = self.param.crit(x_hat, x) / self.param.crit(x, torch.mean(x, dim=(-1,-2), keepdim=True))
        # Log loss and metric
        self.log("valid_loss", loss)
        return x_hat - x

    def configure_optimizers(self):
        """defines model optimizer"""
        return Adam(self.parameters(), lr=self.param.lr)