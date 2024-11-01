import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from models.blocks.CNN_AE import CNN_AE

from auto.param.parameter import DefaultParameters

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.latent_channels = 16
        self.kernel_size = 5
        self.stride = 2
        self.lr = 0.025
        self.it = 4000
        self.batch_size = 12
        self.crit = nn.MSELoss()
        
class SimpleCNN(LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__()
        self.param = param

        self.model = CNN_AE(2, param.latent_channels, param.kernel_size, param.stride)
        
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
        loss = self.param.crit(x_hat, x)
        # Log loss and metric
        self.log("valid_loss", loss)
        return x_hat - x

    def configure_optimizers(self):
        """defines model optimizer"""
        return Adam(self.parameters(), lr=self.param.lr)