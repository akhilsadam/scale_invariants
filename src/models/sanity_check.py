import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from auto.param.parameter import DefaultParameters

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.q = 4 # number of layers
        self.lr = 0.025
        self.it = 4000
        self.batch_size = 12
        self.crit = nn.MSELoss()
        
class SanityCheck(LightningModule):
    def __init__(self, parameters: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__()
        self.parameters = parameters

        self.weight = nn.Parameter(torch.randn(1)) # trainable parameter
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def forward(self, x):
        return x * self.weight

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.parameters.crit(y_hat, y)
        # Log loss and metric
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.parameters.crit(y_hat, y)
        # Log loss and metric
        self.log("valid_loss", loss)
        return y_hat

    def configure_optimizers(self):
        """defines model optimizer"""
        return Adam(self.parameters(), lr=self.parameters.lr)