import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from models.blocks.CNN_AE import CNN_AE

from parameters.parameter import DefaultParameters
from models.interface import NetInterface

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.train = False
        self.lr = 0.01
        self.it = 4000
        self.batch_size = 48
        self.crit = nn.MSELoss()
        self.vcrit = nn.MSELoss() 
         
        self.cnn_channels = 10
        self.latent_channels = 80
        self.kernel_size = 5
        self.n_layers = 1
        self.n_CNN_layers = 1
        self.act = nn.ReLU
        
class Network(NetInterface):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super(param).__init__()

        self.model = CNN_AE(in_channels=param.in_channels, 
                            cnn_chan=param.cnn_channels,
                            latent_channels=param.latent_channels,
                            kernel_size=param.kernel_size, n_layers=param.n_layers,
                            n_CNN_layers=param.n_CNN_layers, act=param.act)
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def forward(self, x):
        return self.model.forward(x)